"""Greedy generation for one request. MLX is loaded only with the weights."""

from __future__ import annotations

from contextlib import closing, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch


# Layer selection, GDN rollback and circular caches require internal DFlash APIs.
DFLASH_SHA256 = "6cb888829af5303b435e4bcb263fb4a22f88d3229172fedb12f40ecb51277492"
GUIDED = ("schema", "header", "wrong")


def accept(offer, leaders, remaining, stops):
    """Emit the matching prefix and at most one more target token."""
    if remaining <= 0 or len(leaders) != len(offer) + 1:
        raise ValueError("Incomplete target verification")
    emitted = []
    matched = 0
    for i, token in enumerate(leaders[:remaining]):
        emitted.append(token)
        if i == len(offer) or token != offer[i]:
            break
        matched += 1
        if token in stops:
            break
    return emitted, matched


def check_offset(caches, expected):
    if any(c.offset != expected for c in caches):
        raise RuntimeError(f"KV cache offset differs from {expected}")


class Engine:
    """One sequential stream, shared weights and a fresh cache per request."""

    def __init__(self, target: Path, draft: Path | None = None):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        target = Path(target)
        if not (target / "config.json").is_file():
            raise FileNotFoundError(target)
        self.mx = mx
        self.make_cache = make_prompt_cache
        self.stages = [mx.get_active_memory()]
        self.model, self.tokenizer = load(str(target))
        mx.eval(self.model.parameters())
        self.stages.append(mx.get_active_memory())
        self.eos = set(self.tokenizer.eos_token_ids)
        if not self.eos:
            raise ValueError("Missing EOS")
        self.padding = min(self.eos)
        lm = getattr(self.model, "language_model", self.model)
        self.core = lm.model
        self.head = (
            lm.model.embed_tokens.as_linear
            if lm.args.tie_word_embeddings
            else lm.lm_head
        )
        self.max_context = lm.args.max_position_embeddings
        self.window = getattr(lm.args, "sliding_window", None)
        self.cap = getattr(lm, "final_logit_softcapping", None)
        if self.cap is not None:
            from mlx_lm.models.gemma4_text import logit_softcap

            self.softcap = logit_softcap
        self.gdn = any(getattr(layer, "is_linear", False) for layer in self.core.layers)
        self.block_size = 1
        self.draft = None
        if draft is None:
            return

        import dflash.model_mlx as df

        if sha256(Path(df.__file__).read_bytes()).hexdigest() != DFLASH_SHA256:
            raise RuntimeError("Unexpected DFlash MLX implementation")
        draft = Path(draft)
        if not (draft / "config.json").is_file():
            raise FileNotFoundError(draft)
        # This version of load_draft accepts a repository name only.
        with patch.object(df, "snapshot_download", return_value=str(draft)):
            self.draft = df.load_draft(str(draft))
        cfg = self.draft.config
        layers = cfg.target_layer_ids
        if not (
            cfg.hidden_size == lm.args.hidden_size
            and cfg.vocab_size == lm.args.vocab_size
            and cfg.num_target_layers == len(self.core.layers)
            and layers
            and len(set(layers)) == len(layers)
            and all(0 <= i < cfg.num_target_layers for i in layers)
            and 0 <= cfg.mask_token_id < cfg.vocab_size
            and cfg.block_size in (10, 16)
        ):
            raise ValueError("Incompatible target and drafter")
        self.block_size = cfg.block_size
        self.max_context = min(self.max_context, cfg.max_position_embeddings)
        if "sliding_attention" in cfg.layer_types:
            self.window = min(self.window or cfg.sliding_window, cfg.sliding_window)
        self.trim = df._trim_recent_cache
        self.capture = df._GDNStateCapture
        self.draft.bind(self.model)
        mx.eval(self.draft.parameters())
        df._patch_model(self.model, layers)
        self.stages.append(mx.get_active_memory())

    def _release(self):
        # Layer hooks retain a reference to this list.
        if self.draft is not None:
            hidden = self.model._hidden_states
            hidden[:] = [None] * len(hidden)

    def _validate(self, prompt, limit, stops):
        if not prompt or type(limit) is not int or limit < 1:
            raise ValueError("Empty prompt or invalid token budget")
        if len(prompt) + limit > self.max_context:
            raise ValueError("Context budget exceeded")
        # Count the anchor and padding within len(prompt) + limit.
        # The circular cache must never wrap during verification.
        if self.window is not None and len(prompt) + limit > self.window:
            raise ValueError(
                f"Prompt and token budget exceed experiment window {self.window}"
            )
        if not self.eos.issubset(stops):
            raise ValueError("Missing EOS in stop set")

    def full_prefix(self, prompt, limit, stops):
        """Check AR without caching by recomputing every complete prefix."""
        self._validate(prompt, limit, stops)
        ids = []
        try:
            for _ in range(limit):
                logits = self.model(self.mx.array([prompt + ids]))
                token = int(self.mx.argmax(logits[:, -1], axis=-1).item())
                ids.append(token)
                if token in stops:
                    break
            return ids
        finally:
            self._release()

    def _prefill(self, prompt, cache, neural):
        # Only the last prompt position needs a vocabulary projection.
        mx = self.mx
        last = self.core(mx.array([prompt]), cache=cache)[:, -1:]
        logits = self.head(last)
        if self.cap is not None:
            logits = self.softcap(self.cap, logits)
        top = mx.argmax(logits, axis=-1)
        pending = None
        if neural:
            pending = mx.concatenate(self.model._hidden_states, axis=-1)
            mx.async_eval(top, pending)
        return int(top.item()), pending

    def _predict(self, anchor, width, pending, cache, offset):
        mx = self.mx
        check_offset(cache, offset - pending.shape[1])
        x = mx.array([[anchor] + [self.draft.config.mask_token_id] * width])
        proposed = mx.argmax(self.draft(x, pending, cache, logits_start=1), axis=-1)
        mx.async_eval(proposed)
        check_offset(cache, offset)
        return proposed

    def generate(self, prompt, mode, hint, limit, stops, start_ns):
        """Return IDs through the first EOS, if reached, and a step log.

        A log entry contains the source, proposal without its anchor, target
        choices, match count, emitted count, physical width (zero at prefill)
        and elapsed nanoseconds from the external perf_counter_ns() clock.
        Ignore choices beyond len(offer)+1 for short proposals. Both schema
        and header require a matching anchor. The wrong control preserves the
        actual target anchor and tests hint[1:] beginning with EOS. Always use
        the target decision. Reserve room for both prompt and output in each
        attention window, including AR comparisons on the same weights.
        """
        self._validate(prompt, limit, stops)
        if mode not in ("ar", "dflash", *GUIDED):
            raise ValueError("Unknown decoding mode")
        neural = mode != "ar"
        if neural and self.draft is None:
            raise ValueError("DFlash weights required")
        if mode == "wrong" and (len(hint) < 2 or hint[1] != self.padding):
            raise ValueError("Expected EOS as the first negative-control proposal")
        try:
            cache = self.make_cache(self.model)
            first, pending = self._prefill(prompt, cache, neural)
            ids = [first]
            log = [["prefill", [], [first], 0, 1, 0, perf_counter_ns() - start_ns]]
            if limit > 1 and first not in stops:
                tail = (
                    hint[1 : self.block_size]
                    if mode == "wrong" or (mode in GUIDED and hint and first == hint[0])
                    else []
                )
                # GDN intercepts the class method only during block verification.
                ctx = closing(self.capture()) if self.gdn and neural else nullcontext()
                with ctx as capture:
                    self._continue(
                        ids,
                        log,
                        len(prompt),
                        mode,
                        tail,
                        limit,
                        stops,
                        start_ns,
                        cache,
                        pending,
                        capture,
                    )
            return {"ids": ids, "log": log}
        finally:
            self._release()

    def _continue(
        self,
        ids,
        log,
        prompt_len,
        mode,
        tail,
        limit,
        stops,
        start_ns,
        cache,
        pending,
        capture,
    ):
        mx = self.mx
        neural = mode != "ar"
        kv = [c for c in cache if hasattr(c, "offset")]
        if not kv:
            raise RuntimeError("Target has no KV layers")
        dkv = None
        while True:
            left = limit - len(ids)
            anchor = ids[-1]
            offset = prompt_len + len(ids) - 1
            check_offset(kv, offset)
            width = min(self.block_size - 1, left) if neural else 0
            offer = tail[:width] if len(ids) == 1 else []
            if neural and not offer:
                source = "dflash"
                if dkv is None:
                    dkv = self.draft.make_cache()
                proposed = self._predict(anchor, width, pending, dkv, offset)
                block = mx.concatenate([mx.array([[anchor]]), proposed], axis=1)
            else:
                source = mode
                pad = [self.padding] * (width - len(offer))
                block = mx.array([[anchor, *offer, *pad]])
            if capture is not None:
                capture.clear()
            checked = mx.argmax(self.model(block, cache=cache), axis=-1)
            if neural:
                states = mx.concatenate(self.model._hidden_states, axis=-1)
                mx.async_eval(checked, states)
            if source == "dflash":
                offer = proposed[0].tolist()
            leaders = checked[0].tolist()[: len(offer) + 1]
            new, matched = accept(offer, leaders, left, stops)
            n = len(new)
            ids.extend(new)
            log.append(
                [
                    source,
                    offer,
                    leaders,
                    matched,
                    n,
                    width + 1,
                    perf_counter_ns() - start_ns,
                ]
            )
            if n == left or ids[-1] in stops:
                return
            if not neural:
                continue

            # Keep the anchor and accepted positions. The next pass will
            # insert the correction token as its anchor.
            excess = width + 1 - n
            if excess:
                if capture is not None:
                    capture.rollback(cache, n - 1, excess)
                else:
                    self.trim(cache, excess)
            kept = states[:, :n]
            # After a structural offer, the draft still needs the prompt features.
            pending = mx.concatenate([pending, kept], axis=1) if dkv is None else kept
            mx.async_eval(pending)
