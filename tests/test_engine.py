"""CPU-only checks of the decoding path without MLX or weights."""

from __future__ import annotations

from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from engine import Engine, accept


def next_id(prefix):
    """Every prior token affects the choice. Reserve ID 30 for EOS."""
    return (sum((i + 1) * t for i, t in enumerate(prefix)) + len(prefix)) % 29


def reference(prompt, budget):
    context = prompt.copy()
    for _ in range(budget):
        context.append(next_id(context))
    return context[len(prompt) :]


class Cache(list):
    @property
    def offset(self):
        return len(self)


def trim(cache, n):
    for c in cache:
        del c[-n:]


class ToyTarget:
    def __init__(self):
        self._hidden_states = [None]
        self.inputs = []

    def __call__(self, block, cache=None):
        data = block[0].tolist()
        self.inputs.append(data)
        prefix = cache[0] if cache is not None else []
        logits = []
        for token in data:
            prefix.append(token)
            logits.append(next_id(prefix))
        # The dummy hidden state gives the draft the exact history.
        self._hidden_states[0] = block[..., None]
        return np.eye(31)[[logits]]


class ToyDraft:
    config = SimpleNamespace(mask_token_id=29)

    def __init__(self):
        self.calls = []

    @staticmethod
    def make_cache():
        return [Cache()]

    def __call__(self, x, pending, cache, logits_start):
        if logits_start != 1 or not np.all(x[0, 1:] == self.config.mask_token_id):
            raise AssertionError("Unexpected proposal input")
        cache[0].extend(pending[0, :, 0].tolist())
        context = [*cache[0], int(x[0, 0])]
        self.calls.append(context)
        # Rotate the first error through the first three verified positions.
        predicted = reference(context, x.shape[1] - 1)
        predicted[(len(self.calls) - 1) % min(3, len(predicted))] = 29
        return np.eye(31)[[predicted]]


class Capture:
    """GDN call contract. Device tests cover the actual MLX kernels."""

    def __init__(self):
        self.clears = 0
        self.closed = False
        self.rollbacks = []

    def clear(self):
        self.clears += 1

    def rollback(self, cache, matched, excess):
        self.rollbacks.append((matched, excess))
        trim(cache, excess)

    def close(self):
        self.closed = True


class Toy(Engine):
    def __init__(self, block=16, gdn=False):
        self.mx = SimpleNamespace(
            array=np.array,
            argmax=np.argmax,
            concatenate=np.concatenate,
            async_eval=lambda *args: None,
        )
        self.model = self.core = ToyTarget()
        self.head = lambda last: last
        self.cap = None
        self.draft = ToyDraft()
        self.max_context = 4096
        self.window = None
        self.padding = 30
        self.eos = {self.padding}
        self.block_size = block
        self.gdn = gdn
        self.capture_instance = Capture()
        self.capture = lambda: self.capture_instance
        self.make_cache = lambda _: [Cache()]
        self.trim = trim


class Decode(TestCase):
    prompt = [3, 9, 1, 2]

    def generate(self, d, mode, hint=None, limit=34, stops=None):
        return d.generate(
            self.prompt, mode, hint or [], limit, stops or d.eos, perf_counter_ns()
        )

    def test_ar_has_no_draft_dependency(self):
        d = Toy()
        d.draft = None
        expected = d.full_prefix(self.prompt, 14, d.eos)
        self.assertEqual(expected, reference(self.prompt, 14))
        self.assertEqual(
            d.model.inputs, [self.prompt + expected[:i] for i in range(14)]
        )
        d.model.inputs.clear()
        result = self.generate(d, "ar", limit=14)
        self.assertEqual(result["ids"], expected)
        self.assertEqual(d.model.inputs, [self.prompt] + [[x] for x in expected[:-1]])
        self.assertEqual([r[5] for r in result["log"]], [0] + [1] * 13)
        with self.assertRaises(ValueError):
            self.generate(d, "dflash")

    def test_full_prefix_matches_all_arms_and_rejected_suffix_never_enters_draft(self):
        expected = reference(self.prompt, 34)
        for width in [10, 16]:
            for gdn in [False, True]:
                for mode, hint in (
                    ("ar", []),
                    ("dflash", []),
                    ("schema", expected),
                    ("wrong", [29, 30, *expected[2:]]),
                    ("header", expected[:4]),
                ):
                    with self.subTest(width=width, gdn=gdn, mode=mode):
                        d = Toy(width, gdn)
                        self.assertEqual(
                            d.full_prefix(self.prompt, 34, d.eos), expected
                        )
                        result = self.generate(d, mode, hint)
                        self.assertEqual(result["ids"], expected)
                        self.assertIsNone(d.model._hidden_states[0])
                        self.assertEqual(
                            d.capture_instance.closed, gdn and mode != "ar"
                        )
                        if d.capture_instance.closed:
                            self.assertEqual(
                                d.capture_instance.clears, len(result["log"]) - 1
                            )
                        for context in d.draft.calls:
                            self.assertEqual(
                                context, (self.prompt + expected)[: len(context)]
                            )
                        self.check_trace(result, mode, width)

    def check_trace(self, result, mode, block):
        seq = []
        last = -1
        for i, (source, offer, leaders, matched, n, nodes, elapsed) in enumerate(
            result["log"]
        ):
            self.assertGreaterEqual(elapsed, last)
            last = elapsed
            self.assertEqual(len(leaders), len(offer) + 1)
            if i == 0:
                self.assertEqual(
                    (source, offer, matched, n, nodes), ("prefill", [], 0, 1, 0)
                )
            else:
                self.assertEqual(source, mode if i == 1 or mode == "ar" else "dflash")
                self.assertEqual(
                    nodes, 1 if mode == "ar" else min(block, 35 - len(seq))
                )
            self.assertEqual(offer[:matched], leaders[:matched])
            self.assertIn(n, (matched, matched + 1))
            seq.extend(leaders[:n])
        self.assertEqual(seq, result["ids"])

    def test_short_offer_padding_does_not_get_credit(self):
        d = Toy(gdn=True)
        hint = reference(self.prompt, 4)
        result = self.generate(d, "header", hint)
        self.assertEqual(d.model.inputs[1], hint + [d.padding] * 12)
        self.assertEqual(
            result["log"][1][1:6], [hint[1:], result["ids"][1:5], 3, 4, 16]
        )
        self.assertEqual(d.capture_instance.rollbacks[0], (3, 12))
        self.assertEqual(d.draft.calls[0], self.prompt + result["ids"][:5])

    def test_first_error_keeps_only_anchor_in_cache(self):
        d = Toy(gdn=True)
        hint = reference(self.prompt, 16)
        hint[:2] = [29, d.padding]
        result = self.generate(d, "wrong", hint)
        self.assertEqual(d.model.inputs[1], [result["ids"][0], *hint[1:]])
        self.assertEqual(result["log"][1][:2], ["wrong", hint[1:]])
        self.assertEqual(d.capture_instance.rollbacks[0], (0, 15))
        self.assertEqual(result["log"][1][3:6], [0, 1, 16])
        self.assertEqual(d.draft.calls[0], self.prompt + result["ids"][:2])

    def test_anchor_mismatch_and_empty_or_one_id_fall_back(self):
        d = Toy()
        baseline = self.generate(d, "dflash")
        for hint in ([29, 1], [], [baseline["ids"][0]]):
            observed = self.generate(Toy(), "schema", hint)
            self.assertEqual(observed["ids"], baseline["ids"])
            self.assertEqual(
                [r[:-1] for r in observed["log"]], [r[:-1] for r in baseline["log"]]
            )

    def test_terminal_and_limit(self):
        d = Toy()
        hint = reference(self.prompt, 16)
        for k in (1, 2, 5, 16):
            result = self.generate(d, "schema", hint, limit=k)
            self.assertEqual(result["ids"], hint[:k])
            if k > 1:
                self.assertEqual(result["log"][1][3:6], [k - 1, k - 1, k])
        for stop in set(hint):
            expected = hint[: hint.index(stop) + 1]
            for mode in ("ar", "schema", "dflash"):
                observed = self.generate(d, mode, hint, stops=d.eos | {stop})
                self.assertEqual(observed["ids"], expected)

    def test_exceptions_clear_capture_and_features(self):
        d = Toy(gdn=True)
        d.capture_instance.rollback = lambda *_: None
        with self.assertRaisesRegex(RuntimeError, "KV cache offset"):
            self.generate(d, "dflash")
        self.assertTrue(d.capture_instance.closed)
        self.assertIsNone(d.model._hidden_states[0])

    def test_budget_and_mode_guards(self):
        d = Toy()
        for limit in (0, 4093, False):
            with self.assertRaises(ValueError):
                self.generate(d, "ar", limit=limit)
        with self.assertRaises(ValueError):
            self.generate(d, "mystery")
        with self.assertRaises(ValueError):
            self.generate(d, "wrong", [1, 3])
        with self.assertRaises(ValueError):
            self.generate(d, "schema", stops={2})

    def test_sliding_window_includes_padding_and_allows_exact_fit(self):
        d = Toy()
        d.window = 1024
        prompt = self.prompt * 252
        for mode in ("ar", "dflash", "wrong"):
            hint = [29, d.padding] if mode == "wrong" else []
            run = d.generate(prompt, mode, hint, 16, d.eos, perf_counter_ns())
            self.assertEqual(run["ids"], reference(prompt, 16))
            emitted = 0
            for source, _, _, _, n, nodes, _ in run["log"]:
                if source != "prefill":
                    self.assertLessEqual(len(prompt) + emitted - 1 + nodes, d.window)
                emitted += n
            with self.assertRaisesRegex(ValueError, "experiment window 1024"):
                d.generate(prompt, mode, hint, 17, d.eos, perf_counter_ns())
        with self.assertRaisesRegex(ValueError, "experiment window 1024"):
            d.full_prefix(prompt, 17, d.eos)

    def test_acceptance(self):
        self.assertEqual(accept([2, 3], [2, 3, 4], 3, set()), ([2, 3, 4], 2))
        self.assertEqual(accept([2, 3], [2, 0, 4], 3, {0}), ([2, 0], 1))
        self.assertEqual(accept([2, 3], [2, 3, 4], 3, {2}), ([2], 1))
        self.assertEqual(accept([2, 3], [2, 3, 4], 2, set()), ([2, 3], 2))
        self.assertEqual(accept([], [2], 1, set()), ([2], 0))
        with self.assertRaises(ValueError):
            accept([2], [2], 1, set())
