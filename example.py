"""Preview a tool request or compare DFlash with one SchemaFirst proposal locally."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
import assets  # noqa: E402
import cases  # noqa: E402

TOOL = {
    "name": "route",
    "description": "Look up a route between two cities.",
    "parameters": {
        "type": "object",
        "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}},
        "required": ["origin", "destination"],
    },
}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key in tool definition")
    return obj


def load_tool(path, *, mcp=False):
    tool = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    cases.digest(tool)  # Require finite numbers and valid UTF-8.
    if (
        not isinstance(tool, dict)
        or not isinstance(tool.get("name"), str)
        or not tool["name"].strip()
    ):
        raise ValueError("Expected one function with a nonempty name")
    if "inputSchema" in tool and "parameters" in tool:
        raise ValueError("Do not mix inputSchema and parameters")
    if mcp:
        # Only a selected tools/list item enters this local model example.
        # It does not need server metadata, return schemas, icons or annotations.
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("Expected one tool with inputSchema of type object")
        if "description" in tool and not isinstance(tool["description"], str):
            raise ValueError("Expected a string description")
        tool = {key: tool[key] for key in ("name", "description") if key in tool}
        tool["parameters"] = dict(schema)
        tool["parameters"].setdefault("properties", {})
    params = tool.get("parameters")
    if not isinstance(params, dict) or params.get("type", "object") != "object":
        raise ValueError("Expected an object schema under parameters")
    props, keys = params.get("properties"), params.get("required", [])
    if not isinstance(props, dict) or not all(
        isinstance(v, dict) and isinstance(v.get("type", ""), str)
        for v in props.values()
    ):
        raise ValueError(
            "Expected schema objects in parameters.properties with at most one type each"
        )
    if (
        not isinstance(keys, list)
        or not all(isinstance(k, str) and k in props for k in keys)
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Expected distinct required names declared in properties")
    return tool


def make_case(csv, schema, request, *, mcp=False):
    if request is None:
        if schema:
            raise ValueError("Provide --request with --schema or --mcp-tool")
        request = (
            "From A to B, the cost is 3. From B to C, the cost is 5."
            if csv
            else "Find a route from Oslo to Riga."
        )
    if not request.strip():
        raise ValueError("Provide a nonempty request")
    row = dict(id="example", messages=[dict(role="user", content=request)])
    if csv:
        return dict(
            **row,
            kind="graph",
            suite="graph_csv",
            catalog=[],
            instruction="Return the directed graph as CSV with header source,target,weight and one row per edge in order. Return only CSV.",
        )
    return dict(
        **row,
        kind="single",
        suite="bfcl",
        catalog=[load_tool(schema, mcp=mcp) if schema else TOOL],
    )


def summary(event, prompt):
    if event["prompt_sha"] != cases.digest(prompt) or event["prompt_len"] != len(
        prompt
    ):
        raise ValueError("The tokenized input changed across methods")
    log = event["log"]
    first = log[1] if len(log) > 1 else None
    return dict(
        text=event["text"],
        output_ids=event["ids"],
        reached_eos=event["done"],
        target_passes_including_prefill=len(log),
        dflash_calls=sum(step[0] == "dflash" for step in log),
        accepted_tokens=sum(step[3] for step in log),
        first_source=first[0] if first else None,
        first_proposed_ids=first[1] if first else [],
        first_accepted_ids=first[1][: first[3]] if first else [],
        pilot_ms=event["ns"] / 1e6,
    )


def compare(row, model, root):
    import device
    from engine import Engine

    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
    )
    with device.exclusive():
        assets.manifest(model, root)  # Verify both pinned snapshots before loading.
        engine = Engine(*assets.paths(model, root))
        if engine.block_size != assets.block_width(model):
            raise ValueError("Unexpected verification width for this model")
        prompt = cases.prompt_ids(engine.tokenizer, row)
        capacity = min(engine.max_context, engine.window or engine.max_context)
        budget = cases.limit(row)
        if len(prompt) + budget > capacity:
            raise ValueError(
                f"Shorten the request or schema. {len(prompt)} prompt tokens plus "
                f"{budget} output tokens exceed the {capacity}-token window."
            )
        device.warmup(engine)
        events = {
            method: device.trial(engine, row, method, model, 0, 0, slot)
            for slot, method in enumerate(("dflash", "schema"))
        }
        return dict(
            input_ids=prompt,
            schema_ids_including_anchor=events["schema"]["hint"],
            methods={k: summary(event, prompt) for k, event in events.items()},
            same_output_ids=events["dflash"]["ids"] == events["schema"]["ids"],
            note="One warmed trial per method in fixed order. Timings are illustrative. Equal IDs include any EOS and do not establish correctness.",
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="No downloads or tool execution. Output on stdout may reveal inputs and token IDs. Use non-sensitive data.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview",
        action="store_true",
        help="Show the untokenized request and proposal (default)",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Use verified local weights on an Apple silicon Mac on AC power",
    )
    parser.add_argument(
        "--model",
        choices=assets.MODELS,
        default="q35_4",
        help="Target and draft pair (default: q35_4)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=assets.CACHE,
        help="Weight cache used by code/assets.py",
    )
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument(
        "--schema",
        type=Path,
        metavar="FILE",
        help="JSON function with name and parameters.properties. Requires --request",
    )
    kind.add_argument(
        "--mcp-tool",
        type=Path,
        metavar="FILE",
        help="One selected MCP tools/list item with name and inputSchema. Requires --request",
    )
    kind.add_argument(
        "--csv", action="store_true", help="Serialize a weighted graph as CSV"
    )
    parser.add_argument("--request", help="User text, or - for standard input")
    args = parser.parse_args(argv)
    try:
        request = sys.stdin.read() if args.request == "-" else args.request
        row = make_case(
            args.csv,
            args.schema or args.mcp_tool,
            request,
            mcp=args.mcp_tool is not None,
        )
        report = dict(
            mode="run" if args.run else "preview",
            model=args.model,
            messages=cases.messages(row),
            proposal_before_tokenization=cases.hint_text(row, "schema"),
            block_width_including_anchor=assets.block_width(args.model),
            output_budget=cases.limit(row),
        )
        if args.run:
            report.update(compare(row, args.model, args.root))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
