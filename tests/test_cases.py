"""CPU-only public input and synthetic scoring checks. Never read test labels."""

from collections import Counter
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import cases
import quality


def selected(props, required=()):
    return {
        "kind": "single",
        "suite": "bfcl",
        "catalog": [
            {
                "name": "tool",
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": list(required),
                },
            }
        ],
    }


class Tokenizer:
    eos_token_ids = {2, 1}

    def __init__(self):
        self.encoded = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        return messages[0]["content"]

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Special tokens already added by template")
        self.encoded.append(text)
        return list(text.encode("utf-8"))


class PublicCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(
            Path, "read_bytes", autospec=True, side_effect=Path.read_bytes
        ) as read:
            cls.rows = cases.load_cases()
            if [args.args[0].name for args in read.call_args_list] != [
                "requests.jsonl"
            ]:
                raise AssertionError("Only public requests may be read here")

    def test_coverage(self):
        self.assertEqual(len(self.rows), 994)
        bfcl = [x for x in self.rows.values() if x["suite"] == "bfcl"]
        self.assertEqual(len(bfcl), 658)
        self.assertEqual(len(set(map(cases.group, bfcl))), 554)
        self.assertEqual(sum(len(r["messages"]) == 2 for r in bfcl), 11)
        self.assertEqual(sum(r["id"].startswith("simple_python_") for r in bfcl), 400)
        self.assertEqual(len({cases.group(r) for r in self.rows.values()}), 650)
        for row in self.rows.values():
            self.assertTrue(
                {"gold", "answer", "expected", "edges", "group"}.isdisjoint(row)
            )
            self.assertEqual(cases.limit(row), 256 if row["kind"] == "graph" else 96)
            self.assertEqual(cases.hint_ids(None, row, "ar", 16), [])
            self.assertEqual(cases.hint_ids(None, row, "dflash", 16), [])

    def test_fixed_prompt_and_source_context(self):
        tok = Tokenizer()
        for row in self.rows.values():
            prompt = bytes(cases.prompt_ids(tok, row)).decode()
            self.assertEqual(tok.messages, [{"role": "user", "content": prompt}])
            self.assertEqual(
                tok.kwargs,
                {
                    "date_string": "29 Dec 2026",
                    "tokenize": False,
                    "enable_thinking": False,
                    "add_generation_prompt": True,
                },
            )
            for message in row["messages"]:
                self.assertIn(message["content"], prompt)
            if row["suite"] == "bfcl":
                self.assertIn(json.dumps(row["catalog"][0], ensure_ascii=False), prompt)
            else:
                self.assertIn(row["instruction"], prompt)

    def test_corruption_and_caps(self):
        tok = Tokenizer()
        for width in (10, 16):
            for row in self.rows.values():
                full = cases.hint_ids(tok, row, "schema", width)
                self.assertTrue(2 <= len(full) <= width)
                if row["suite"] == "bfcl":
                    head = cases.hint_ids(tok, row, "header", width)
                    self.assertEqual(head, full[: len(head)])
                    self.assertEqual(tok.encoded[-4:-2], tok.encoded[-2:])
                else:
                    bad = cases.hint_ids(tok, row, "wrong", width)
                    self.assertEqual(bad, [full[0], 1, *full[2:]])
                    self.assertNotEqual(bad, full)

    def test_format_hints_are_blind_to_actual_values(self):
        for suite, expected in [
            ("graph_text", "A to "),
            (
                "sql_variable",
                "SELECT shipment_id, city, weight FROM shipments WHERE city = '",
            ),
        ]:
            rows = [x for x in self.rows.values() if x["suite"] == suite]
            self.assertEqual({cases.hint_text(x, "schema") for x in rows}, {expected})
        for suite, start, count in [
            ("graph_text", "From A ", 16),
            ("sql_variable", "List shipment_id, city, weight ", 12),
            ("sql_fixed", "List shipment_id, city, weight ", 48),
        ]:
            rows = [x for x in self.rows.values() if x["suite"] == suite]
            self.assertEqual(
                sum(x["messages"][0]["content"].startswith(start) for x in rows), count
            )

    def test_graph_input_coverage(self):
        groups = {}
        shapes = Counter()
        for x in self.rows.values():
            if x["kind"] != "graph":
                continue
            k = cases.group(x)
            text = x["messages"][0]["content"]
            self.assertEqual(groups.setdefault(k, text), text)
            if x["format"] != "dot":
                continue
            edges = re.findall(
                r"From ([A-Z]) to ([A-Z]), the cost is ([1-9][0-9]*)\.", text
            )
            self.assertEqual(
                " ".join(f"From {a} to {b}, the cost is {w}." for a, b, w in edges),
                text,
            )
            self.assertEqual(len({(a, b) for a, b, _ in edges}), len(edges))
            self.assertTrue(all(a != b for a, b, _ in edges))
            self.assertTrue(all(e[1] == f[0] for e, f in zip(edges, edges[1:])))
            cycle = edges[0][0] == edges[-1][1]
            self.assertEqual(
                len({x for a, b, _ in edges for x in (a, b)}), len(edges) + 1 - cycle
            )
            shapes[len(edges), cycle] += 1
        self.assertEqual(len(groups), 48)
        self.assertEqual(shapes, {(n, c): 8 for n in (2, 4, 7) for c in (True, False)})

    def test_first_required_and_empty(self):
        for kind, tail in [
            ("string", ' "'),
            ("array", " ["),
            ("object", " {"),
            ("number", ""),
        ]:
            props = {"other": {"type": "number"}, "a": {"type": kind}}
            row = selected(props, ["a"])
            self.assertEqual(
                cases.hint_text(row, "schema"),
                '{"name": "tool", "arguments": {"a":' + tail,
            )
            self.assertEqual(
                cases.hint_text(row, "header"), '{"name": "tool", "arguments": {"'
            )
            self.assertTrue(
                cases.hint_text(selected(props), "schema").endswith('"other":')
            )
        empty = selected({})
        self.assertEqual(
            cases.hint_text(empty, "header"), cases.hint_text(empty, "schema")
        )
        self.assertEqual(json.loads(cases.hint_text(empty, "schema"))["arguments"], {})

    def test_header_cross_token_alignment(self):
        row = selected({"a": {"type": "integer"}})
        tok = Tokenizer()
        tok.encode = (
            lambda text, **kwargs: [1, 2, 3] if text.endswith('"') else [1, 2, 4, 5]
        )
        self.assertEqual(cases.hint_ids(tok, row, "header", 16), [1, 2])
        self.assertEqual(cases.hint_ids(tok, row, "schema", 16), [1, 2, 4, 5])

    def test_fail_closed(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                cases.load_cases()
        fake = {"u": {"id": "u", "group": "other"}}
        with (
            patch.object(quality, "load_cases", return_value={"u": selected({})}),
            patch.object(quality, "read_pinned", return_value=fake),
        ):
            with self.assertRaisesRegex(ValueError, "groups"):
                quality.load_answers()
        with self.assertRaises(ValueError):
            cases.hint_ids(Tokenizer(), selected({}), "wrong", 16)
        with self.assertRaises(ValueError):
            cases.hint_ids(Tokenizer(), {"suite": "sql_fixed"}, "header", 16)
        with self.assertRaises(ValueError):
            cases.hint_ids(Tokenizer(), selected({}), "header", 1)
        tok = Tokenizer()
        tok.encode = lambda *args, **kwargs: [1]
        with self.assertRaisesRegex(ValueError, "too short"):
            cases.hint_ids(tok, {"suite": "graph_text"}, "wrong", 16)


class Quality(unittest.TestCase):
    def test_schema_and_gold_are_separate(self):
        row = selected({"x": {"type": "integer", "enum": [2]}}, ["x"])
        for value, valid, ok in [
            (1, False, True),
            (2, True, False),
            (True, False, False),
            (1.0, False, False),
        ]:
            q = quality.score(
                row,
                {"gold": {"x": [1]}},
                json.dumps({"name": "tool", "arguments": {"x": value}}),
                True,
            )
            self.assertEqual(
                (q["valid"], q["ok"], q["strict"], q["semantic"]),
                (valid, ok, False, ok),
            )
            self.assertTrue(q["action"])

    def test_optional_and_recursive_types(self):
        row = selected(
            {
                "xs": {"type": "array", "items": {"type": "integer"}},
                "z": {"type": "string"},
            },
            ["xs"],
        )
        target = {"gold": {"xs": [[1, 2]], "z": ["", "ab"]}}
        for args, valid, ok in [
            ({"xs": [1, 2]}, True, True),
            ({"xs": [1, 2], "z": "ab"}, True, True),
            ({"xs": [2, 1]}, True, False),
            ({"xs": [True, 2]}, False, False),
            ({"xs": [1, 2], "extra": 2}, False, False),
            ({}, False, False),
        ]:
            q = quality.score(
                row, target, json.dumps({"name": "tool", "arguments": args}), True
            )
            self.assertEqual(
                (q["valid"], q["ok"], q["strict"]), (valid, ok, ok and valid)
            )
        raw = '{"name":"tool","arguments":{"xs":[1,2]}}'
        self.assertFalse(quality.score(row, {"gold": {"xs": []}}, raw, True)["ok"])
        q = quality.score(row, target, raw, True)
        self.assertEqual(
            q,
            quality.score(
                row, target, ' { "arguments": {"xs":[1,2]}, "name":"tool" }\n', True
            ),
        )
        self.assertFalse(
            quality.score(row, target, raw.replace("tool", "other"), True)["valid"]
        )

    def test_terminal_and_malformed(self):
        row = selected({"x": {"type": "number"}}, ["x"])
        target = {"gold": {"x": [1]}}
        raw = '{"name":"tool","arguments":{"x":1}}'
        self.assertTrue(quality.score(row, target, raw, True)["strict"])
        self.assertFalse(any(quality.score(row, target, raw, False).values()))
        for s in [
            "",
            raw + raw,
            "note " + raw,
            raw[:-1],
            raw.replace("1", '1,"x":1'),
            raw.replace("1", "NaN"),
            raw.replace("1", "1e999"),
            raw.replace("1", r'"\ud800"'),
            raw.replace('"x":1', '"x":1,"x":2'),
            raw.replace('"name":', '"other":1,"name":'),
        ]:
            q = quality.score(row, target, s, True)
            self.assertTrue(q.pop("done"))
            self.assertFalse(any(q.values()))

    def test_graph_closed_formats(self):
        target = {"edges": [["A", "B", 3]]}
        valid = {
            "csv": "source,target,weight\nA,B,3",
            "dot": "digraph G {\nA -> B [weight=3];\n}",
            "xml": '<graph directed="true"><edge source="A" target="B" weight="3"/></graph>',
            "json": '{"directed":true,"edges":[{"source":"A","target":"B","weight":3}]}',
            "text": "A to B costs 3.",
        }
        actions = set()
        for fmt, s in valid.items():
            row = {"kind": "graph", "format": fmt}
            q = quality.score(row, target, s, True)
            self.assertTrue(all(q.values()))
            actions.add(q["action"])
            self.assertFalse(
                quality.score(row, target, s.replace("3", "4"), True)["ok"]
            )
            self.assertFalse(
                quality.score(row, target, s.replace("A", "C"), True)["ok"]
            )
        self.assertEqual(len(actions), 1)
        for fmt, s in [
            ("csv", valid["csv"] + "\nA,B,5"),
            ("text", "A to B costs 3.\nA to B costs 3."),
            ("dot", valid["dot"].replace("A ->", "Q; A ->")),
            ("dot", valid["dot"].replace("=3", "=3,color=red")),
            ("xml", valid["xml"].replace("source=", 'id="5" source=')),
            ("xml", valid["xml"].replace("<graph", '<graph xmlns:x="other"')),
            ("xml", "<!DOCTYPE graph>" + valid["xml"]),
            ("json", valid["json"].replace('"edges":', '"nodes":["A","B"],"edges":')),
            ("json", valid["json"].replace("3", "true")),
            ("json", valid["json"].replace("3", "3.0")),
            ("json", valid["json"].replace("3", '3,"weight":3')),
        ]:
            q = quality.score({"kind": "graph", "format": fmt}, target, s, True)
            self.assertFalse(q["valid"] or q["semantic"] or q["action"])

    def test_order_and_fragment_diagnostics(self):
        target = {"edges": [["A", "B", 3], ["B", "A", 1]]}
        row = {"kind": "graph", "format": "text"}
        first, second = "A to B costs 3.", "B to A costs 1."
        q = quality.score(row, target, second + "\n" + first, True)
        self.assertTrue(q["ok"] and q["valid"])
        self.assertFalse(q["ordered"] or q["strict"])
        self.assertEqual(
            q["action"],
            quality.score(row, target, first + "\n" + second, True)["action"],
        )
        q = quality.score(row, target, first + " " + second, True)
        self.assertTrue(q["semantic"])
        self.assertFalse(q["valid"] or q["ok"] or q["action"])
        doc = (
            '<graph directed="true"><edge source="{}" target="{}" weight="{}"/></graph>'
        )
        row["format"] = "xml"
        text = "\n".join(doc.format(*edge) for edge in target["edges"])
        q = quality.score(row, target, text, True)
        self.assertTrue(q["semantic"])
        self.assertFalse(q["strict"] or q["valid"] or q["ok"] or q["action"])
        self.assertFalse(quality.score(row, target, text + "\nother", True)["semantic"])

    def test_restricted_sql(self):
        row = {"kind": "sql"}
        target = {
            "expected": {"columns": ["city", "weight"], "city": "Rome", "threshold": 22}
        }
        raw = "SELECT city, weight FROM shipments WHERE city = 'Rome' AND weight >= 22;"
        q = quality.score(row, target, raw, True)
        self.assertTrue(q["ok"] and q["valid"] and q["strict"] and q["semantic"])
        self.assertEqual(
            q, quality.score(row, target, raw.replace("SELECT", "select"), True)
        )
        for s in [
            raw + " -- more",
            raw + raw,
            raw.replace("city, weight", "weight, city"),
            raw.replace(">=", ">"),
            raw.replace("Rome", "rome"),
            raw.replace("22", "20"),
            raw.replace("city,", "'Oslo',"),
            raw.replace("city,", "customer,"),
        ]:
            self.assertFalse(quality.score(row, target, s, True)["semantic"])
        for s in [
            raw.replace("city,", "'Rome' AS city,"),
            raw.replace("city = 'Rome'", "'Rome' = city"),
            raw.replace(
                "city = 'Rome' AND weight >= 22", "weight >= 22 AND city = 'Rome'"
            ),
        ]:
            q = quality.score(row, target, s, True)
            self.assertTrue(q["semantic"])
            self.assertFalse(q["valid"] or q["ok"] or q["strict"] or q["action"])
