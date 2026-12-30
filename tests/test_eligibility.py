"""Unrestricted answer existence is separate from observed model correctness."""

import unittest

import numpy as np

from eligibility import FIELDS, compare, validate_observed, witness


def fixture(spec, options, *, required=True):
    root = {
        "type": "object",
        "properties": {} if spec is None else {"a": spec},
        "required": ["a"] if required else [],
    }
    case = {"kind": "single", "catalog": [{"name": "tool", "parameters": root}]}
    return case, {"gold": {"a": options}}


class Existence(unittest.TestCase):
    def test_empty_list_is_not_an_option(self):
        rows = fixture({"type": "array"}, [], required=False)
        for flag in (False, True):
            self.assertEqual(witness(*rows, flag), (None, ["a"]))
        rows = fixture({"type": "array"}, [[]])
        self.assertEqual(witness(*rows, True)[0]["arguments"], {"a": []})

    def test_optional_empty_is_omitted(self):
        rows = fixture({"type": "integer"}, [""], required=False)
        self.assertEqual(witness(*rows, True)[0]["arguments"], {})
        rows = fixture({"type": "integer"}, [""])
        self.assertEqual(witness(*rows, False)[0]["arguments"], {"a": ""})
        self.assertEqual(witness(*rows, True), (None, ["a"]))

    def test_missing_or_undeclared_fields(self):
        rows = fixture(None, [1])
        self.assertIsNotNone(witness(*rows, False)[0])
        self.assertEqual(witness(*rows, True), (None, ["a"]))
        rows[1]["gold"].clear()
        self.assertEqual(witness(*rows, False), (None, ["a"]))

    def test_nested_enum_and_typed_alternatives(self):
        rows = fixture({"type": "array", "items": {"enum": [7]}}, [[7.0], [True], [7]])
        self.assertIs(type(witness(*rows, True)[0]["arguments"]["a"][0]), int)
        self.assertIs(type(witness(*rows, False)[0]["arguments"]["a"][0]), float)
        rows[1]["gold"]["a"].pop()
        self.assertEqual(witness(*rows, True), (None, ["a"]))

    def test_required_null_is_real(self):
        self.assertEqual(
            witness(*fixture({"type": "null"}, [None]), True)[0]["arguments"],
            {"a": None},
        )

    def test_root_constraint(self):
        case, gold = fixture({"type": "string"}, [""])
        case["catalog"][0]["parameters"]["enum"] = [{}]
        with self.assertRaisesRegex(ValueError, "root"):
            witness(case, gold, True)

    def test_impossible_observed_credit(self):
        feasible = {"strict": set(), "ok": {"b"}}
        validate_observed("b", dict(strict=False, ok=True), feasible)
        with self.assertRaisesRegex(ValueError, "impossible credit"):
            validate_observed("b", dict(strict=True, ok=True), feasible)

    def test_paired_deltas(self):
        a = {k: np.array([1, 3, 7, 2], float) for k in FIELDS}
        b = {k: x + np.array([1, 2, 3, 1]) for k, x in a.items()}
        for result in compare(b, a).values():
            self.assertEqual(result["estimate"], 1)
            self.assertAlmostEqual(result["low"], 1.05)
            self.assertAlmostEqual(result["high"], 2.95)
        with self.assertRaisesRegex(ValueError, "paired"):
            compare(a, {k: x[:2] for k, x in b.items()})


if __name__ == "__main__":
    unittest.main()
