"""Secondary contrasts on public inputs with artificial times."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import effects
import formats as fm


def artificial(features):
    for (m, uid), f in features.items():
        s = f["suite"]
        if s == "bfcl":
            continue
        i = int(uid.rsplit("-", 1)[1])
        for j, method in enumerate(fm.METHODS):
            for rep in (0, 1):
                r = dict.fromkeys(effects.COUNTS, 0)
                success = (i + j + rep) % 4 != 0
                r.update(dict.fromkeys(effects.QUALITY, success))
                first = "dflash" if method == "schema" and rep == 1 else method
                slot = (i + j) % 4
                mark = f"{i}-{rep}-{method}"
                r.update(
                    model=m,
                    id=uid,
                    suite=s,
                    rep=rep,
                    method=method,
                    slot=slot if rep == 0 else 3 - slot,
                    first=first,
                    prompt_len=f["prompt_len"],
                    block=f["block"],
                    prefix_len=f["prefix_len"] if j >= 2 else 0,
                    accepted=1
                    if first == "schema"
                    else (2 if first == "dflash" else 0),
                    rounds=12 + i - j,
                    length=100 + i,
                    ns=(1200 + 20 * i - j * (i + rep + len(s))) * 1000000 + i,
                    action=mark if success else "",
                    ids_sha=mark,
                    text_sha=mark,
                    semantic=(i + j + rep) % 8 != 0,
                )
                yield r


def reference(table, cases, draws):
    cells = {m: {} for m in fm.MODELS}
    for name, suites in fm.FORMS.items():
        labels = sorted({c.group for c in cases.values() if c.suite in suites})
        idx = {k: i for i, k in enumerate(labels)}
        weights = effects.draw_weights(labels, effects.SEEDS[name], draws)
        for m in fm.MODELS:
            for s in suites:
                cells[m][s] = effects.cell(table, m, s, cases, idx, weights)[0]
    return dict(draws=draws, seeds=effects.SEEDS, cells=cells)


class FormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.cases = fm.load_cases(), fm.layout()
        cls.features = fm.public_features(fm.rows(fm.FEATURES), cls.cases)

    def test_shape(self):
        text = "From A to B, the cost is 7. From B to C, the cost is 11."
        self.assertEqual(fm.graph_shape(text), (2, "path"))
        self.assertEqual(fm.graph_shape(text.replace("to C", "to A")), (2, "cycle"))
        for invalid in (
            text + "!",
            text.replace("From B", "From D"),
            text.replace("to C", "to B"),
            text.split(". ")[0] + ".",
        ):
            with self.assertRaises(ValueError):
                fm.graph_shape(invalid)

    def test_alignment(self):
        labels, order, masks = fm.align(self.public, self.cases, "graph")
        self.assertEqual(len(set(labels)), 48)
        self.assertEqual(len(order), 5)
        self.assertEqual(
            sorted(int(f.sum()) for f in masks.values()), [8] * 6 + [16] * 3 + [24] * 2
        )
        a, b = order["graph_dot"][:2]
        changed = dict(self.cases)
        changed[a], changed[b] = changed[b], changed[a]
        with self.assertRaisesRegex(ValueError, "task number"):
            fm.align(self.public, changed, "graph")
        labels, order, masks = fm.align(self.public, self.cases, "sql")
        self.assertEqual(labels[2], "sql-fixed-10")
        self.assertEqual(masks["same_projection"].sum(), 12)
        self.assertEqual(masks["other_projection"].sum(), 36)
        uid = order["sql_variable"][0]
        row = deepcopy(self.public[uid])
        row["messages"][0]["content"] = row["messages"][0]["content"][:-1] + "view."
        with self.assertRaisesRegex(ValueError, "SQL mismatch"):
            fm.align({**self.public, uid: row}, self.cases, "sql")

    def test_inputs(self):
        for name in fm.FORMS:
            _, order, _ = fm.align(self.public, self.cases, name)
            for a, b in fm.CONTRASTS:
                if a not in order:
                    continue
                for model in fm.MODELS:
                    inp = fm.input_stats(
                        *[[self.features[model, i] for i in order[s]] for s in (a, b)]
                    )
                    if name == "sql":
                        self.assertEqual((inp["equal_hint"], inp["equal_k"]), (48, 48))
                        self.assertEqual(
                            inp["p_delta"], 1 if model.startswith("g4_") else -0.5
                        )
                    else:
                        self.assertEqual(inp["equal_hint"], 0)
                        if a == "graph_csv" and model.startswith("q35_"):
                            self.assertEqual(
                                (inp["equal_k"], inp["k_left"], inp["p_delta"]),
                                (48, 4, -20),
                            )
                        else:
                            self.assertEqual(inp["equal_k"], 0)

    def test_pairs(self):
        v = np.zeros((2, 16))
        v[:, :2] = np.array([[30, 10], [90, 60]]) * 1e6
        v[:, 2:6] = [[4, 3, 0, 2], [7, 5, 1, 1]]
        v[0, 10] = 1
        w = np.array([[2, 0], [1, 1], [0, 2]])
        point, boot = fm.estimates(v, w)
        self.assertAlmostEqual(point["throughput_pct"], 50 / 70 * 100)
        np.testing.assert_allclose(boot["throughput_pct"], [200, 50 / 70 * 100, 50])
        self.assertEqual(point["passes_saved"], 1.5)
        self.assertEqual(point["extra_first_tokens"], 1.0)
        self.assertEqual(point["strict_change_pp"], 50)
        other = v.copy()
        other[:, 0] -= 8e6
        other[0, 10] = 0
        inputs = [dict(prefix_len=3, prompt_len=4, schema=[1, 2, 3])] * 2
        diff = fm.difference(inputs, inputs, (point, boot), fm.estimates(other, w))
        self.assertEqual(diff["saved_ms"], dict(estimate=8, low=8, high=8))
        self.assertAlmostEqual(diff["throughput_pp"]["estimate"], 16 / 70 * 100)
        self.assertEqual(diff["schema_strict_pp"]["estimate"], 50)
        self.assertAlmostEqual(
            diff["throughput_pp"]["low"],
            np.quantile([80, 16 / 70 * 100, 8 / 60 * 100], 0.025),
        )
        small = fm.describe(*fm.estimates(v, w, np.array([False, True])), 1)
        self.assertEqual(small["draws"], 2)
        self.assertEqual(small["saved_ms"]["estimate"], 30)
        self.assertEqual(small["schema_strict_pct"]["estimate"], 0)

    def test_matrix_and_mismatch(self):
        table = effects.load(artificial(self.features), self.cases)
        ref = reference(table, self.cases, 48)
        result = fm.study(table, ref, self.public, self.cases, self.features, draws=48)
        self.assertTrue(json.dumps(result, allow_nan=False))
        for v in result["models"].values():
            self.assertEqual(len(v["contrasts"]), 3)
            self.assertEqual(len(v["cells"]), 7)
            self.assertEqual(v["graphs"]["graph_csv"]["edges_4_cycle"]["questions"], 8)
            self.assertEqual(v["sql"]["same_projection"]["questions"], 12)
            for s, cell in v["cells"].items():
                self.assertEqual(cell["schema_applied_pct"]["estimate"], 50)
                self.assertEqual(cell["schema_direct_tokens"]["estimate"], 0.5)
                self.assertEqual(cell["schema_accepted"]["estimate"], 1.5)
                self.assertEqual(cell["saved_ms"]["estimate"], 24 + len(s))
                self.assertEqual(cell["schema_strict_pct"]["estimate"], 75)
                self.assertEqual(cell["ar_semantic_pct"]["estimate"], 87.5)
        key, s = "q35_4", "graph_csv"
        expected = ref["cells"][key][s]
        expected["pairs"]["dflash__schema"]["saved_ms"]["low"] += 0.1
        with self.assertRaisesRegex(ValueError, "effects mismatch"):
            fm.check_effects(result["models"][key]["cells"][s], expected)
        f = next(
            f for (m, _), f in self.features.items() if m == key and f["suite"] == s
        )
        table[key, s, "schema"][f["id"], 0]["prompt_len"] += 1
        with self.assertRaisesRegex(ValueError, "changed input"):
            fm.observations(table, key, s, [f])


if __name__ == "__main__":
    unittest.main()
