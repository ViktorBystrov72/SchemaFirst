from pathlib import Path
import sys
import unittest
from itertools import product

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from effects import (
    MODELS,
    QUALITY,
    COUNTS,
    contrast,
    draw_weights,
    gains,
    grouped,
    load,
    methods,
    paired,
    study,
)
from predict import layout


def row(i=0, ns=1_000_000, method="schema", **kw):
    fields = {k: 1 for k in COUNTS}
    fields.update({k: True for k in QUALITY})
    fields.update(
        ns=ns, slot=i % 4, text_sha="t", ids_sha="a", first=method, action="obj"
    )
    fields.update(kw)
    return dict(method=method, **fields)


def exercise(cases):
    for i, m in enumerate(MODELS):
        counters = {}
        for uid, x in cases.items():
            for rep in (0, 1):
                j = counters.get(x.suite, 0)
                counters[x.suite] = j + 1
                for k, method in enumerate(methods(x.suite)):
                    yield row(
                        (j + k) % 4,
                        (8 - (i % 3) if method == "schema" else 10) * 1000000,
                        method=method,
                        rep=rep,
                        model=m,
                        suite=x.suite,
                        id=uid,
                    )


class Effects(unittest.TestCase):
    def test_identical_controls_and_zeros(self):
        g = ["A", "A", "B", "B"]
        a = [row(i, 12) for i in range(4)]
        b = [row(i, 10) for i in range(4)]
        v = paired(a, b, g, np.array([0, 0, 1, 1]), draw_weights(["A", "B"], 13, 10))
        self.assertEqual(v["identical"]["draws"], 10)
        self.assertAlmostEqual(v["identical"]["throughput_pct"]["estimate"], 20)
        self.assertAlmostEqual(
            v["outcomes"]["strict"]["loss_upper_pct_if_zero"], 100 * (1 - 0.05**0.5)
        )
        b[0].update(strict=False, action="", ids_sha="b")
        v = paired(a, b, g, np.array([0, 0, 1, 1]), draw_weights(["A", "B"], 13, 100))
        self.assertEqual(v["same_text_other_ids"], 1)
        self.assertEqual(v["one_parsed"], 1)
        self.assertEqual(v["outcomes"]["strict"]["groups_lost"], 1)
        self.assertEqual(v["identical"]["questions"], 1)
        self.assertLess(v["identical"]["draws"], 100)
        self.assertIsNone(v["outcomes"]["strict"]["loss_upper_pct_if_zero"])

    def test_weighted_ratio(self):
        vals = np.array([[1, 1], [10, 2], [22, 2]])
        iw = np.array([0, 1, 1])
        draws = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
        p, s = grouped(vals, iw, draws)
        np.testing.assert_allclose(p, [11.0, 5 / 3])
        np.testing.assert_allclose(s, [[1.0, 1.0], [11.0, 5 / 3], [16.0, 2.0]])
        self.assertAlmostEqual(p[0] / p[1], 6.6)

    def test_independent_enumeration(self):
        # An exact enumeration, including cluster size imbalance.
        ix = np.array([0, 1, 1, 2])
        values = np.array([[5, 2], [4, 1], [2, 1], [1, 2]])
        choices = list(product(range(3), repeat=3))
        w = np.array([[draw.count(g) for g in range(3)] for draw in choices])
        point, samples = grouped(values, ix, w)
        for draw, r in zip(choices, samples, strict=True):
            hits = [v for group in draw for k, v in zip(ix, values) if group == k]
            np.testing.assert_allclose(r, np.mean(hits, axis=0))
        np.testing.assert_allclose(point, values.mean(axis=0))

    def test_change_direction(self):
        d = contrast(
            np.array([10, 6, 0.98, 0.9, 4, 13]), np.array([8, 4, 0.9, 1, 6, 15])
        )
        self.assertAlmostEqual(d["strict_change_pp"], -8.0)
        self.assertAlmostEqual(d["latency_pct"], 20.0)
        self.assertAlmostEqual(d["throughput_pct"], 25.0)
        self.assertEqual(d["extra_first_tokens"], 2)
        self.assertEqual(d["passes_saved"], 2)
        self.assertEqual(d["length_change"], 2)
        risk = gains([row()] * 48, [row()] * 48, list(range(48)), "ok")
        self.assertAlmostEqual(risk["loss_upper_pct_if_zero"], 6.05034093, places=4)

    def test_whole_plan(self):
        cases = layout()
        table = load(exercise(cases), cases)
        result = study(table, cases, draws=12)
        self.assertEqual(len(result["cells"]), 8)
        d = result["cells"]["q35_4"]["bfcl"]["pairs"]["dflash__schema"]
        self.assertEqual(d["questions"], 658)
        self.assertEqual(d["groups"], 550)
        self.assertEqual(d["same_ids"], 1316)
        self.assertAlmostEqual(d["saved_ms"]["estimate"], 2)
        size = result["larger_minus_smaller"]["graph_dot"]["q35_4__q35_27"]
        self.assertAlmostEqual(size["saved_ms"]["estimate"], 2)
        self.assertAlmostEqual(size["throughput_pct"]["low"], 100 * (10 / 6 - 10 / 8))
        first = next(exercise(cases))
        with self.assertRaises(ValueError):
            load([first, first], cases)

    def test_pcg(self):
        m = draw_weights(list(range(17)), 711, 600)
        sampled = np.random.Generator(np.random.PCG64(711)).integers(
            0, 17, size=(600, 17)
        )
        np.testing.assert_array_equal(
            m, [np.bincount(x, minlength=17) for x in sampled]
        )


if __name__ == "__main__":
    unittest.main()
