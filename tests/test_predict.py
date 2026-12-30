"""Forecast tests use artificial times exclusively."""

import io
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import predict as p


def artificial(cases):
    for mi, model in enumerate(p.MODELS):
        w = 10 if model == "llama_8" else 16
        for j, (uid, c) in enumerate(cases.items()):
            k = 1 + ((j if c.suite == "bfcl" else len(c.suite)) + mi) % (w - 1)
            yield dict(
                model=model,
                id=uid,
                suite=c.suite,
                block=w,
                prefix_len=k + 1,
                prompt_len=70 + (j % 23) * 8 + mi,
            )


def assignments(rows, training=False, controls=False):
    for item in rows:
        if training and not p.source_key(item["model"], item["suite"]):
            continue
        for rep in (0, 1):
            base = 9000 + 200 * rep + 7 * item["prompt_len"]
            before = item["prefix_len"]
            yield dict(item, rep=rep, method="dflash", ns=base, prefix_len=0)
            yield dict(item, rep=rep, method="schema", ns=base - 100 * (before - 6))
            if controls:
                yield dict(item, rep=rep, method="ar", ns=base * 3, prefix_len=0)
                kind = "header" if item["suite"] == "bfcl" else "wrong"
                yield dict(item, rep=rep, method=kind, ns=base * 2)


def save(path, rows):
    with path.open("wb") as dst:
        for r in rows:
            dst.write(p.encode(r) + b"\n")


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = p.layout()
        cls.rows = list(artificial(cls.cases))
        cls.inputs = p.features(cls.rows, cls.cases)
        cls.train = p.times(assignments(cls.rows, training=True), cls.inputs, True)
        cls.full = p.times(assignments(cls.rows, controls=True), cls.inputs, False)
        cls.bundle = p.manifest(cls.inputs, cls.train, "synthetic")
        cls.meta = json.loads(cls.bundle["model.json"])
        cls.pred = {
            (r["model"], r["id"]): r["y_hat"]
            for r in map(json.loads, cls.bundle["predictions.jsonl"].splitlines())
        }

    def test_folds(self):
        self.assertEqual(len(self.inputs), 7952)
        self.assertEqual(len(self.train), 2406)
        self.assertEqual(len(self.full), 7952)
        sizes = p.group_layout(self.cases)
        self.assertEqual([len(a) for a in sizes.values()], [550, 48, 48])
        self.assertEqual(
            self.cases["live_simple_63-29-3"], self.cases["live_simple_57-26-1"]
        )
        for i in range(48):
            graph = [
                self.cases[f"{s}-{i:02}"] for s in ("json", "csv", "dot", "xml", "text")
            ]
            self.assertEqual(len({(g.group, g.fold) for g in graph}), 1)
            self.assertEqual(
                self.cases[f"sql-fixed-{i}"].group,
                self.cases[f"sql-variable-{i}"].group,
            )
        self.assertEqual([f["n"] for f in self.meta["folds"]], [1875, 1770, 1791, 1782])
        self.assertEqual(
            [f["n_groups"] for f in self.meta["folds"]], [448, 448, 449, 449]
        )
        self.assertEqual(
            self.meta["predictions_sha256"], p.sha(self.bundle["predictions.jsonl"])
        )
        # Function names alone do not join cases.
        names = [
            (r["catalog"][0]["name"], self.cases[r["id"]].fold)
            for r in p.jsonl(p.REQUESTS)
            if r["suite"] == "bfcl"
        ]
        count = Counter(n for n, _ in set(names))
        self.assertEqual(
            (sum(i > 1 for i in count.values()), sum(count[n] > 1 for n, _ in names)),
            (43, 201),
        )

    def test_transitive(self):
        def task(i, text, props):
            return dict(
                id=i,
                suite="bfcl",
                catalog=[props],
                messages=[dict(role="user", content=text)],
            )

        rows = [
            task("c", "a  b", {"c": 2}),
            task("b", "Ａ B", {"a": 1, "b": 3}),
            task("a", "x", {"b": 3, "a": 1}),
        ]
        for seq in (rows, rows[::-1]):
            self.assertEqual(p.connected(seq), dict(a="a", b="a", c="a"))
        with self.assertRaises(ValueError):
            p.connected(rows + rows[:1])

    def test_no_leak(self):
        # Changing all times in a fold must leave its predictions intact.
        modified = {
            k: ([1, 2, 3, 4] if self.inputs[k].case.fold == 0 else t)
            for k, t in self.train.items()
        }
        self.assertEqual(p.train_fold(self.inputs, modified, 0), self.meta["folds"][0])
        self.assertNotEqual(
            p.train_fold(self.inputs, modified, 1), self.meta["folds"][1]
        )
        # Reject other families and held-out formats in fitting.
        for model, suite in (
            ("g4_12", "bfcl"),
            ("q35_4", "graph_xml"),
            ("q3_4", "graph_json"),
        ):
            r = next(
                r for r in self.rows if r["model"] == model and r["suite"] == suite
            )
            with self.assertRaisesRegex(ValueError, "unexpected"):
                p.times(assignments([r]), self.inputs, True)
        with self.assertRaisesRegex(ValueError, "training boundary"):
            p.manifest(self.inputs, self.full, "x")
        # A deliberately split group must block the fit.
        broken = self.inputs.copy()
        key = ("q35_4", "csv-00")
        x = broken[key]
        broken[key] = replace(x, case=replace(x.case, fold=(x.case.fold + 1) % 4))
        with self.assertRaisesRegex(ValueError, "overlapping group"):
            p.train_fold(broken, self.train, x.case.fold)

    def test_reject_features(self):
        for update in (
            {"prompt_len": False},
            {"prompt_len": 0},
            {"prefix_len": -1},
            {"prefix_len": 17},
            {"block": 10},
            {"suite": "unknown"},
            {"model": "bad"},
            {"id": "absent"},
        ):
            with self.assertRaises(ValueError) as caught:
                p.features([self.rows[0] | update], self.cases)
            self.assertNotIn("missing feature", str(caught.exception))
        for bad in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                p.features(bad, self.cases)
        self.assertEqual(self.inputs, p.features(reversed(self.rows), self.cases))

    def test_reject_rows(self):
        train = list(assignments(self.rows, training=True))
        self.assertEqual(self.train, p.times(reversed(train), self.inputs, True))
        for update in (
            {"rep": 2},
            {"rep": True},
            {"ns": 0},
            {"ns": -1},
            {"ns": True},
            {"ns": 1.2},
            {"ns": 2**63},
            {"method": "demo"},
            {"prompt_len": 9999},
            {"block": 99},
            {"prefix_len": 0},
            {"suite": "other"},
            {"id": "absent"},
        ):
            with self.assertRaises(ValueError) as caught:
                p.times([train[1] | update], self.inputs, True)
            self.assertNotIn("missing timing", str(caught.exception))
        for bad, reason in ((train[1:], "missing"), (train + train[:1], "duplicate")):
            with self.assertRaisesRegex(ValueError, reason):
                p.times(bad, self.inputs, True)
        # D can log zero or the reference proposal length.
        train[0]["prefix_len"] = train[1]["prefix_len"]
        self.assertEqual(self.train, p.times(train, self.inputs, True))

    def test_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fit"
            h = p.write_fit(folder, self.bundle)
            self.assertEqual(h, p.verify_fit(folder, self.bundle))
            with self.assertRaises(FileExistsError):
                p.write_fit(folder, self.bundle)
            for name in (*self.bundle, "SHA256SUMS"):
                f = folder / name
                original = f.read_bytes()
                f.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    p.verify_fit(folder, self.bundle)
                f.write_bytes(original)
            for wrong in (
                p.manifest(self.inputs, self.train, "wrong"),
                p.manifest(
                    self.inputs,
                    self.train | {next(iter(self.train)): [1, 2, 3, 4]},
                    "synthetic",
                ),
            ):
                with self.assertRaises(ValueError):
                    p.verify_fit(folder, wrong)

    def test_numeric(self):
        self.assertAlmostEqual(p.target([2, 8, 3, 2]), math.log(2))
        self.assertEqual(p.median([(0, 2), (5, 1), (-1, 1), (8, 2)]), 0)
        self.assertEqual(p.median([(8, 1), (3, 4), (1, 1)]), 3)
        xs = [(1, 1), (2, 1), (5, 1)]
        ys = [-4, 5, 10]
        weights = [2, 2, 1]
        fit = p.ridge(xs, ys, weights)
        self.assertEqual(fit["scales"][1], 0)
        self.assertEqual(p.apply_ridge(fit, (1, 5)), p.apply_ridge(fit, (1, 1)))
        self.assertAlmostEqual(fit["beta"][0], np.average(ys, weights=weights))
        self.assertEqual(
            p.observation(dict.fromkeys(p.NAMES, 0), [1, 1, 2, 2])[1], (2, 4, 2)
        )
        self.assertEqual(
            p.observation(dict.fromkeys(p.NAMES, 1), [1, 1, 2, 2])[1], (2, 4, 4)
        )

    def test_other_linear_solver(self):
        # Independent least squares formulation augmented by identity rows.
        keys = [k for k in self.train if self.inputs[k].case.fold != 0]
        z = np.asarray([self.inputs[k].vector() for k in keys])
        counts = Counter((k[0], self.inputs[k].case.suite) for k in keys)
        w = np.array([1 / counts[(k[0], self.inputs[k].case.suite)] for k in keys])
        w *= len(w) / w.sum()
        y = np.array([p.target(self.train[k]) for k in keys])
        m = np.average(z, axis=0, weights=w)
        s = np.sqrt(np.average((z - m) ** 2, axis=0, weights=w))
        design = np.column_stack((np.ones(len(w)), (z - m) / s))
        augmented = np.vstack((design * np.sqrt(w[:, None]), np.eye(5)[1:]))
        beta = np.linalg.lstsq(
            augmented, np.r_[y * np.sqrt(w), np.zeros(4)], rcond=None
        )[0]
        np.testing.assert_allclose(
            beta, self.meta["folds"][0]["ridge"]["beta"], atol=1e-11
        )

    def test_bootstrap_same_draws(self):
        layouts = {d: {"a": 1, "b": 3} for d in p.DOMAINS}
        shape = (2, len(p.INTERVALS), len(p.NAMES) - 1)
        values = {
            d: np.arange(np.prod(shape)).reshape(shape) * (k + 1)
            for k, d in enumerate(p.DOMAINS)
        }
        draws = 533
        sample = p.bootstrap(layouts, values, draws, 17)
        g = np.random.default_rng(17)
        compare = np.zeros_like(sample)
        for d in p.DOMAINS:
            for j, idx in enumerate(g.integers(0, 2, size=(draws, 2))):
                compare[j] += values[d][idx].sum(axis=0) / (2 + 2 * idx.sum())
        np.testing.assert_allclose(sample, compare)

    def test_weights_and_implications(self):
        result = p.assess(self.cases, self.pred, self.full, draws=113)
        groups = result["checks"]
        self.assertEqual(
            [groups[s]["pairs"] for s in p.CHECKS],
            [2406, 576, 576, 2406, 1988, 288, 288],
        )
        for key in p.NAMES:

            def m(model, suite):
                return result["by_model"][model][suite]["mae_log100"][key]

            expected = sum(
                (m("g4_12", s) + m("g4_31", s) + 2 * m("llama_8", s)) / 16
                for s in p.KNOWN
            )
            self.assertAlmostEqual(groups["A"]["mae_log100"][key], expected)
            self.assertAlmostEqual(
                groups["C"]["mae_log100"][key],
                0.5
                * (
                    groups["C_graph"]["mae_log100"][key]
                    + groups["C_SQL"]["mae_log100"][key]
                ),
            )
        for name in ("B", "C"):
            self.assertEqual(
                groups[name]["improvement"]["constant"],
                groups[name]["improvement"]["format"],
            )
        self.assertNotIn("passed", groups["C_graph"])
        self.assertNotIn("passed", groups["C_SQL"])
        self.assertEqual(
            result["transfer_supported"],
            all(
                groups[name]["improvement"][b]["lower95"] > 0
                for name in p.PRIMARY
                for b in p.NAMES[1:]
            ),
        )
        # Predictions matching all baselines do not count as a strict win.
        ties = {k: dict.fromkeys(p.NAMES, 0.0) for k in self.pred}
        effect = p.assess(self.cases, ties, self.full, draws=5)
        self.assertFalse(effect["transfer_supported"])
        for name in p.PRIMARY:
            self.assertEqual(effect["checks"][name]["improvement"]["k"]["lower95"], 0)
            self.assertEqual(effect["checks"][name]["routing_vs_dflash_pct"], 0)

    def test_intersection(self):
        # A tie with just one required baseline in C defeats the joint claim.
        pred = {
            k: dict.fromkeys(p.NAMES, 1.0) | {"ridge": p.target(v)}
            for k, v in self.full.items()
        }
        self.assertTrue(
            p.assess(self.cases, pred, self.full, draws=31)["transfer_supported"]
        )
        for (m, uid), r in pred.items():
            if m in (*p.FAMILIES["g4"], "llama_8") and self.cases[uid].suite in p.NEW:
                r["k"] = r["ridge"]
        report = p.assess(self.cases, pred, self.full, draws=31)
        self.assertFalse(report["transfer_supported"])
        self.assertEqual(
            [
                (s, b)
                for s in p.PRIMARY
                for b, x in report["checks"][s]["improvement"].items()
                if not x["passed"]
            ],
            [("C", "k")],
        )

    def test_permutation_and_extrapolation(self):
        fit = self.meta["folds"]
        diag = p.diagnostics(self.inputs, self.full, fit, self.pred, repeats=17)
        for m in p.MODELS:
            for s in p.NEW:
                stats = diag["permutation"]["by_model"][m][s]
                self.assertTrue(stats["constant_k"])
                self.assertEqual(stats["permutation_percentiles"], [0.0, 0.0])
        self.assertFalse(
            diag["permutation"]["by_model"]["llama_8"]["bfcl"]["constant_k"]
        )
        # Check new inputs directly without the cache indexed by K.
        keys = [
            ("q35_4", i) for i in sorted(self.cases) if self.cases[i].suite == "bfcl"
        ][:19]
        _, samples = p.permute_cell(
            keys, self.inputs, self.full, fit, np.random.default_rng(123), 19
        )
        rng = np.random.default_rng(123)
        oracle = []
        for _ in range(19):
            shuffled = rng.permutation([self.inputs[key].prefix for key in keys])
            errors = []
            for key, L in zip(keys, shuffled, strict=True):
                t = replace(self.inputs[key], prefix=int(L))
                new = p.predict(fit[t.case.fold], t)["ridge"]
                y = p.target(self.full[key])
                errors.append(abs(new - y) - abs(self.pred[key]["ridge"] - y))
            oracle.append(100 * sum(errors) / len(errors))
        np.testing.assert_allclose(samples, oracle, atol=1e-13)
        for v in ("ridge", "no_fraction"):
            llama = diag["llama_mae_log100"]
            self.assertAlmostEqual(
                llama["all"][v], (llama["known"][v] + llama["new"][v]) / 2
            )
            self.assertEqual(len(fit[0][v]["beta"]), 5 if v == "ridge" else 4)

    def test_command(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            f, t, a = base / "features", base / "train", base / "all"
            save(f, self.rows)
            save(t, assignments(self.rows, training=True))
            save(a, assignments(self.rows, controls=True))

            def cli(*args):
                with patch.object(sys, "argv", ["predict.py", *map(str, args)]):
                    p.main()

            cli("fit", "--features", f, "--rows", t, "--out", base / "pred")
            h = p.file_sha(base / "pred/SHA256SUMS")
            command = (
                "score",
                "--features",
                f,
                "--rows",
                a,
                "--fit",
                base / "pred",
                "--out",
                base / "scored",
                "--seal",
            )
            with self.assertRaisesRegex(ValueError, "external seal"):
                cli(*command, "0" * 64)
            self.assertFalse((base / "scored").exists())
            cli(*command, h)
            res = json.loads((base / "scored").read_text())
            self.assertEqual(res["fit_sha256"], h)
            self.assertEqual(res["rows_sha256"], p.file_sha(a))
            self.assertEqual(res["bootstrap"]["draws"], 20000)
            self.assertEqual(res["permutation"]["draws"], 2000)
