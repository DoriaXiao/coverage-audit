import unittest
import warnings

import numpy as np
import pandas as pd

from coverage_audit import (audit, conformal_quantile, conformal_sets, min_calibration_n,
                            nonconformity, prediction_sets, stratified_half_split)


def synthetic(n=6000, K=6, seed=0, bias_group=True):
    """An engine that is sharper (overconfident) on group 'B' than on group 'A'."""
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.2, "B", "A")
    y = rng.integers(0, K, n)
    logits = rng.normal(0, 1, (n, K))
    logits[np.arange(n), y] += 1.5
    temp = np.where(g == "B", 0.4, 1.0) if bias_group else np.ones(n)
    z = logits / temp[:, None]
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True), y, g


class TestCore(unittest.TestCase):
    def test_quantile_rank(self):
        s = np.arange(1, 10) / 10          # n = 9
        self.assertAlmostEqual(conformal_quantile(s, 0.2), 0.8)   # ceil(10*.8)=8th
        self.assertAlmostEqual(conformal_quantile(s, 0.01), 0.9)  # rank clamps to n

    def test_min_calibration_n(self):
        self.assertEqual(min_calibration_n(0.2), 4)
        self.assertEqual(min_calibration_n(0.05), 19)

    def test_lac_sets_cover_true_at_threshold(self):
        p = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
        s = nonconformity(p, np.array([0, 1]), "lac")
        np.testing.assert_allclose(s, [0.3, 0.7])
        sets = prediction_sets(p, 0.75, "lac")   # keeps p >= .25
        self.assertTrue(sets[0, 0] and sets[1, 1] and sets[1, 2] and not sets[1, 0])

    def test_aps_includes_true_when_score_below_threshold(self):
        p, y, g = synthetic(500)
        s = nonconformity(p, y, "aps")
        sets = prediction_sets(p, s.max() + 1e-9, "aps")
        self.assertTrue(sets[np.arange(len(y)), y].all())

    def test_marginal_coverage_holds(self):
        p, y, g = synthetic()
        cov = []
        for seed in range(10):
            cal, test = stratified_half_split(pd.factorize(g)[0], seed)
            for score in ("lac", "aps"):
                sets = conformal_sets(p, y, g, cal, test, 0.2, mondrian=False, score=score)
                cov.append(sets[np.arange(len(test)), y[test]].mean())
        self.assertGreater(np.mean(cov), 0.79)

    def test_mondrian_repairs_group_gap(self):
        p, y, g = synthetic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = audit(p, y, pd.Series(g, name="grp"), alpha=0.2, n_splits=10)
        t = rep.table().set_index("group")
        # pooled: the overconfident group B is undercovered
        self.assertLess(t.loc["B", "coverage_pooled"], 0.77)
        # group-conditional: every group back near nominal
        for grp in ("A", "B"):
            self.assertAlmostEqual(t.loc[grp, "coverage_group_conditional"], 0.8, delta=0.02)

    def test_split_is_half_per_group(self):
        codes = np.array([0] * 10 + [1] * 7)
        cal, test = stratified_half_split(codes, 0)
        self.assertEqual(len(np.intersect1d(cal, test)), 0)
        self.assertEqual((codes[cal] == 0).sum(), 5)
        self.assertEqual((codes[cal] == 1).sum(), 3)


class TestAuditInputs(unittest.TestCase):
    def test_bad_inputs(self):
        p, y, g = synthetic(200)
        with self.assertRaises(ValueError):
            audit(p, y + 10, g)
        with self.assertRaises(ValueError):
            audit(p[:10], y, g)
        with self.assertRaises(ValueError):
            audit(-p, y, g)

    def test_missing_group_values_dropped_and_noted(self):
        p, y, g = synthetic(400)
        g = g.astype(object)
        g[:20] = None
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            rep = audit(p, y, pd.DataFrame({"grp": g}), n_splits=2)
        self.assertEqual(rep.results.n.sum() / 2, 380)
        self.assertTrue(any("left out" in n for n in rep.notes))

    def test_small_group_warning(self):
        p, y, g = synthetic(400)
        g = g.astype(object)
        g[:5] = "C"
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            rep = audit(p, y, pd.DataFrame({"grp": g}), n_splits=2)
        self.assertTrue(any("grp = C" in n for n in rep.notes))
        self.assertTrue(rep.results.set_index("group").loc["C", "small"].all())

    def test_report_renders(self):
        p, y, g = synthetic(600)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = audit(p, y + 1, pd.DataFrame({"grp": g}), n_splits=3, y_offset=1)
        md = rep.to_markdown()
        self.assertIn("| A |", md)
        self.assertIn("Promised coverage 80%", md)


class TestPlot(unittest.TestCase):
    def test_plot_runs(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            self.skipTest("matplotlib not installed")
        p, y, g = synthetic(600)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = audit(p, y, pd.DataFrame({"grp": g}), n_splits=3)
        ax = rep.plot(title="t")
        self.assertEqual(len(ax.get_yticklabels()), 2)


if __name__ == "__main__":
    unittest.main()
