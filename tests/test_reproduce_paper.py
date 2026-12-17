"""Reproduces the paper's coverage tables from the frozen engine probabilities.

Needs the PERSUADE 2.0 training file and the paper's archive (Zenodo
10.5281/zenodo.22087780). Skipped when they are not found. Point to them with
  COVERAGE_PAPER_ROOT   folder holding conformal_hybrid_scoring.py,
                        persuade_data/ and conformal-fairness-paper/
"""
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

from coverage_audit import audit

ROOT = os.environ.get("COVERAGE_PAPER_ROOT",
                      os.path.expanduser("~/Desktop/research-ideas"))
CSV = os.path.join(ROOT, "persuade_data/persuade_corpus_2.0_train.csv")
PAPER = os.path.join(ROOT, "conformal-fairness-paper")
ENGINES = ["ft", "14b", "deepseek-v4-flash", "qwen3-14b", "llama3.1-8b"]
GROUPINGS = ["ell_status", "race_ethnicity", "economically_disadvantaged",
             "student_disability_status", "gender", "grade_level"]


@unittest.skipUnless(os.path.exists(CSV) and os.path.isdir(PAPER), "paper data not available")
class TestReproducePaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ROOT)
        import json
        import conformal_hybrid_scoring as chs
        cls.chs = chs
        with open(os.path.join(ROOT, "persuade_data/splits_v1.json")) as f:
            cls.held = set(json.load(f)["heldout_ids"])

    def check_engine(self, tag):
        ref_path = os.path.join(PAPER, f"multisplit_heldout_probs_{tag}_a0.2.csv")
        if not os.path.exists(ref_path):
            self.skipTest(f"no reference table for {tag}")
        ref = pd.read_csv(ref_path)
        for gcol in GROUPINGS:
            # the paper's own loader fixes row order and group codes
            df, K = self.chs.load_persuade(CSV, group_col=gcol)
            df = df[df.essay_id.isin(self.held)].reset_index(drop=True)
            probs = self.chs.rate_file(df, K, os.path.join(ROOT, f"persuade_data/heldout_probs_{tag}.csv"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rep = audit(probs, df.y_true.to_numpy(), pd.DataFrame({gcol: df.group.to_numpy()}),
                            alpha=0.2, n_splits=20)
            got = rep.results.copy()
            got["method"] = got["method"].map({"pooled": "marginal", "group_conditional": "mondrian"})
            got["group"] = got["group"].astype(int)
            exp = ref[ref.grouping == gcol]
            m = exp.merge(got, on=["method", "group"], suffixes=("_paper", "_pkg"))
            self.assertEqual(len(m), len(exp), f"{tag}/{gcol}: groups do not match")
            for a, b in [("cov", "coverage"), ("auto", "automation"), ("setsize", "set_size")]:
                np.testing.assert_allclose(m[a], m[b], atol=6e-5,
                                           err_msg=f"{tag}/{gcol}/{a}")

    def test_engines(self):
        for tag in ENGINES:
            with self.subTest(engine=tag):
                self.check_engine(tag)


if __name__ == "__main__":
    unittest.main()
