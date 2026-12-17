"""Builds docs/coverage_by_group.png, the figure in the README, from simulated data.

Run from the repository root:  python examples/make_readme_figure.py
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from coverage_audit import audit

rng = np.random.default_rng(7)
K = 6
# simulated engine: equally accurate everywhere, but more or less confident by grade
sharpness = {"Grade 6": 0.45, "Grade 8": 0.75, "Grade 9": 1.0, "Grade 10": 1.15, "Grade 11": 1.6}
sizes = {"Grade 6": 300, "Grade 8": 1400, "Grade 9": 900, "Grade 10": 1200, "Grade 11": 700}
rows = []
for grade, n in sizes.items():
    y = rng.integers(0, K, n)
    logits = rng.normal(0, 1, (n, K))
    logits[np.arange(n), y] += 1.4
    z = logits / sharpness[grade]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    rows.append(pd.DataFrame(p, columns=[f"p{k}" for k in range(K)]).assign(y=y, grade=grade))
df = pd.concat(rows, ignore_index=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rep = audit(df[[f"p{k}" for k in range(K)]], df["y"], df[["grade"]], alpha=0.2)
ax = rep.plot("grade",
              title="One threshold misses the promise for some groups; one per group keeps it",
              note="Simulated data: the engine is equally accurate in every grade but more confident in some.")
ax.figure.savefig("docs/coverage_by_group.png", dpi=200, bbox_inches="tight")
print(rep.table()[["group", "coverage_pooled", "coverage_group_conditional"]].round(3).to_string(index=False))
