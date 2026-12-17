"""Quickstart on simulated data: an engine that is overconfident for one group.

Run:  python examples/quickstart.py
"""
import numpy as np
import pandas as pd

from coverage_audit import audit

rng = np.random.default_rng(1)
n, K = 4000, 6
group = np.where(rng.random(n) < 0.15, "English learner", "Not English learner")
score = rng.integers(1, K + 1, n)                       # human scores on a 1-6 scale
logits = rng.normal(0, 1, (n, K))
logits[np.arange(n), score - 1] += 1.5
sharp = np.where(group == "English learner", 0.4, 1.0)  # overconfident for one group
z = logits / sharp[:, None]
probs = np.exp(z - z.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)

data = pd.DataFrame(probs, columns=[f"p{k}" for k in range(1, K + 1)])
data["human_score"] = score
data["ell"] = group
data.to_csv("quickstart_data.csv", index=False)          # for the command-line demo

report = audit(data[[f"p{k}" for k in range(1, K + 1)]], data["human_score"], data[["ell"]],
               alpha=0.2, y_offset=1)
print(report.to_markdown())
