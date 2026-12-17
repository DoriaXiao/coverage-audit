# coverage-audit

**Who gets the guarantee?** Hybrid scoring systems let an automated engine score
the responses it is confident about and route the rest to human raters. Stated as
split conformal prediction, the routing rule promises that the true score lies in
the engine's prediction set for, say, 80% of responses. That promise holds *on
average*. `coverage-audit` checks whether it also holds for each student group
(English learners, grade levels, disability status, ...) and shows what
group-conditional (Mondrian) calibration, which restores it for every group,
costs in automation.

It works with any engine that gives a probability for each score point: a
fine-tuned classifier, a local language model's score-token probabilities, or an
API's log-probabilities. It does not score essays itself.

## Install

Not yet on PyPI. From a clone:

```bash
pip install -e .
```

Needs Python 3.9+, NumPy and pandas.

## Use

One row per response: the engine's probability for each score point, the human
score, and the grouping columns.

```python
from coverage_audit import audit

report = audit(
    probs=df[["p1", "p2", "p3", "p4", "p5", "p6"]],   # lowest score first
    y=df["human_score"], y_offset=1,                   # 1-6 scale
    groups=df[["ell_status", "grade_level"]],
    alpha=0.2,                                         # promised coverage 80%
)
print(report.to_markdown())
report.table()          # pooled vs group-conditional, per group
report.worst_gaps()     # spread of pooled coverage across groups
report.save("audit.md")
```

Command line:

```bash
coverage-audit scores.csv --prob-prefix p --y human_score --y-offset 1 \
    --groups ell_status grade_level --alpha 0.2 --out audit.md
```

`examples/quickstart.py` runs the whole thing on simulated data.

## What it reports

For each grouping and group, averaged over 20 stratified calibration/test splits
(half of each group to calibration):

- **coverage** under pooled calibration (one threshold) and group-conditional
  calibration (one threshold per group), and the gap from the promised level;
- **automation**: the share of responses whose set holds a single score, i.e.
  scored without a human;
- **set size**: how many score points a human is shown on average;
- warnings for groups too small for the group-conditional guarantee to be exact
  (fewer calibration responses than `min_calibration_n(alpha)`), and for rows
  with no group value.

Nonconformity scores: `lac` (1 minus the probability of the true score, default)
or `aps` (cumulative probability, without randomisation).

## Reproducibility

The functions reproduce the coverage tables of the paper below to the fourth
decimal, for all five engines and six groupings;
`tests/test_reproduce_paper.py` checks this when the paper's data are present
(set `COVERAGE_PAPER_ROOT`). Unit tests: `python -m unittest discover -s tests`.

## Citation

Xiao, X., Xue, M., & Cheng, Y. (2026). *Enhancing routing fairness in hybrid
scoring with group-conditional coverage.* EdArXiv.
https://doi.org/10.35542/osf.io/25nwj_v1

## License

MIT. See `LICENSE`.
