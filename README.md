# coverage-audit

[![PyPI](https://img.shields.io/pypi/v/coverage-audit)](https://pypi.org/project/coverage-audit/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25341986.svg)](https://doi.org/10.5281/zenodo.25341986)

In hybrid scoring, an automated engine scores the responses it is sure about and
sends the rest to human raters. If the routing rule is built with split conformal
prediction, it promises a coverage level: for example, the true score is in the
engine's prediction set for 80% of responses. The promise holds for all responses
together. It can fail for a student group, such as English learners or one grade.

This package measures coverage in each group. It compares pooled calibration (one
threshold for everyone) with group-conditional, or Mondrian, calibration (one
threshold per group). Group-conditional calibration restores the promised level in
every group, and the package reports what that costs in automation.

The input is the engine's probability for each score point. Any engine that gives
these probabilities will do: a fine-tuned classifier, the score-token probabilities
of a local language model, or log-probabilities from an API. The package does not
score responses itself.

![Coverage by grade under pooled and group-conditional calibration](https://raw.githubusercontent.com/DoriaXiao/coverage-audit/main/docs/coverage_by_group.png)

The figure comes from simulated data (`examples/make_readme_figure.py`). The
simulated engine is equally accurate in every grade but more confident in some.
With one threshold, Grade 6 gets 71% coverage and Grade 11 gets 86%. With one
threshold per grade, every grade is close to 80%.

## Install

```bash
pip install coverage-audit            # core
pip install "coverage-audit[plot]"    # with the figure (matplotlib)
```

It needs Python 3.10 or later, NumPy and pandas.

## Use

The data have one row per response. Each row holds the engine's probability for
each score point, the human score, and the group columns.

```python
from coverage_audit import audit

report = audit(
    probs=df[["p1", "p2", "p3", "p4", "p5", "p6"]],   # lowest score first
    y=df["human_score"], y_offset=1,                   # scores run from 1 to 6
    groups=df[["ell_status", "grade_level"]],
    alpha=0.2,                                         # promised coverage 80%
)
print(report.to_markdown())
report.table()          # pooled and group-conditional results for each group
report.worst_gaps()     # range of pooled coverage across groups
report.save("audit.md")
report.plot("ell_status").figure.savefig("ell.png")   # needs matplotlib
```

From the command line:

```bash
coverage-audit scores.csv --prob-prefix p --y human_score --y-offset 1 \
    --groups ell_status grade_level --alpha 0.2 --out audit.md
```

`examples/quickstart.py` runs an audit on simulated data.

## Output

Each grouping is audited on its own. The data are split 20 times; each split puts
half of every group into calibration and half into test. The report gives the mean
over the 20 splits, for each group:

- coverage under pooled and under group-conditional calibration, and the
  difference from the promised level;
- automation, the share of responses whose prediction set holds one score, so that
  no human sees them;
- set size, the mean number of score points in the prediction set.

The report warns about two things. A group may have too few calibration responses
for its group-conditional threshold to be exact; `min_calibration_n(alpha)` gives
the limit. Rows with no value in a group column are left out of that grouping.

The nonconformity score is `lac` by default: one minus the probability of the true
score. `aps` uses the cumulative probability instead, without randomisation.

## Reproducibility

The package gives the same coverage, automation and set-size values as the paper
cited below, to four decimals, for five engines and six groupings.
`tests/test_reproduce_paper.py` checks this when the paper's data are available;
set `COVERAGE_PAPER_ROOT` to their folder. Run all tests with
`python -m unittest discover -s tests`.

## Citation

To cite the software:

Xiao, X. (2026). *coverage-audit: Group coverage of conformal routing in automated
scoring* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25341986

The DOI above always resolves to the latest version. Each release also has its own
DOI, listed on the Zenodo page.

To cite the method:

Xiao, X., Xue, M., & Cheng, Y. (2026). *Enhancing routing fairness in hybrid
scoring with group-conditional coverage.* EdArXiv.
https://doi.org/10.35542/osf.io/25nwj_v1

## License

MIT. See `LICENSE`.
