"""Group coverage audit: pooled versus group-conditional calibration."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .core import conformal_sets, min_calibration_n, stratified_half_split


@dataclass
class AuditReport:
    """Result of `audit`. `results` has one row per grouping x method x group."""
    results: pd.DataFrame
    alpha: float
    n_splits: int
    score: str
    notes: list = field(default_factory=list)
    min_group_n: int = 100

    @property
    def nominal(self) -> float:
        return 1 - self.alpha

    def table(self, grouping: str | None = None) -> pd.DataFrame:
        """Wide view: pooled and group-conditional coverage side by side."""
        r = self.results if grouping is None else self.results[self.results.grouping == grouping]
        w = r.pivot_table(index=["grouping", "group"], columns="method",
                          values=["coverage", "automation", "set_size"])
        w.columns = [f"{v}_{m}" for v, m in w.columns]
        n = r.groupby(["grouping", "group"]).agg(n=("n", "first"), small=("small", "first"))
        w = n.join(w).reset_index()
        w["gap_pooled"] = w["coverage_pooled"] - self.nominal
        return w

    def worst_gaps(self) -> pd.DataFrame:
        """For each grouping, the spread of pooled coverage across adequate groups."""
        r = self.results[(self.results.method == "pooled") & (~self.results.small)]
        g = r.groupby("grouping")["coverage"]
        return pd.DataFrame({"min": g.min(), "max": g.max(), "spread": g.max() - g.min()}).reset_index()

    def to_markdown(self) -> str:
        lines = [f"# Group coverage audit",
                 "",
                 f"Promised coverage {self.nominal:.0%} (alpha = {self.alpha}), score = {self.score.upper()}, "
                 f"{self.n_splits} stratified calibration/test splits; values are means over splits.",
                 "Pooled = one threshold for everyone. Group-conditional = one threshold per group.",
                 ""]
        for gname, t in self.table().groupby("grouping", sort=False):
            lines += [f"## {gname}", "",
                      "| group | n | pooled coverage | gap | group-conditional coverage | "
                      "automation pooled | automation group-cond. | set size pooled | set size group-cond. |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for _, row in t.iterrows():
                flag = " (small)" if row["small"] else ""
                lines.append(
                    f"| {row['group']}{flag} | {int(row['n'])} | {row['coverage_pooled']:.3f} | "
                    f"{row['gap_pooled']:+.3f} | {row['coverage_group_conditional']:.3f} | "
                    f"{row['automation_pooled']:.3f} | {row['automation_group_conditional']:.3f} | "
                    f"{row['set_size_pooled']:.2f} | {row['set_size_group_conditional']:.2f} |")
            lines.append("")
        if self.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        lines += ["Automation = share of test responses whose prediction set holds one score "
                  "(scored automatically); the rest are routed to a human rater.", ""]
        return "\n".join(lines)

    def plot(self, grouping=None, **kw):
        """Coverage per group, pooled versus group-conditional (needs matplotlib)."""
        from .plot import plot_coverage
        return plot_coverage(self, grouping=grouping, **kw)

    def save(self, path: str) -> None:
        """Write the report as Markdown (.md) or the long results as CSV (.csv)."""
        if path.endswith(".csv"):
            self.results.to_csv(path, index=False)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.to_markdown())


def audit(probs, y, groups, alpha: float = 0.2, n_splits: int = 20, score: str = "lac",
          y_offset: int = 0, min_group_n: int = 100) -> AuditReport:
    """Audit how a conformal routing rule distributes coverage across groups.

    probs : (N, K) array or DataFrame of class probabilities from a scoring engine,
        columns in score order (lowest score first). Rows are renormalised.
    y : length-N human (gold) scores. Class index = y - y_offset, in 0..K-1.
    groups : a Series / 1-D array (one grouping) or a DataFrame (one column per
        grouping). Each grouping is audited separately, with its own stratified
        splits; rows with a missing value in that grouping are dropped for it.
    min_group_n : groups with fewer responses than this are flagged small=True.

    Splits use seeds 0..n_splits-1, so results are deterministic. Text group
    labels are ordered by first appearance; numeric group codes keep their
    numeric order. The order matters only for which random split each seed
    draws, never for the guarantee.
    """
    P = np.asarray(probs, dtype=float)
    if P.ndim != 2:
        raise ValueError("probs must be 2-D (responses x score classes)")
    if np.any(P < 0) or not np.all(np.isfinite(P)):
        raise ValueError("probs must be finite and non-negative")
    P = P / P.sum(1, keepdims=True)
    K = P.shape[1]
    Y = np.asarray(y) - y_offset
    if len(Y) != len(P):
        raise ValueError("y and probs differ in length")
    if np.any(pd.isna(Y)):
        raise ValueError("y has missing values")
    Y = Y.astype(int)
    if Y.min() < 0 or Y.max() >= K:
        raise ValueError(f"y - y_offset must lie in 0..{K-1}; got {Y.min()}..{Y.max()}")

    G = groups if isinstance(groups, pd.DataFrame) else pd.DataFrame({getattr(groups, "name", None) or "group": np.asarray(groups)})
    if len(G) != len(P):
        raise ValueError("groups and probs differ in length")

    need = min_calibration_n(alpha)
    rows, notes = [], []
    for gcol in G.columns:
        raw = G[gcol].reset_index(drop=True)
        raw = raw.where(~raw.astype(str).str.strip().isin(["", "nan", "None"]), np.nan)
        keep = raw.notna().to_numpy()
        vals = raw[keep]
        if pd.api.types.is_numeric_dtype(vals):
            # numeric codes keep their numeric order (lets a caller fix the order)
            labels, codes = np.unique(vals.to_numpy(), return_inverse=True)
        else:
            codes, labels = pd.factorize(vals.astype(str).str.strip())
        p, yy = P[keep], Y[keep]
        if (~keep).sum():
            notes.append(f"{gcol}: {(~keep).sum()} responses with no group value were left out.")
        for code, label in enumerate(labels):
            n_cal = int(0.5 * (codes == code).sum())
            if n_cal < need:
                notes.append(f"{gcol} = {label}: about {n_cal} calibration responses per split, fewer than "
                             f"the {need} needed for an exact {1-alpha:.0%} guarantee; its group-conditional "
                             f"threshold is the largest calibration score, and coverage can fall below "
                             f"the promised level.")
        for seed in range(n_splits):
            cal, test = stratified_half_split(codes, seed)
            for mond in (False, True):
                sets = conformal_sets(p, yy, codes, cal, test, alpha, mondrian=mond, score=score)
                single = sets.sum(1) == 1
                covered = sets[np.arange(len(test)), yy[test]]
                for code, label in enumerate(labels):
                    m = codes[test] == code
                    rows.append(dict(grouping=gcol, group=label, code=code, seed=seed,
                                     method="group_conditional" if mond else "pooled",
                                     n=int((codes == code).sum()), n_test=int(m.sum()),
                                     coverage=covered[m].mean(), automation=single[m].mean(),
                                     set_size=sets[m].sum(1).mean()))
    d = pd.DataFrame(rows)
    res = (d.groupby(["grouping", "method", "code", "group"], sort=False)
             .agg(n=("n", "first"), n_test=("n_test", "first"),
                  coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
                  automation=("automation", "mean"), automation_sd=("automation", "std"),
                  set_size=("set_size", "mean"))
             .reset_index())
    res["small"] = res["n"] < min_group_n
    if (res["automation"] == 0).all():
        notes.append("No prediction set held a single score, so nothing was scored automatically. "
                     "The cost of group-conditional calibration shows in set size, not automation.")
    for n in notes:
        warnings.warn(n, stacklevel=2)
    return AuditReport(results=res, alpha=alpha, n_splits=n_splits, score=score, notes=notes,
                       min_group_n=min_group_n)
