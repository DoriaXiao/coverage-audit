"""Coverage-by-group figure (needs matplotlib: pip install coverage-audit[plot])."""
from __future__ import annotations

import numpy as np

POOLED = "#257de0"        # categorical slot 1
GROUP_COND = "#f47230"    # categorical slot 2
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def plot_coverage(report, grouping=None, ax=None, title=None, note=None):
    """Dot plot of coverage per group: pooled versus group-conditional.

    One row per group. A thin line joins the two estimates; whiskers are one
    standard deviation across splits; the dashed line is the promised level.
    Returns the matplotlib Axes.
    """
    import matplotlib.pyplot as plt

    groupings = list(dict.fromkeys(report.results.grouping))
    grouping = grouping or groupings[0]
    r = report.results[report.results.grouping == grouping]
    pooled = r[r.method == "pooled"].set_index("group")
    cond = r[r.method == "group_conditional"].set_index("group")
    groups = list(pooled.sort_values("coverage").index)
    y = np.arange(len(groups))

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 1.1 + 0.55 * len(groups)), dpi=150)
    fig = ax.figure
    fig.patch.set_facecolor("white")

    for d, col, lab, off in [(pooled, POOLED, "Pooled (one threshold)", 0.14),
                             (cond, GROUP_COND, "Group-conditional (one per group)", -0.14)]:
        cov = d.loc[groups, "coverage"].to_numpy()
        sd = d.loc[groups, "coverage_sd"].fillna(0).to_numpy()
        ax.errorbar(cov, y + off, xerr=sd, fmt="none", ecolor=col, elinewidth=2, capsize=0,
                    alpha=0.45, zorder=2)
        ax.scatter(cov, y + off, s=70, color=col, edgecolor="white", linewidth=2, zorder=3, label=lab)

    ax.axvline(report.nominal, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=0)
    ax.text(report.nominal, len(groups) - 0.35, f" promised {report.nominal:.0%}",
            color=INK_2, fontsize=9, va="bottom", ha="left")

    labels = [f"{g}  (n={int(pooled.loc[g, 'n'])})" + ("*" if pooled.loc[g, "small"] else "")
              for g in groups]
    ax.set_yticks(y, labels, color=INK, fontsize=10)
    ax.set_ylim(-0.6, len(groups) - 0.1)
    ax.set_xlabel("Coverage of the true score (mean over splits, whiskers = 1 SD)",
                  color=INK_2, fontsize=9)
    ax.tick_params(axis="x", colors=INK_2, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.canvas.draw()
    for t in ax.get_xticks():                 # gridlines, except where the promised line sits
        if abs(t - report.nominal) > 1e-9:
            ax.axvline(t, color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=9, labelcolor=INK, handletextpad=0.3, columnspacing=1.5)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=11.5, pad=30, fontweight="bold")
    if note or pooled["small"].any():
        bits = [note] if note else []
        if pooled["small"].any():
            bits.append(f"* fewer than {report.min_group_n} responses")
        fig.text(0.01, 0.005, "   ".join(bits), color=INK_2, fontsize=8, ha="left", va="bottom")
    fig.tight_layout()
    return ax
