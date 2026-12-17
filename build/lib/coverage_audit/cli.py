"""Command line: coverage-audit data.csv --prob-cols p0 p1 ... --y score --groups ell grade"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .audit import audit


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="coverage-audit",
        description="Audit group coverage of conformal routing for an automated scoring engine.")
    ap.add_argument("csv", help="one row per response")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prob-cols", nargs="+", help="probability columns, lowest score first")
    src.add_argument("--prob-prefix", help="use every column starting with this prefix, in file order")
    ap.add_argument("--y", required=True, help="column with the human (gold) score")
    ap.add_argument("--y-offset", type=int, default=0,
                    help="lowest possible score, if scores do not start at 0 (e.g. 1 for a 1-6 scale)")
    ap.add_argument("--groups", nargs="+", required=True, help="grouping columns to audit")
    ap.add_argument("--alpha", type=float, default=0.2, help="risk level; promised coverage is 1 - alpha")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--score", choices=["lac", "aps"], default="lac")
    ap.add_argument("--min-group-n", type=int, default=100)
    ap.add_argument("--out", help="write report (.md) or long results (.csv)")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.csv, low_memory=False)
    cols = a.prob_cols or [c for c in df.columns if c.startswith(a.prob_prefix)]
    missing = [c for c in cols + [a.y] + a.groups if c not in df.columns]
    if missing:
        sys.exit(f"columns not found: {missing}")
    if df[cols].isna().any().any() or df[a.y].isna().any():
        sys.exit("probabilities and the human score must have no missing values")
    rep = audit(df[cols].to_numpy(float), df[a.y].to_numpy(), df[a.groups], alpha=a.alpha,
                n_splits=a.splits, score=a.score, y_offset=a.y_offset, min_group_n=a.min_group_n)
    if a.out:
        rep.save(a.out)
        print(f"saved {a.out}")
    else:
        print(rep.to_markdown())


if __name__ == "__main__":
    main()
