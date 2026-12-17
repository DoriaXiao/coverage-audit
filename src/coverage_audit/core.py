"""Split conformal prediction sets, pooled or group-conditional (Mondrian).

These functions reproduce, line for line, the computations behind
Xiao, Xue and Cheng, "Enhancing Routing Fairness in Hybrid Scoring With
Group-Conditional Coverage" (EdArXiv doi:10.35542/osf.io/25nwj_v1). The
reproduction test in tests/ checks that they give the paper's numbers.
"""
from __future__ import annotations

import numpy as np

SCORES = ("lac", "aps")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration score.

    When that rank exceeds n (too few calibration points for the requested
    alpha) the largest score is returned, so the guarantee is no longer exact;
    `min_calibration_n` gives the size at which this stops happening.
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(max(k, 1), n) - 1])


def min_calibration_n(alpha: float) -> int:
    """Smallest calibration size for which the conformal rank stays <= n."""
    n = 1
    while int(np.ceil((n + 1) * (1 - alpha))) > n:
        n += 1
    return n


def _aps_parts(probs):
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    return order, sorted_p, cum


def nonconformity(probs: np.ndarray, y: np.ndarray, score: str = "lac") -> np.ndarray:
    """Nonconformity of the true class: LAC = 1 - p(true); APS = cumulative
    probability down to and including the true class (no randomisation)."""
    if score == "lac":
        return 1 - probs[np.arange(len(y)), y]
    if score == "aps":
        order, _, cum = _aps_parts(probs)
        rank = np.argmax(order == y[:, None], axis=1)
        return cum[np.arange(len(y)), rank]
    raise ValueError(f"score must be one of {SCORES}")


def prediction_sets(probs: np.ndarray, threshold: float, score: str = "lac") -> np.ndarray:
    """Boolean N x K matrix of the classes kept at a calibrated threshold."""
    if score == "lac":
        return probs >= (1 - threshold)
    if score == "aps":
        order, sorted_p, cum = _aps_parts(probs)
        keep_sorted = (cum - sorted_p) < threshold
        out = np.zeros_like(probs, dtype=bool)
        np.put_along_axis(out, order, keep_sorted, axis=1)
        return out
    raise ValueError(f"score must be one of {SCORES}")


def conformal_sets(probs, y, groups, cal_idx, test_idx, alpha, mondrian=False, score="lac"):
    """Prediction sets for test_idx, calibrated on cal_idx.

    mondrian=False: one threshold from all calibration points (pooled).
    mondrian=True: one threshold per group, from that group's calibration points.
    """
    s_cal = nonconformity(probs[cal_idx], y[cal_idx], score)
    if not mondrian:
        return prediction_sets(probs[test_idx], conformal_quantile(s_cal, alpha), score)
    K = probs.shape[1]
    sets = np.zeros((len(test_idx), K), dtype=bool)
    g_cal, g_test = groups[cal_idx], groups[test_idx]
    for g in np.unique(groups):
        q = conformal_quantile(s_cal[g_cal == g], alpha)
        m = g_test == g
        sets[m] = prediction_sets(probs[test_idx][m], q, score)
    return sets


def stratified_half_split(groups: np.ndarray, seed: int):
    """Half of each group to calibration, half to test (paper's scheme)."""
    rng = np.random.default_rng(seed)
    cal, test = [], []
    for g in np.unique(groups):
        idx = rng.permutation(np.where(groups == g)[0])
        cut = int(0.5 * len(idx))
        cal.append(idx[:cut])
        test.append(idx[cut:])
    return np.concatenate(cal), np.concatenate(test)
