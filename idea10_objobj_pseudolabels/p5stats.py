"""Wilson intervals, exact two-sided McNemar, scene-cluster bootstrap of paired differences."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def mcnemar_exact(a: list[bool], b: list[bool]):
    """Two-sided exact McNemar on paired booleans. Returns (b_only, a_only... ) as (n10, n01, p): n10 = a right & b wrong."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return n10, n01, min(1.0, 2 * p)


def cluster_boot_diff(a: list[bool], b: list[bool], clusters: list[str], B: int = 10000, seed: int = 0):
    """Mean(a) - mean(b), 95% percentile CI resampling clusters with replacement."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    idx = {u: np.nonzero(cl == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[u] for u in pick])
        diffs.append(a[ii].mean() - b[ii].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(a.mean() - b.mean()), 4), (round(float(lo), 4), round(float(hi), 4))


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
