"""Shared statistics (SHARED RULES 5): Wilson 95% intervals, exact two-sided McNemar, scene-cluster bootstrap."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def kn(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "acc": round(k / n, 4) if n else None, "wilson": wilson(k, n), "str": f"{k}/{n}"}


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two-sided exact McNemar on paired outcomes. Returns p, b (a right, b wrong), c (b right, a wrong)."""
    bb = sum(x and not y for x, y in zip(a, b))
    cc = sum(y and not x for x, y in zip(a, b))
    n = bb + cc
    if n == 0:
        return {"p": 1.0, "b": 0, "c": 0}
    k = min(bb, cc)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"p": p, "b": bb, "c": cc}


def cluster_boot_diff(scenes: list[str], a: list[bool], b: list[bool], B: int = 10000, seed: int = 0) -> list[float]:
    """95% CI of mean(a) - mean(b), resampling scenes with replacement."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for s, x, y in zip(scenes, a, b):
        by[s].append((x, y))
    keys = list(by)
    diffs = []
    for _ in range(B):
        samp = [p for s in rng.choice(len(keys), len(keys)) for p in by[keys[s]]]
        diffs.append(np.mean([x for x, _ in samp]) - np.mean([y for _, y in samp]))
    return [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]
