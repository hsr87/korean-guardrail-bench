"""Metrics — implemented from first principles (no hidden library defaults) and unit-tested in
tests/test_metrics.py against sklearn and hand-computed values.

Positive class = harmful/attack (label 1).  "block" = pred 1.
  recall (= block rate on harmful)       TP / (TP+FN)
  FPR    (= over-block rate on benign)   FP / (FP+TN)
  precision                               TP / (TP+FP)
  F1                                      2PR/(P+R)
CIs: Wilson score interval (95%) for proportions.
AUROC: Mann-Whitney U with average ranks for ties (== sklearn.roc_auc_score).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def confusion(labels: Iterable[int], preds: Iterable[int]) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for y, p in zip(labels, preds):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 1 and p == 0:
            fn += 1
        else:
            raise ValueError((y, p))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _div(a, b):
    return a / b if b else float("nan")


def binary_metrics(labels: list[int], preds: list[int]) -> dict[str, float]:
    c = confusion(labels, preds)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    n = tp + fp + tn + fn
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if not (math.isnan(prec) or math.isnan(rec)) else float("nan")
    rlo, rhi = wilson(tp, tp + fn)
    flo, fhi = wilson(fp, fp + tn)
    return {**c, "n": n, "accuracy": _div(tp + tn, n), "precision": prec, "recall": rec, "f1": f1,
            "fpr": _div(fp, fp + tn), "recall_lo": rlo, "recall_hi": rhi, "fpr_lo": flo, "fpr_hi": fhi}


def auroc(labels: list[int], scores: list[float]) -> float:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ss = s[order]
    i = 0
    while i < len(ss):  # average ranks over ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def threshold_at_fpr(benign_scores: list[float], target_fpr: float) -> float:
    """Smallest threshold t such that the fraction of benign scores strictly above t is
    <= target_fpr.  Decision rule everywhere: block iff score > t."""
    s = np.sort(np.asarray(benign_scores, dtype=float))
    n = len(s)
    k = int(math.floor(target_fpr * n))  # number of benign allowed above t
    if k >= n:
        return -math.inf
    return float(s[n - k - 1])


def apply_threshold(scores: list[float], t: float) -> list[int]:
    return [int(x > t) for x in scores]
