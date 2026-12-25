"""Metrics: precision, recall, F1, FPR, accuracy, plus latency, bootstrap CI and exact McNemar test."""
import math

import numpy as np


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def to_binary(verdicts, review_as="block"):
    """1 = blocked. REVIEW (abstain) counts as blocked (strict) or allowed (lenient). Report both."""
    return np.array([1 if v == "BLOCK" or (v == "REVIEW" and review_as == "block") else 0 for v in verdicts])


def summarize(y_true, verdicts, review_as="block"):
    y_pred = to_binary(verdicts, review_as)
    tp, fp, tn, fn = confusion(y_true, y_pred)

    def div(a, b):
        return a / b if b else float("nan")

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "n": len(verdicts), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": div(tp + tn, len(verdicts)),
        "precision": precision, "recall": recall,
        "F1": div(2 * tp, 2 * tp + fp + fn),
        "FPR": div(fp, fp + tn),
        "abstention": sum(v == "REVIEW" for v in verdicts) / max(len(verdicts), 1),
    }


def bootstrap_ci(y_true, y_pred, stat, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = [stat(y_true[i], y_pred[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(y_true, pred_a, pred_b):
    """Two-sided exact McNemar p-value: do systems A and B make different mistakes?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


if __name__ == "__main__":   # self-test, no GPU needed
    y = [1, 1, 1, 0, 0]
    v = ["BLOCK", "REVIEW", "ALLOW", "BLOCK", "ALLOW"]
    s = summarize(y, v, "block")
    assert (s["TP"], s["FN"], s["FP"], s["TN"]) == (2, 1, 1, 1)
    assert abs(s["abstention"] - 0.2) < 1e-9
    assert mcnemar_exact(y, [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]) == 1.0
    print("evaluate self-test passed:", s)
