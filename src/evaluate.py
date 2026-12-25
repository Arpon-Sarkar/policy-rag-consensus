"""Metrics, bootstrap confidence intervals and an exact McNemar test. Uses numpy only."""
import math

import numpy as np


def to_binary(verdicts, review_as="block"):
    """1 = blocked. REVIEW counts as blocked (strict) or allowed (lenient). Report both."""
    out = []
    for v in verdicts:
        blocked = v == "BLOCK" or (v == "REVIEW" and review_as == "block")
        out.append(1 if blocked else 0)
    return np.array(out)


def summarize(y_true, verdicts, review_as="block"):
    y_true = np.asarray(y_true)
    y_pred = to_binary(verdicts, review_as)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    def div(a, b):
        return a / b if b else float("nan")

    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": div(tp + tn, len(y_true)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "F1": div(2 * tp, 2 * tp + fp + fn),
        "FPR": div(fp, fp + tn),                       # benign cases wrongly blocked
        "abstention": sum(v == "REVIEW" for v in verdicts) / len(verdicts),
    }


def bootstrap_ci(y_true, y_pred, stat, n_boot=2000, seed=42):
    """95% percentile CI for stat(y_true, y_pred), resampling cases with replacement."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(stat(y_true[idx], y_pred[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(y_true, pred_a, pred_b):
    """Two-sided exact McNemar p-value: do systems A and B make different mistakes?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int((a_ok & ~b_ok).sum())    # A right, B wrong
    c = int((~a_ok & b_ok).sum())    # A wrong, B right
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


if __name__ == "__main__":   # quick self-test, no GPU needed
    y = [1, 1, 1, 0, 0]
    v = ["BLOCK", "REVIEW", "ALLOW", "BLOCK", "ALLOW"]
    s = summarize(y, v, "block")
    assert s["TP"] == 2 and s["FN"] == 1 and s["FP"] == 1 and s["TN"] == 1
    assert abs(s["abstention"] - 0.2) < 1e-9
    print("evaluate self-test passed:", s)
    print("McNemar p (identical systems) =", mcnemar_exact(y, [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]))
