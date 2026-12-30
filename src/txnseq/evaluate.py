"""Average precision suits rare outcomes. Confidence ranges resample whole customers, not rows,
because the same customer appears at several month ends."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from . import config as C


def table(snaps, scores):
    out = {}
    for i, task in enumerate(C.TASKS):
        y = snaps[task].to_numpy()
        ok = y >= 0
        s, y = scores[ok, i], y[ok]
        top = np.argsort(-s, kind="stable")[:max(1, len(s) // 100)]
        out[task] = {"rows": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
                     "ap": float(average_precision_score(y, s)), "auc": float(roc_auc_score(y, s)),
                     "precision_top1pct": float(y[top].mean()), "recall_top1pct": float(y[top].sum() / y.sum())}
    out["mean_ap"] = float(np.mean([out[k]["ap"] for k in C.TASKS]))
    return out


def mean_ap(snaps, scores):
    return table(snaps, scores)["mean_ap"]


def bootstrap(snaps, a, b=None, rounds=500, seed=0):
    """95% range for average precision of a, or for a minus b, for each task and for the mean."""
    rng = np.random.default_rng(seed)
    groups = list(snaps.reset_index(drop=True).groupby("account_id").indices.values())
    draws = []
    for _ in range(rounds):
        rows = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        sample, line = snaps.iloc[rows], []
        for i, task in enumerate(C.TASKS):
            y = sample[task].to_numpy()
            ok = y >= 0
            ap = average_precision_score(y[ok], a[rows][ok, i])
            line.append(ap - (average_precision_score(y[ok], b[rows][ok, i]) if b is not None else 0))
        draws.append([*line, np.mean(line)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {k: [float(l), float(h)] for k, l, h in zip([*C.TASKS, "mean_ap"], lo, hi)}


def ranks(scores):
    """Puts different models on the same 0 to 1 scale so they can be averaged."""
    return np.argsort(np.argsort(scores, axis=0, kind="stable"), axis=0) / (len(scores) - 1)
