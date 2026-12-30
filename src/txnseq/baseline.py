import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from . import config as C


def logistic(x, snaps, *others, scale="quantile", c=0.1):
    step = QuantileTransformer(output_distribution="normal", random_state=0) if scale == "quantile" else StandardScaler()
    return _each(lambda i: make_pipeline(step, LogisticRegression(C=c, max_iter=2000)), x, snaps, others)


def boosted(x, snaps, *others, seed=0):
    return _each(lambda i: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5,
                                          random_state=seed, n_jobs=2, verbose=-1), x, snaps, others)


def _each(make, x, snaps, others):
    """One model per question; returns a score column per question for each other table."""
    x, out = np.asarray(x), [[] for _ in others]
    for i, task in enumerate(C.TASKS):
        y = snaps[task].to_numpy()
        m = make(i).fit(x[y >= 0], y[y >= 0])
        for o, other in zip(out, others):
            o.append(m.predict_proba(np.asarray(other))[:, 1])
    return [np.column_stack(o) for o in out]
