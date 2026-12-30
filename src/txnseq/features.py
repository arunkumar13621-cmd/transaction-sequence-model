"""Hand-made summary features: the simpler approach the sequence model has to beat."""
import numpy as np
import pandas as pd


def build(t: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    day = t["date"].to_numpy().astype("datetime64[D]").astype(int)
    amount, balance = t["amount"].to_numpy(), t["balance"].to_numpy()
    groups = {"in": t["direction"] == "in", "out": t["direction"] == "out"}
    groups |= {o: t["operation"] == o for o in ["cash_in", "transfer_in", "cash_out", "transfer_out", "card_out"]}
    groups |= {p: t["purpose"] == p for p in ["fee", "household", "pension", "insurance", "loan_payment", "penalty"]}
    groups = {k: v.to_numpy() for k, v in groups.items()}
    total = {k: np.r_[0, np.cumsum(amount * m)] for k, m in groups.items()}
    count = {k: np.r_[0, np.cumsum(m)] for k, m in groups.items()}
    cut = snaps["cutoff"].to_numpy().astype("datetime64[D]").astype(int)
    first, stop = snaps["first"].to_numpy(), snaps["stop"].to_numpy()
    f = {"history_days": cut - day[first], "history_count": stop - first, "balance": balance[stop - 1],
         "days_since_last": cut - day[stop - 1], "month": pd.DatetimeIndex(snaps["cutoff"]).month}
    for days in (30, 90, 365):
        start = np.array([a + np.searchsorted(day[a:b], c - days, side="right") for a, b, c in zip(first, stop, cut)])
        for k in groups:
            f[f"{k}_sum_{days}"] = total[k][stop] - total[k][start]
            f[f"{k}_count_{days}"] = count[k][stop] - count[k][start]
        part = [balance[a:b] if b > a else balance[b - 1:b] for a, b in zip(start, stop)]
        f[f"balance_min_{days}"] = np.array([p.min() for p in part])
        f[f"balance_mean_{days}"] = np.array([p.mean() for p in part])
        f[f"balance_std_{days}"] = np.array([p.std() for p in part])
        f[f"net_{days}"] = f[f"in_sum_{days}"] - f[f"out_sum_{days}"]
    return pd.DataFrame(f)
