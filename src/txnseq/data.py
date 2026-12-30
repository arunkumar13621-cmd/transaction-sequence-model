"""Load the bank tables, check them, and turn each transaction into small whole-number codes."""
import hashlib
import numpy as np
import pandas as pd
from . import config as C

TYPE = {"PRIJEM": "in", "VYDAJ": "out", "VYBER": "out"}
OPERATION = {"VKLAD": "cash_in", "PREVOD Z UCTU": "transfer_in", "VYBER": "cash_out",
             "PREVOD NA UCET": "transfer_out", "VYBER KARTOU": "card_out"}
PURPOSE = {"UROK": "interest", "SLUZBY": "fee", "SIPO": "household", "DUCHOD": "pension",
           "POJISTNE": "insurance", "UVER": "loan_payment", "SANKC. UROK": "penalty"}


def load() -> pd.DataFrame:
    path = C.RAW / "trans.asc"
    if hashlib.sha256(path.read_bytes()).hexdigest() != C.TRANS_SHA256:
        raise ValueError("trans.asc is not the file this project was built on")
    t = pd.read_csv(path, sep=";", low_memory=False)
    t["date"] = pd.to_datetime("19" + t["date"].astype(str), format="%Y%m%d")
    return clean(t)


def clean(t: pd.DataFrame) -> pd.DataFrame:
    if t["trans_id"].duplicated().any():
        raise ValueError("duplicate transaction ids")
    if not t["type"].isin(TYPE).all():
        raise ValueError("unknown transaction type")
    if (t["amount"] < 0).any() or t[["account_id", "date", "amount", "balance"]].isna().any().any():
        raise ValueError("missing or negative values")
    purpose = t["k_symbol"].fillna("").str.strip()
    if not purpose.isin([*PURPOSE, ""]).all():
        raise ValueError("unknown transaction purpose")
    out = pd.DataFrame({
        "account_id": t["account_id"], "trans_id": t["trans_id"], "date": t["date"],
        "amount": t["amount"].astype(float), "balance": t["balance"].astype(float),
        "direction": t["type"].map(TYPE),
        "operation": t["operation"].map(OPERATION).fillna("none"),
        "purpose": purpose.map(PURPOSE).fillna("none")})
    return out.sort_values(["account_id", "date", "trans_id"], kind="stable").reset_index(drop=True)


class Encoder:
    """Learns its bins from the pretraining period only, so later data cannot leak in."""
    BINS = 32
    GAPS = np.array([0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 90])

    def fit(self, t):
        q = np.linspace(0, 1, self.BINS + 1)[1:-1]
        self.kinds = {k: i + 1 for i, k in enumerate(sorted(self._kind(t).unique()))}   # 0 = never seen
        self.amount_edges = np.unique(np.quantile(t["amount"], q))
        self.balance_edges = np.unique(np.quantile(t["balance"], q))
        return self

    @staticmethod
    def _kind(t):
        return t["direction"] + "/" + t["operation"] + "/" + t["purpose"]

    def sizes(self):
        return [len(self.kinds) + 1, len(self.amount_edges) + 1, len(self.balance_edges) + 2, len(self.GAPS) + 1, 32]

    def transform(self, t):
        gap = t.groupby("account_id")["date"].diff().dt.days.fillna(0).to_numpy()
        balance = np.searchsorted(self.balance_edges, t["balance"], side="right") + 1
        balance[t["balance"].to_numpy() < 0] = 0                                       # below zero gets its own code
        return np.column_stack([
            self._kind(t).map(self.kinds).fillna(0).astype(int),
            np.searchsorted(self.amount_edges, t["amount"], side="right"),
            balance,
            np.searchsorted(self.GAPS, gap, side="right"),
            t["date"].dt.day]).astype(np.int64)


def product_dates():
    """First card date and first loan date for each account."""
    card = pd.read_csv(C.RAW / "card.asc", sep=";").merge(pd.read_csv(C.RAW / "disp.asc", sep=";")[["disp_id", "account_id"]], on="disp_id")
    card["date"] = pd.to_datetime("19" + card["issued"].astype(str).str[:6], format="%Y%m%d")
    loan = pd.read_csv(C.RAW / "loan.asc", sep=";")
    loan["date"] = pd.to_datetime("19" + loan["date"].astype(str), format="%Y%m%d")
    return card.groupby("account_id")["date"].min(), loan.groupby("account_id")["date"].min()


def snapshots(t, card, loan, start, end):
    """One row per account and month end. Each label looks only at the HORIZON days after that date.
    A label is -1 when the question does not apply, such as an account that already has a card."""
    rows, horizon = [], np.timedelta64(C.HORIZON, "D")
    never = np.datetime64("NaT", "D")
    card, loan = ({a: d.to_datetime64().astype("datetime64[D]") for a, d in s.items()} for s in (card, loan))
    ends = pd.date_range(start, end, freq="ME").to_numpy().astype("datetime64[D]")
    for acc, idx in t.groupby("account_id", sort=True).indices.items():
        dates = t["date"].to_numpy()[idx].astype("datetime64[D]")
        negative = dates[t["balance"].to_numpy()[idx] < 0]
        c, l = (first_date.get(acc, never) for first_date in (card, loan))
        for cut in ends:
            n = np.searchsorted(dates, cut, side="right")
            if n < C.MIN_HISTORY:
                continue
            recent = ((negative <= cut) & (negative > cut - horizon)).any()
            row = [acc, cut, idx[0], idx[0] + n]
            row.append(-1 if recent else int(((negative > cut) & (negative <= cut + horizon)).any()))
            for d in (c, l):
                row.append(-1 if d <= cut else int(cut < d <= cut + horizon))
            rows.append(row)
    return pd.DataFrame(rows, columns=["account_id", "cutoff", "first", "stop", *C.TASKS])
