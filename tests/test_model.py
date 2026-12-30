import numpy as np
import pandas as pd
import pytest
import torch
from txnseq import config as C, data as D, evaluate as E, features as F, model as M


def raw(n=60, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for acc in (1, 2, 3):
        d = pd.Timestamp("1994-01-05") + pd.to_timedelta(np.sort(r.integers(0, 700, n)), "D")
        out.append(pd.DataFrame({"trans_id": np.arange(n) + acc * 1000, "account_id": acc, "date": d,
                                 "type": r.choice(["PRIJEM", "VYDAJ"], n), "operation": r.choice(["VKLAD", "VYBER", None], n),
                                 "amount": r.uniform(1, 5000, n).round(1), "balance": r.uniform(100, 30000, n).round(1), "k_symbol": None}))
    return pd.concat(out, ignore_index=True)


@pytest.fixture
def t():
    return D.clean(raw())


@pytest.fixture
def small():
    torch.manual_seed(0)
    return M.SequenceModel([15, 32, 33, 13, 32], dim=16, layers=1, heads=2).eval()


NONE = pd.Series(dtype="datetime64[ns]")


def test_bad_rows_stop_the_run():
    for column, value in (("amount", -1), ("type", "???"), ("trans_id", 1001), ("balance", None), ("k_symbol", "???")):
        bad = raw()
        bad[column] = bad[column].astype(object)
        bad.loc[0, column] = value
        with pytest.raises(ValueError):
            D.clean(bad)


def test_labels_look_only_at_the_next_90_days(t):
    cut = pd.Timestamp("1995-03-31")
    for days, want in ((0, -1), (1, 1), (90, 1), (91, 0)):
        card = pd.Series({1: cut + pd.Timedelta(days=days)})
        s = D.snapshots(t, card, NONE, "1995-03-31", "1995-03-31").set_index("account_id")
        assert s.loc[1, "card"] == want and s.loc[2, "card"] == 0


def test_recent_overdraft_is_not_scored(t):
    cut = pd.Timestamp("1995-03-31")
    for shift, want in ((-10, -1), (10, 1)):
        u = t.copy()
        i = (u.loc[u.account_id == 1, "date"] - (cut + pd.Timedelta(days=shift))).abs().idxmin()
        u.loc[i, "balance"] = -50.0
        s = D.snapshots(u, NONE, NONE, "1995-03-31", "1995-03-31").set_index("account_id")
        assert s.loc[1, "overdraft"] == want


def test_nothing_after_the_scoring_date_changes_the_inputs(t):
    s = D.snapshots(t, NONE, NONE, "1995-03-31", "1995-03-31")
    changed = t.copy()
    later = changed["date"] > pd.Timestamp("1995-03-31")
    assert later.any()
    changed.loc[later, ["amount", "balance"]] = 9e6
    pd.testing.assert_frame_equal(F.build(t, s), F.build(changed, s))
    enc = D.Encoder().fit(t[~later])
    a, b = (M.windows(enc.transform(q), s["first"].to_numpy(), s["stop"].to_numpy())[0] for q in (t, changed))
    assert torch.equal(a, b)


def test_features_match_a_direct_count(t):
    s = D.snapshots(t, NONE, NONE, "1995-03-31", "1995-03-31")
    f = F.build(t, s)
    for row, acc in enumerate(s["account_id"]):
        w = t[(t.account_id == acc) & (t.date <= "1995-03-31") & (t.date > pd.Timestamp("1995-03-31") - pd.Timedelta(days=90))]
        assert f.loc[row, "in_sum_90"] == pytest.approx(w.loc[w.direction == "in", "amount"].sum())
        assert f.loc[row, "out_count_90"] == (w.direction == "out").sum()


def test_model_cannot_see_the_future(small):
    x = torch.randint(0, 13, (2, 20, 5))
    y = x.clone(); y[:, 12:] = 1
    with torch.no_grad():
        assert torch.allclose(small(x)[:, :12], small(y)[:, :12], atol=1e-5)


def test_padding_does_not_change_the_summary(small):
    x = torch.randint(0, 13, (1, 10, 5))
    padded = torch.cat([x, torch.zeros(1, 30, 5, dtype=torch.long)], 1)
    n = torch.tensor([10])
    with torch.no_grad():
        assert torch.allclose(small.summary(x, n), small.summary(padded, n), atol=1e-5)


def test_window_keeps_the_latest_transactions():
    codes = np.arange(300)[:, None]
    x, n = M.windows(codes, np.array([0, 100]), np.array([200, 110]))
    assert n.tolist() == [C.CONTEXT, 10]
    assert x[0, 0, 0] == 200 - C.CONTEXT and x[0, -1, 0] == 199 and x[1, 9, 0] == 109 and x[1, 10:].sum() == 0


def test_pretraining_learns_a_repeating_pattern():
    n = 2000
    codes = np.column_stack([np.arange(n) % 3, np.arange(n) % 4, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)])
    torch.manual_seed(0)
    m = M.SequenceModel([5, 5, 5, 5, 5], dim=16, layers=1, heads=2)
    h = M.pretrain(m, codes, np.array([0]), np.array([n]), epochs=60, batch=8, log=lambda s: None)
    assert h[-1] < h[0] / 3


def test_perfect_scores_and_not_applicable_rows():
    s = pd.DataFrame({"account_id": range(6), "overdraft": [1, 0, 0, 0, 0, -1], "card": [0, 1, 0, 0, 0, -1], "loan": [0, 0, 1, 0, 0, -1]})
    scores = np.vstack([np.eye(3), np.zeros((2, 3)), np.full((1, 3), 99.0)])
    r = E.table(s, scores)
    assert r["mean_ap"] == 1.0 and r["card"]["rows"] == 5
