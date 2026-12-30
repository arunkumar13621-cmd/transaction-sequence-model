import json, sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from txnseq import baseline as B, config as C, data as D, evaluate as E, features as F, model as M

started = time.time()
log = lambda s: print(f"[{time.time() - started:6.0f}s] {s}", flush=True)
t = D.load()
card, loan = D.product_dates()
train, valid, test = (D.snapshots(t, card, loan, *w) for w in (C.TRAIN, C.VALID, C.TEST))
past = t["date"] <= C.PRETRAIN_END
enc = D.Encoder().fit(t[past])
codes = enc.transform(t)
log(f"{len(t):,} transactions; {len(train):,} / {len(valid):,} / {len(test):,} scoring rows")

# Pretraining sees only transactions up to PRETRAIN_END and no labels.
g = t.reset_index().groupby("account_id")["index"].min()
seen = t[past].groupby("account_id").size()
first = g[seen.index].to_numpy(); stop = first + seen.to_numpy()
new = lambda seed: (torch.manual_seed(seed), M.SequenceModel(enc.sizes()))[1]
base = new(0)
loss = M.pretrain(base, codes, first, stop, log=log)
torch.save(base.state_dict(), C.OUT / "pretrained.pt")

x = [F.build(t, s) for s in (train, valid, test)]
z = [M.apply(base, codes, s) for s in (train, valid, test)]
log("features and embeddings ready")


def sample(s, seed, negatives=14000):
    """All rows with an event plus a random set of the rest, so training fits on a laptop."""
    event = (s[C.TASKS] == 1).any(axis=1).to_numpy()
    rest = np.random.default_rng(seed).permutation(np.flatnonzero(~event))[:negatives]
    return s.iloc[np.sort(np.r_[np.flatnonzero(event), rest])]


def sequence(rows, seed, pretrained, epochs=C.FINETUNE_EPOCHS):
    m = new(100 + seed)
    if pretrained:
        m.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("answer")}, strict=False)
    M.finetune(m, codes, sample(rows, seed), valid, lambda s: E.mean_ap(valid, s), epochs, lr=3e-4 if pretrained else 1e-3, seed=seed, log=log)
    return M.apply(m, codes, valid, "answer"), M.apply(m, codes, test, "answer")


def average(runs):
    return [np.mean([E.ranks(r[i]) for r in runs], axis=0) for i in range(2)]


both = [np.hstack(p) for p in zip(x, z)]
runs = {"Logistic regression, hand-made features": [B.logistic(x[0], train, x[1], x[2])],
        "Boosted trees, hand-made features": [B.boosted(x[0], train, x[1], x[2], seed=s) for s in C.SEEDS],
        "Logistic regression, frozen embeddings": [B.logistic(z[0], train, z[1], z[2], scale="standard", c=0.01)],
        "Boosted trees, features and embeddings": [B.boosted(both[0], train, both[1], both[2], seed=s) for s in C.SEEDS]}
log("simple models done")
for name, pre in (("Transformer, no pretraining", False), ("Transformer, pretrained", True)):
    runs[name] = [sequence(train, s, pre) for s in C.SEEDS]
final = {k: average(v) for k, v in runs.items()}
final["Blend: boosted trees and pretrained transformer"] = [(a + b) / 2 for a, b in zip(final["Boosted trees, hand-made features"], final["Transformer, pretrained"])]

chosen = max(final, key=lambda k: E.mean_ap(valid, final[k][0]))      # chosen on validation only
result = {"transactions": len(t), "accounts": int(t["account_id"].nunique()), "pretrain_transactions": int(past.sum()),
          "parameters": sum(p.numel() for p in base.parameters()), "pretrain_loss": loss,
          "rows": {"train": len(train), "valid": len(valid), "test": len(test)}, "chosen": chosen, "models": {}}
simple = "Boosted trees, hand-made features"
for k, (v, s) in final.items():
    result["models"][k] = {"valid": E.table(valid, v), "test": E.table(test, s), "ci": E.bootstrap(test, s),
                           "minus_boosted": E.bootstrap(test, s, final[simple][1]) if k != simple else None,
                           "test_mean_ap_by_seed": [E.mean_ap(test, r[1]) for r in runs.get(k, [])]}
    log(f"{k}: valid {result['models'][k]['valid']['mean_ap']:.4f} test {result['models'][k]['test']['mean_ap']:.4f}")
result["pretraining_gain"] = E.bootstrap(test, final["Transformer, pretrained"][1], final["Transformer, no pretraining"][1])

# How much does pretraining matter when only one customer in ten has labels?
few = {"Boosted trees, hand-made features": [], "Transformer, no pretraining": [], "Transformer, pretrained": []}
for s in C.SEEDS:
    ids = np.random.default_rng(s).permutation(train["account_id"].unique())
    keep = train["account_id"].isin(ids[:len(ids) // 10]).to_numpy()
    few["Boosted trees, hand-made features"].append(B.boosted(x[0][keep], train[keep], x[1], x[2], seed=s))
    few["Transformer, no pretraining"].append(sequence(train[keep], s, False, 6))
    few["Transformer, pretrained"].append(sequence(train[keep], s, True, 6))
result["few_labels"] = {k: [E.table(test, r[1])["mean_ap"] for r in v] for k, v in few.items()}
log(str(result["few_labels"]))
np.savez_compressed(C.OUT / "test_scores.npz", **{f"m{i}": final[k][1] for i, k in enumerate(final)})
json.dump(result, open(C.OUT / "summary.json", "w"), indent=2)
log("done")
