"""A small transformer that reads a customer's transactions in order.

Pretraining: guess the kind, amount and timing of the next transaction. No labels are needed.
Fine-tuning: the same network answers three yes or no questions about the next 90 days."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import config as C

TARGETS = [0, 1, 3]     # kind, amount and gap columns of the next transaction


class SequenceModel(nn.Module):
    def __init__(self, sizes, dim=C.DIM, layers=C.LAYERS, heads=C.HEADS, tasks=len(C.TASKS)):
        super().__init__()
        self.embed = nn.ModuleList(nn.Embedding(s, dim) for s in sizes)
        self.position = nn.Embedding(C.CONTEXT, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, C.DROPOUT, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.next = nn.ModuleList(nn.Linear(dim, sizes[c]) for c in TARGETS)
        self.answer = nn.Linear(2 * dim, tasks)

    def forward(self, x):
        n = x.shape[1]
        h = sum(e(x[..., i]) for i, e in enumerate(self.embed)) + self.position.weight[:n]
        mask = torch.triu(torch.full((n, n), float("-inf")), 1)     # a transaction can only see earlier ones
        return self.norm(self.body(h, mask=mask, is_causal=True))

    def summary(self, x, length):
        """Last real state plus the average state. Padding sits at the end, so it never reaches a real state."""
        h = self(x)
        keep = (torch.arange(x.shape[1])[None] < length[:, None]).unsqueeze(-1)
        return torch.cat([h[torch.arange(len(h)), length - 1], (h * keep).sum(1) / length[:, None]], 1)


def windows(codes, first, stop):
    """The last CONTEXT transactions before each scoring date, padded at the end."""
    length = np.minimum(stop - first, C.CONTEXT)
    at = (stop - length)[:, None] + np.arange(C.CONTEXT)
    ok = np.arange(C.CONTEXT) < length[:, None]
    x = np.where(ok[..., None], codes[np.where(ok, at, 0)], 0)
    return torch.from_numpy(x), torch.from_numpy(length)


def next_loss(model, x, length):
    h = model(x)[:, :-1]
    keep = torch.arange(1, x.shape[1])[None] < length[:, None]
    return [F.cross_entropy(head(h[keep]), x[:, 1:][keep][:, c]) for head, c in zip(model.next, TARGETS)]


def pretrain(model, codes, first, stop, epochs=C.PRETRAIN_EPOCHS, batch=64, seed=0, log=print):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    steps = epochs * int(np.ceil(((stop - first) / C.CONTEXT + 1).astype(int).sum() / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + epochs)
    history = []
    for epoch in range(epochs):
        model.train()
        ends = np.concatenate([np.arange(b, a + 1, -C.CONTEXT) - min(rng.integers(C.CONTEXT), b - a - 2) * (epoch > 0) for a, b in zip(first, stop)])
        begins = np.concatenate([np.full(len(np.arange(b, a + 1, -C.CONTEXT)), a) for a, b in zip(first, stop)])
        good = ends - begins >= 2
        ends, begins, seen = ends[good], begins[good], []
        for ids in np.array_split(rng.permutation(len(ends)), max(1, len(ends) // batch)):
            loss = sum(next_loss(model, *windows(codes, begins[ids], ends[ids])))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            seen.append(loss.item())
        history.append(float(np.mean(seen)))
        log(f"pretrain epoch {epoch + 1}: loss {history[-1]:.3f}")
    return history


@torch.no_grad()
def apply(model, codes, snaps, what="summary", batch=512):
    model.eval()
    out = []
    first, stop = snaps["first"].to_numpy(), snaps["stop"].to_numpy()
    for i in range(0, len(snaps), batch):
        s = model.summary(*windows(codes, first[i:i + batch], stop[i:i + batch]))
        out.append((s if what == "summary" else model.answer(s)).numpy())
    return np.concatenate(out)


def finetune(model, codes, snaps, valid, score, epochs=C.FINETUNE_EPOCHS, batch=128, lr=3e-4, seed=0, log=print):
    """Trains all three questions together and keeps the epoch that does best on validation."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    y = torch.from_numpy(snaps[C.TASKS].to_numpy().astype(np.float32))
    first, stop = snaps["first"].to_numpy(), snaps["stop"].to_numpy()
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    chunks = max(1, len(snaps) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * chunks)
    best = (-1.0, None)
    for epoch in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(snaps)), chunks):
            logit = model.answer(model.summary(*windows(codes, first[ids], stop[ids])))
            keep = y[ids] >= 0
            loss = F.binary_cross_entropy_with_logits(logit[keep], y[ids][keep])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        s = score(apply(model, codes, valid, "answer"))
        log(f"fine-tune epoch {epoch + 1}: validation average precision {s:.4f}")
        if s > best[0]:
            best = (s, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return best[0]
