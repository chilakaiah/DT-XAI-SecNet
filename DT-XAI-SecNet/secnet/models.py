"""Train the two temporal heads jointly, then freeze the encoder for trees."""

import copy, random
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from .data import batches


def seed_all(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Block(nn.Module):
    def __init__(self, n, k, d, drop):
        super().__init__()
        self.pad = d * (k - 1)
        self.conv = nn.Conv1d(n, n, k, dilation=d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(F.relu(self.conv(F.pad(x, (self.pad, 0)))))


class Encoder(nn.Module):
    def __init__(self, n, z, h):
        super().__init__()
        self.local = nn.Linear(n, h)
        self.global_z = nn.Linear(z, h)

    def forward(self, x, z):
        h = F.relu(self.global_z(z))
        return F.relu(self.local(x)) + h[:, None], h


class Network(nn.Module):
    def __init__(self, n, z, k, c, mode="both"):
        super().__init__()
        t = c["training"]
        h = t["dim"]
        f = t["filters"]
        u = t["hidden"]
        v = t["channels"]
        a = t["kernel"]
        self.mode = mode
        self.enc = Encoder(n, z, h)
        self.cnn = nn.Sequential(
            nn.Conv1d(h, f, a, padding=a // 2),
            nn.ReLU(),
            nn.Conv1d(f, 2 * f, a + 2, padding=a // 2 + 1),
            nn.ReLU(),
        )
        self.rnn = nn.LSTM(
            h if mode == "bilstm" else 2 * f, u, batch_first=True, bidirectional=True
        )
        self.att = nn.Sequential(nn.Linear(2 * u, u), nn.Tanh(), nn.Linear(u, 1))
        self.cb = nn.Sequential(
            nn.Dropout(c["dropout"][0]), nn.Linear(2 * f if mode == "cnn" else 2 * u, k)
        )
        self.tcn = nn.Sequential(
            nn.Conv1d(h, v, 1),
            *[Block(v, t["tkernel"], 2**i, c["dropout"][1]) for i in range(t["blocks"])],
        )
        self.tc = nn.Linear(v, k)

    def forward(self, x, z):
        seq, h = self.enc(x, z)
        q = seq.transpose(1, 2)
        out = {}
        att = None
        if self.mode not in ("tcn", "no_cb"):
            a = seq if self.mode == "bilstm" else self.cnn(q).transpose(1, 2)
            if self.mode == "cnn":
                context = a.mean(1)
            else:
                a, _ = self.rnn(a)
                att = self.att(a).squeeze(-1).softmax(1)
                context = (att[:, :, None] * a).sum(1)
            out["cb"] = self.cb(context)
        if self.mode in ("both", "tcn", "no_cb"):
            out["tcn"] = self.tc(self.tcn(q).mean(-1))
        return out, h, att


def tensors(d, z, i, device):
    return (torch.as_tensor(d.x(i), device=device), torch.as_tensor(z[i], device=device))


def fit_net(ds, z, c, k, device, mode="both"):
    tr, va = ds[:2]
    t = c["training"]
    net = Network(tr.raw.shape[1], z[0].shape[1], k, c, mode).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=t["lr"], weight_decay=t["decay"])
    counts = np.bincount(tr.y, minlength=k)
    if np.any(counts == 0):
        raise ValueError(
            f"Training class absent: counts={counts}. Check chronology and event annotations."
        )
    weight = torch.tensor(len(tr) / (k * counts), device=device, dtype=torch.float32)
    history = []
    best = float("inf")
    wait = 0
    for epoch in range(t["epochs"]):
        row = {}
        for part, d in enumerate([tr, va]):
            net.train(part == 0)
            order = np.random.permutation(len(d)) if part == 0 else np.arange(len(d))
            total = 0
            with torch.set_grad_enabled(part == 0):
                for sl in batches(len(d), t["batch"]):
                    idx = order[sl]
                    y = torch.as_tensor(d.y[idx], dtype=torch.long, device=device)
                    logits, _, _ = net(*tensors(d, z[part], idx, device))
                    loss = sum(F.cross_entropy(l, y, weight=weight) for l in logits.values()) / len(
                        logits
                    )
                    if part == 0:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += loss.item() * len(idx)
            row[["train", "validation"][part]] = total / len(d)
        history.append(row)
        if row["validation"] < best - t["delta"]:
            best = row["validation"]
            state = copy.deepcopy(net.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    if not np.isfinite(best):
        raise ValueError("Nonfinite training loss")
    net.load_state_dict(state)
    net.eval().requires_grad_(False)
    return net, history


@torch.no_grad()
def infer(net, d, z):
    device = next(net.parameters()).device
    outputs = {}
    for sl in batches(len(d), 128):
        a, h, att = net(*tensors(d, z, sl, device))
        a["h"] = h
        if att is not None:
            a["attention"] = att
        for name, value in a.items():
            outputs.setdefault(name, []).append(value.cpu().numpy())
    return {name: np.concatenate(v) for name, v in outputs.items()}


def tree(name, t, seed):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=t["trees"],
            min_samples_leaf=t["leaf"],
            max_depth=t.get("rf_depth"),
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        )
    return XGBClassifier(
        n_estimators=t.get("xgb_trees", t["trees"]),
        max_depth=t["depth"],
        learning_rate=t["eta"],
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=2,
        random_state=seed,
        tree_method="hist",
    )


def fit_tree(name, x, y, t, seed):
    model = tree(name, t, seed)
    model.fit(
        x, y, **({} if name == "rf" else {"sample_weight": compute_sample_weight("balanced", y)})
    )
    return model


def scores(features, trees):
    vals = {n: x for n, x in features.items() if n in ("cb", "tcn")}
    for n, model in trees.items():
        vals[n] = np.log(model.predict_proba(features["h"]).clip(1e-9))
    return vals
