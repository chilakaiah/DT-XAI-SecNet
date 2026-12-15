"""Unsupervised projection adaptation with a frozen source predictor."""

import argparse, copy, itertools
from pathlib import Path
import torch
from torch import nn
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from secnet.pipeline import setup, Pipeline, write
from secnet.models import Encoder, tensors, infer, seed_all
from secnet.data import Features, batches
from secnet.twin import Twin
from secnet.metrics import evaluate


def coral(x, cov):
    u = x - x.mean(0)
    d = x.size(1)
    return ((u.T @ u / max(1, len(x) - 1) - cov) ** 2).sum() / (4 * d * d)


def adapt(m, source, c, ds, args):
    seed_all(args.seed)
    device = m.device
    tr = ds[0]
    assert (tr.y == -1).all() and (tr.truth == -1).all()
    source_h = infer(m.net, source, m.encode(source))["h"]
    cov = torch.tensor(np.cov(source_h.T), dtype=torch.float32, device=device)
    h = source_h.shape[1]
    n = tr.raw.shape[1]
    result = copy.deepcopy(m)
    result.c = c
    result.features = Features(tr, c)
    z = result.features.transform(tr)
    result.scale = StandardScaler().fit(z)
    z = result.scale.transform(z)
    enc = Encoder(n, z.shape[1], h).to(device)
    dz = nn.Linear(h, z.shape[1]).to(device)
    dx = nn.Linear(h, n).to(device)
    for layer in [enc.local, enc.global_z]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(
        list(enc.parameters()) + list(dx.parameters()) + list(dz.parameters()), lr=0.001
    )
    for _ in range(2 if args.quick else 30):
        order = np.random.permutation(len(tr))
        for sl in batches(len(tr), 64):
            x, b = tensors(tr, z, order[sl], device)
            seq, v = enc(x, b)
            loss = (
                (dz(v) - b).square().mean()
                + (dx(seq) - x).square().mean()
                + args.alignment * coral(v, cov)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    result.net.enc = enc.eval().requires_grad_(False)
    # Estimate target context solely from the unlabeled training stream.
    result.twin = Twin(c).fit(tr, tr, adapt=True)
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path)
    a.add_argument("--out", type=Path, default=Path("transfer_results"))
    a.add_argument("--source", help="Single name or + separated sources")
    a.add_argument("--target")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--task", choices=["binary", "shared"], default="binary")
    a.add_argument("--alignment", type=float, default=1.0)
    a.add_argument("--quick", action="store_true")
    args = a.parse_args()
    args.epochs = None
    torch.set_num_threads(2)
    names = ["swat", "wadi", "hai"] + (["edge"] if args.task == "binary" else [])
    if bool(args.source) != bool(args.target):
        a.error("Specify both source and target")
    jobs = (
        [(args.source, args.target)]
        if args.source
        else list(itertools.permutations(names, 2))
        + [("swat+wadi", "hai")]
        + ([("swat+wadi+hai", "edge")] if args.task == "binary" else [])
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out / ("benchmark" if args.data else "synthetic") / args.task / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sources, target in jobs:
        if target in sources.split("+") or any(
            n not in names for n in sources.split("+") + [target]
        ):
            a.error("Invalid or overlapping domains")
        tc, td = setup(target, args, True)
        ps = []
        decisions = []
        thresholds = []
        for src in sources.split("+"):
            sc, sd = setup(src, args)
            m = Pipeline(sc, args.seed, dev).fit(sd)
            new = adapt(m, sd[0], tc, td, args)
            r = new.predict(td[2])
            ps.append(r["p"])
            decisions.append(r["audit"]["final"])
            thresholds.append(m.fusion.threshold)
        p = np.mean(ps, 0)
        b = (p[:, 1] >= np.mean(thresholds)).astype(int) if p.shape[1] == 2 else p.argmax(1)
        final = b.copy()
        final[np.all(np.array(decisions) == 0, axis=0)] = 0
        rows.append(dict(source=sources, target=target, **evaluate(td[2].y, p, final)))
        pd.DataFrame(rows).to_csv(out / "transfer.csv", index=False)
        print(rows[-1], flush=True)
    # In-domain fits run separately after transfer and cannot change its predictions.
    for n in sorted(set(t for s, t in jobs)):
        c, d = setup(n, args, time_only=True)
        m = Pipeline(c, args.seed, dev).fit(d)
        r = m.predict(d[2])
        rows.append(dict(source=n, target=n, **evaluate(d[2].y, r["p"], r["audit"]["final"])))
    df = pd.DataFrame(rows)
    ref = df[df.source == df.target].set_index("target").f1
    df["degradation_pp"] = 100 * (df.target.map(ref) - df.f1)
    df.to_csv(out / "transfer.csv", index=False)
    matrix = df.pivot(index="source", columns="target", values="f1")
    matrix.to_csv(out / "matrix.csv")
    from secnet.plots import heat

    heat(matrix, "Target", "Source", out / "transfer")


if __name__ == "__main__":
    main()
