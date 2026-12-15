"""Latent tree SHAP and original-channel fused explanations."""

import numpy as np, pandas as pd, torch, json
from .data import batches
from .models import scores


def tree_values(explainer, x, y):
    a = explainer.shap_values(x, check_additivity=False)
    if isinstance(a, list):
        a = np.stack(a, axis=-1)
    return a[np.arange(len(x)), :, y] if a.ndim == 3 else a * np.where(y[:, None] == 1, 1, -1)


def online(m, r, out):
    import shap

    h = r["latent"]["h"]
    y = r["before"]
    trees = {n: shap.TreeExplainer(v) for n, v in m.trees.items()}
    with open(out / "threats.jsonl", "w") as f:
        for sl in batches(len(y), 128):
            vals = {n: tree_values(t, h[sl], y[sl]) for n, t in trees.items()}
            for j, i in enumerate(range(sl.start, sl.stop)):
                states = {
                    m.c["columns"][a]: float(r["evidence"][i, a])
                    for a in np.argsort(-r["evidence"][i])[:5]
                }
                row = dict(
                    window=i,
                    **{n: v[i].item() for n, v in r["audit"].items()},
                    confidence=float(r["confidence"][i]),
                    before=int(y[i]),
                    label=m.c["labels"][r["audit"]["final"][i]],
                    states=states,
                    attention=r["latent"]["attention"][i].tolist(),
                    contributions={
                        n: float(r["w"][i, a] * p[i, y[i]])
                        for a, (n, p) in enumerate(r["ps"].items())
                    },
                    tree_shap={
                        n: {str(a): float(v[j, a]) for a in np.argsort(-abs(v[j]))[:10]}
                        for n, v in vals.items()
                    }
                )
                f.write(json.dumps(row) + "\n")
    np.savez_compressed(
        out / "evidence.npz", attention=r["latent"]["attention"], states=r["evidence"]
    )


def explain(m, ds, r, args, out):
    import shap, itertools
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors
    from lime.lime_tabular import LimeTabularExplainer
    from scipy.stats import spearmanr

    tr, _, te = ds
    rng = np.random.default_rng(m.seed)
    means = np.concatenate([tr.x(sl).mean(1) for sl in batches(len(tr))])[tr.y == 0]
    bg = (
        KMeans(n_clusters=min(4 if args.quick else 100, len(means)), random_state=m.seed, n_init=3)
        .fit(means)
        .cluster_centers_
    )
    group = [np.flatnonzero(te.y == 0), np.flatnonzero(te.y > 0)]
    n = min(args.explain // 2, *map(len, group))
    indices = [i for g in group for i in rng.choice(g, n, replace=False)]
    if args.explain == 1:
        indices = [0]
    if args.alerts:
        indices = sorted(set(indices) | set(np.flatnonzero(r["audit"]["final"] > 0)))
    if not indices:
        raise ValueError("No eligible windows for local explanations")
    names = m.c["columns"]
    rows = []
    summary = []
    vectors = []

    def corr(a, b):
        ids = np.union1d(np.argsort(-abs(a))[:20], np.argsort(-abs(b))[:20])
        return (
            spearmanr(abs(a[ids]), abs(b[ids])).statistic
            if np.ptp(abs(a[ids])) and np.ptp(abs(b[ids]))
            else float(np.allclose(a, b))
        )

    for i in indices:
        x = te.x(i)
        center = x.mean(0)
        label = int(r["before"][i])

        @torch.no_grad()
        def predict(u):
            ans = []
            for sl in batches(len(u), 128):
                data = (x[None] + (u[sl] - center)[:, None]).astype("f")
                z = m.scale.transform(m.features(data)).astype("f")
                o, h, _ = m.net(
                    torch.tensor(data, device=m.device), torch.tensor(z, device=m.device)
                )
                vals = scores({n: t.cpu().numpy() for n, t in dict(o, h=h).items()}, m.trees)
                ans.append(m.fusion.predict(vals)[0])
            return np.concatenate(ans)

        runs = []
        for rep in range(args.repeats):
            np.random.seed(m.seed + rep)
            sh = shap.KernelExplainer(lambda u: predict(u)[:, label], bg).shap_values(
                center, nsamples=48 if args.quick else 2048, l1_reg=0
            )
            lime = LimeTabularExplainer(
                means, feature_names=names, discretize_continuous=False, random_state=m.seed + rep
            )
            exp = lime.explain_instance(
                center,
                predict,
                labels=tuple(range(len(m.c["labels"]))),
                num_features=min(10, len(names)),
                num_samples=80 if args.quick else 1000,
            )
            li = np.zeros(len(names))
            for j, v in exp.as_map()[label]:
                li[j] = v
            runs.append(sh)
            mask = center.copy()
            top = np.argsort(-abs(sh))[:5]
            mask[top] = means.mean(0)[top]
            # Undiscretized LIME uses standardized coordinates for each local linear model.
            u = (center - lime.scaler.mean_) / lime.scaler.scale_
            surrogate_p = np.array(
                [
                    exp.intercept[j] + sum(u[q] * v for q, v in exp.as_map()[j])
                    for j in range(len(m.c["labels"]))
                ]
            )
            surrogate = surrogate_p[label]
            surrogate_label = (
                int(surrogate_p[1] >= m.fusion.threshold)
                if len(surrogate_p) == 2
                else int(surrogate_p.argmax())
            )
            rows.extend(
                dict(window=i, repeat=rep, channel=name, shap=sh[j], lime=li[j])
                for j, name in enumerate(names)
            )
            summary.append(
                dict(
                    window=i,
                    repeat=rep,
                    shap_lime=corr(sh, li),
                    surrogate_fidelity=int(surrogate_label == label),
                    probability_error=abs(surrogate - r["p"][i, label]),
                    deletion_drop=r["p"][i, label] - predict(mask[None])[0, label],
                    dt_overlap=(
                        bool(set(top) & set(np.argsort(-r["evidence"][i])[:5]))
                        if r["audit"]["final"][i]
                        else np.nan
                    ),
                )
            )
        vectors.append(np.mean(runs, 0))
        stability = (
            np.mean([corr(a, b) for a, b in itertools.combinations(runs, 2)])
            if len(runs) > 1
            else np.nan
        )
        for row in summary[-args.repeats :]:
            row["run_stability"] = stability
    vectors = np.stack(vectors)
    h = r["latent"]["h"][indices]
    labels = r["before"][indices]
    for a, i in enumerate(indices):
        neighbors = np.where((labels == labels[a]) & (np.arange(len(labels)) != a))[0]
        neighbors = neighbors[np.argsort(np.linalg.norm(h[neighbors] - h[a], axis=1))[:5]]
        st = [
            np.clip(
                1 - np.linalg.norm(vectors[a] - vectors[b]) / (np.linalg.norm(h[a] - h[b]) + 1e-8),
                0,
                1,
            )
            for b in neighbors
        ]
        for row in summary[a * args.repeats : (a + 1) * args.repeats]:
            row["neighbor_stability"] = np.mean(st) if st else np.nan
    pd.DataFrame(rows).to_csv(out / "local.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "explanations.csv", index=False)
