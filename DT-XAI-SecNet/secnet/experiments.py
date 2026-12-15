"""Optional studies. No test labels enter fitting or model selection."""

import time, itertools, copy, os
from dataclasses import replace
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from .models import infer, fit_net, fit_tree, seed_all
from .fusion import prob
from .metrics import evaluate


def tune_neural(ds, z, c, k, device, out, seed):
    import optuna

    t = c["training"]
    for branch in ["cb", "tcn"]:

        def objective(trial):
            cfg = copy.deepcopy(c)
            params = cfg["training"]
            space = (
                {"filters": [32, 64], "kernel": [3, 5], "hidden": [64, 128, 256]}
                if branch == "cb"
                else {"blocks": [3, 4, 5], "channels": [32, 64, 128], "tkernel": [2, 3, 5]}
            )
            space.update(batch=[32, 64, 128], dim=[64, 128, 256])
            for key, options in space.items():
                params[key] = trial.suggest_categorical(key, options)
            params["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
            params["decay"] = trial.suggest_float("decay", 1e-6, 1e-4, log=True)
            cfg["dropout"][int(branch == "tcn")] = trial.suggest_float("dropout", 0.1, 0.5)
            seed_all(seed)
            net, _ = fit_net(ds, z, cfg, k, device, branch)
            return f1_score(ds[1].y, infer(net, ds[1], z[1])[branch].argmax(1), average="macro")

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=2 if t["trees"] == 16 else 40)
        study.trials_dataframe().to_csv(out / (branch + "_trials.csv"), index=False)
        params = dict(study.best_params)
        c["dropout"][int(branch == "tcn")] = params.pop("dropout")
        t.update(params)
    seed_all(seed)


def tune_trees(x, y, v, yv, c, out, seed):
    t = c["training"]
    quick = t["trees"] == 16
    for n, grid in [
        ("rf", dict(trees=[100, 300, 500], rf_depth=[None, 20, 40], leaf=[1, 2, 4, 8])),
        ("xgb", dict(xgb_trees=[200, 300, 500], depth=[4, 6, 8], eta=[0.03, 0.05, 0.1])),
    ]:
        trials = []
        for params in list(ParameterGrid(grid))[: 2 if quick else None]:
            model = fit_tree(n, x, y, {**t, **params}, seed)
            trials.append(
                dict(params=params, macro=f1_score(yv, model.predict(v), average="macro"))
            )
        t.update(max(trials, key=lambda a: a["macro"])["params"])
        pd.DataFrame(trials).to_csv(out / (n + "_grid.csv"), index=False)


def baselines(m, ds, result):
    tr, va, te = ds
    c = m.c
    z = [m.encode(d) for d in ds]
    for name, clf in [
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=m.seed)),
        ("rf", None),
        ("xgb", None),
    ]:
        model = (
            clf.fit(z[0], tr.y)
            if clf is not None
            else fit_tree(name, z[0], tr.y, c["training"], m.seed)
        )
        p = model.predict_proba(z[2])
        result[name] = evaluate(te.y, p, p.argmax(1))
    for name in ["cnn", "bilstm", "tcn"]:
        seed_all(m.seed)
        net, _ = fit_net(ds, z, c, len(c["labels"]), m.device, name)
        p = prob(infer(net, te, z[2])["tcn" if name == "tcn" else "cb"])
        result[name] = evaluate(te.y, p, p.argmax(1))


def ablate(m, ds, r, result):
    from .pipeline import Pipeline

    te = ds[2]
    for n in [
        "cb",
        "tcn",
        "rf",
        "xgb",
        "average",
        "fixed",
        "vote",
        "no_calibration",
        "average_no_twin",
        "no_twin",
        "no_xai",
    ]:
        vals = {j: v for j, v in r["vals"].items() if j != n}
        method = "average" if n == "average_no_twin" else n
        p, _, conf, b, _ = m.fusion.predict(vals, method, n != "no_calibration")
        pred = b if n.endswith("no_twin") else m.twin.assess(te, p, conf, b)[0]["final"]
        result["ablate_" + n] = evaluate(te.y, p, pred)
    simple = Pipeline(copy.deepcopy(m.c), m.seed, m.device).fit(ds, m.fusion.reference, raw=True)
    a = simple.predict(te)
    result["ablate_hybrid"] = evaluate(te.y, a["p"], a["audit"]["final"])


def robustness(m, te, result):
    rng = np.random.default_rng(m.seed)
    for level in [0.01, 0.05, 0.1]:
        for name in ["noise", "missing", "mask", "jitter", "drift", "shift"]:
            x = te.raw.copy()
            if name == "noise":
                x += rng.normal(0, level, x.shape)
            if name == "missing":
                x[rng.random(x.shape) < level] = np.nan
                x = pd.DataFrame(x).ffill().fillna(pd.Series(m.features.mu)).to_numpy()
            if name == "mask":
                ids = rng.choice(x.shape[1], max(1, round(level * x.shape[1])), replace=False)
                x[:, ids] = m.features.mu[ids]
            if name == "jitter":
                ids = (
                    np.flatnonzero(
                        (rng.random(len(x) - 1) < level) & (te.series[1:] == te.series[:-1])
                    )
                    + 1
                )
                x[ids] = x[ids - 1]
            if name == "drift":
                x += np.linspace(0, level, len(x))[:, None]
            if name == "shift":
                x += level
            a = m.predict(replace(te, raw=x))
            result[f"{name}_{level}"] = evaluate(te.y, a["p"], a["audit"]["final"])


def latency(m, te, args, out):
    from .explain import tree_values
    import shap, psutil

    trees = {n: shap.TreeExplainer(t) for n, t in m.trees.items()}
    sync = torch.cuda.synchronize if m.device == "cuda" else lambda: None
    rows = []
    warm, count, reps = (2, 10, 2) if args.quick else (100, min(10000, len(te)), 5)
    for rep in range(reps):
        for j in range(-warm, count):
            d = replace(te, starts=te.starts[[j % len(te)]], y=te.y[[j % len(te)]])
            sync()
            start = time.perf_counter()
            a = m.predict(d)
            sync()
            mid = time.perf_counter()
            if not args.no_xai:
                for t in trees.values():
                    tree_values(t, a["latent"]["h"], a["before"])
                np.argsort(-a["evidence"])
                np.argsort(-a["latent"]["attention"])
                sum(a["w"][0, b] * v[0, a["before"][0]] for b, v in enumerate(a["ps"].values()))
            end = time.perf_counter()
            if j >= 0:
                rows.append(
                    dict(
                        repeat=rep,
                        index=j,
                        prediction_ms=1000 * (mid - start),
                        xai_ms=1000 * (end - mid),
                        total_ms=1000 * (end - start),
                        rss=psutil.Process().memory_info().rss,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "latency.csv", index=False)


def extras(m, ds, r, result, args, out):
    if args.baselines:
        baselines(m, ds, result)
    if args.ablation:
        ablate(m, ds, r, result)
    if args.robustness:
        robustness(m, ds[2], result)
    if args.latency:
        latency(m, ds[2], args, out)
