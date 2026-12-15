from pathlib import Path
import time, json, joblib, torch, os, psutil
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from .data import config, prepare, Features, batches
from .models import seed_all, fit_net, fit_tree, infer, scores
from .fusion import Fusion
from .twin import Twin
from .metrics import evaluate, events, paired


def write(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        return str(x)

    path.write_text(json.dumps(obj, default=convert, indent=2))


def setup(name, args, unlabelled=False, time_only=False):
    c = config(name)
    c["mode"] = "benchmark" if args.data else "synthetic"
    if args.quick:
        c["training"].update(epochs=3, trees=16, filters=12, hidden=16, channels=16, blocks=3)
    if args.epochs:
        c["training"]["epochs"] = args.epochs
    c["task"] = args.task
    ds = prepare(c, args.data, args.task, unlabelled, time_only)
    c["labels"] = ["Normal", "Attack"] if args.task == "binary" else c["classes"]
    if args.task == "shared":
        if name == "edge":
            raise ValueError("Edge supports only binary transfer")
        # Ambiguous categories require an explicit study mapping.
        if name != "swat":
            import yaml

            if args.data:
                schema = Path(args.data) / name / "schema.yaml"
                mapping = yaml.safe_load(schema.read_text())["shared"]
            else:
                mapping = [0, 2, 1, 2, 3] if name == "wadi" else [0, 1, 2, 2, 3]
            for d in ds:
                if min(d.y) >= 0:
                    d.y = np.array(mapping)[d.y]
        c["labels"] = ["Normal", "Sensor", "Actuator", "Combined"]
    return c, ds


class Pipeline:
    def __init__(self, c, seed, device):
        self.c = c
        self.seed = seed
        self.device = device

    def encode(self, d):
        return self.scale.transform(self.features.transform(d)).astype("f")

    def fit(self, ds, reference=False, mode="both", raw=False, tune=None):
        seed_all(self.seed)
        tr, va = ds[:2]
        c = self.c
        k = len(c["labels"])
        self.features = Features(tr, c, raw)
        self.scale = StandardScaler()
        z = [self.scale.fit_transform(self.features.transform(tr)), self.encode(va)]
        if tune:
            from .experiments import tune_neural

            tune_neural(ds, z, c, k, self.device, tune, self.seed)
        self.net, self.history = fit_net(ds, z, c, k, self.device, mode)
        h = infer(self.net, tr, z[0])["h"]
        if tune:
            from .experiments import tune_trees

            tune_trees(h, tr.y, infer(self.net, va, z[1])["h"], va.y, c, tune, self.seed)
        self.trees = {n: fit_tree(n, h, tr.y, c["training"], self.seed) for n in ["rf", "xgb"]}
        self.fusion = Fusion(c, reference).fit(scores(infer(self.net, va, z[1]), self.trees), va.y)
        self.twin = Twin(c).fit(tr, va)
        return self

    def predict(self, d):
        latent = infer(self.net, d, self.encode(d))
        vals = scores(latent, self.trees)
        p, w, conf, before, ps = self.fusion.predict(vals)
        audit, evidence = self.twin.assess(d, p, conf, before)
        return dict(
            p=p,
            w=w,
            confidence=conf,
            before=before,
            ps=ps,
            latent=latent,
            vals=vals,
            audit=audit,
            evidence=evidence,
        )

    def save(self, path):
        dev = self.device
        self.net.cpu()
        self.device = "cpu"
        joblib.dump(self, path, compress=3)
        self.net.to(dev)
        self.device = dev


def run(c, ds, args, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    tr, va, te = ds
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    import threading

    done = threading.Event()
    rss = []

    def sample():
        process = psutil.Process()
        while not done.is_set():
            rss.append(process.memory_info().rss)
            done.wait(0.1)

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    start = time.perf_counter()
    model = Pipeline(c, seed, args.device).fit(ds, args.reference, tune=out if args.tune else None)
    train_time = time.perf_counter() - start
    model.save(out / "pipeline.joblib")
    pd.DataFrame(model.history).to_csv(out / "loss.csv", index=False)
    start = time.perf_counter()
    r = model.predict(te)
    elapsed = time.perf_counter() - start
    y = te.y
    p = r["p"]
    pred = r["audit"]["final"]
    b = r["before"]
    result = {"full": evaluate(y, p, pred), "before_twin": evaluate(y, p, b)}
    for n, a in r["ps"].items():
        result["branch_" + n] = evaluate(y, a, a.argmax(1))
    ev = events(te, pred)
    ev.to_csv(out / "events.csv", index=False)
    write(
        out / "config.json",
        dict(
            config=c,
            seed=seed,
            reference=args.reference,
            device=args.device,
            counts=[np.bincount(d.y, minlength=len(c["labels"])) for d in ds],
            reliability=model.fusion.rel,
            gamma=model.fusion.gamma,
            threshold=model.fusion.threshold,
            temperatures={n: model.fusion.maps[n] for n in ["cb", "tcn"]},
            normal_p99=model.twin.limit,
            plausibility_cutoff=model.twin.plausible,
        ),
    )
    done.set()
    watcher.join()
    write(
        out / "audit.json",
        dict(
            peak_fit_predict_rss_bytes=max(rss or [0]),
            **paired(y, b, pred),
            missed=int(ev.delay.isna().sum()),
            mttd_seconds=ev.delay.mean() if ev.delay.notna().any() else None,
            training_s=train_time,
            batch_predict_s=elapsed,
            windows_per_s=len(te) / elapsed,
            parameters=sum(a.numel() for a in model.net.parameters()),
            bytes=(out / "pipeline.joblib").stat().st_size,
            rss_bytes=psutil.Process().memory_info().rss,
            gpu_peak_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
        ),
    )
    frame = pd.DataFrame(
        dict(
            time=te.times[te.end],
            series=te.series[te.end],
            truth=y,
            before=b,
            confidence=r["confidence"],
            **r["audit"]
        )
    )
    for j, n in enumerate(c["labels"]):
        frame["p_" + n] = p[:, j]
    for j, n in enumerate(r["ps"]):
        frame["weight_" + n] = r["w"][:, j]
    frame.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(
        classification_report(
            y,
            pred,
            labels=np.arange(len(c["labels"])),
            target_names=c["labels"],
            zero_division=0,
            output_dict=True,
        )
    ).T.to_csv(out / "classes.csv")
    from .explain import online, explain

    if not args.no_xai:
        start = time.perf_counter()
        online(model, r, out)
        write(
            out / "online_timing.json",
            dict(seconds_including_json=time.perf_counter() - start, windows=len(te)),
        )
        if args.explain or args.alerts:
            start = time.perf_counter()
            explain(model, ds, r, args, out)
            write(
                out / "local_timing.json",
                dict(seconds=time.perf_counter() - start, repeats=args.repeats),
            )
    from .experiments import extras

    extras(model, ds, r, result, args, out)
    table = pd.DataFrame(result).T.rename_axis("model").reset_index()
    table["seed"] = seed
    table.to_csv(out / "metrics.csv", index=False)
    if not args.no_plots:
        from .plots import plots

        plots(frame, model.history, table, c, out)
    print(out, "F1", round(result["full"]["f1"], 4), flush=True)
    return table, model
