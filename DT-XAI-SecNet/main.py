import argparse, os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path
import pandas as pd, torch
from secnet.pipeline import setup, run
from secnet.metrics import summary


def main():
    a = argparse.ArgumentParser(description="Offline DT-XAI-SecNet evaluation")
    a.add_argument("--dataset", choices=["swat", "wadi", "hai", "edge", "all"], default="swat")
    a.add_argument("--task", choices=["binary", "multi", "shared"], default="binary")
    a.add_argument(
        "--data",
        type=Path,
        help="Local parent folder of dataset folders. Omit for synthetic observations.",
    )
    a.add_argument("--out", type=Path, default=Path("results"))
    a.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    a.add_argument("--seed", type=int, default=42)
    for option in [
        "quick",
        "all-seeds",
        "reference",
        "baselines",
        "ablation",
        "robustness",
        "no-xai",
        "no-plots",
        "tune",
        "alerts",
        "latency",
    ]:
        a.add_argument("--" + option, action="store_true")
    a.add_argument("--epochs", type=int)
    a.add_argument("--explain", type=int, default=0, help="Number of balanced local explanations")
    a.add_argument("--repeats", type=int, default=1)
    args = a.parse_args()
    if args.epochs is not None and args.epochs < 1 or args.repeats < 1 or args.explain < 0:
        a.error("Invalid count")
    if args.no_xai and (args.explain or args.alerts):
        a.error("Remove --no-xai to generate explanations")
    if args.task == "shared" and args.dataset in ("edge", "all"):
        a.error("Select one process domain")
    torch.set_num_threads(2)
    for name in (["swat", "wadi", "hai", "edge"] if args.dataset == "all" else [args.dataset]):
        c, ds = setup(name, args)
        base = args.out / c["mode"] / name / args.task
        if (
            any(
                (base / str(i) / "config.json").exists()
                for i in (c["seeds"] if args.all_seeds else [args.seed])
            )
            or (base / "runs.csv").exists()
        ):
            from datetime import datetime

            base = base / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        rows = []
        for seed in (c["seeds"] if args.all_seeds else [args.seed]):
            from copy import deepcopy

            table, model = run(deepcopy(c), ds, args, seed, base / str(seed))
            rows.append(table)
        df = pd.concat(rows)
        df.to_csv(base / "runs.csv", index=False)
        summary(df, base)
        if args.all_seeds and not args.no_xai:
            from secnet.metrics import consistency

            consistency(base, c["seeds"])
        if args.all_seeds and args.baselines and not args.no_plots:
            from secnet.plots import intervals

            intervals(base)


if __name__ == "__main__":
    main()
