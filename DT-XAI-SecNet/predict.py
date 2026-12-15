"""Score ordered feature rows from a trusted saved pipeline, without labels."""

import argparse
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch
from secnet.data import Windows
from secnet.explain import online


def score(path, csv, out):
    torch.set_num_threads(2)
    m = joblib.load(path)
    f = pd.read_csv(csv)
    c = m.c
    p = c["preprocessing"]
    time = pd.to_datetime(f.pop("time"), utc=True, format="mixed")
    if not time.is_monotonic_increasing or time.isna().any():
        raise ValueError("Supply ordered ISO timestamps.")
    if c["name"] != "edge" and not time.diff().dt.total_seconds().iloc[1:].eq(1).all():
        raise ValueError("Supply one contiguous process stream at 1 Hz")
    names = c["columns"]
    cat = p["categorical"]
    f = pd.get_dummies(f, columns=cat, dtype=float)
    for j in names:
        if j not in f and any(j.startswith(k + "_") for k in cat):
            f[j] = 0
    a = f[names].replace([np.inf, -np.inf], np.nan).ffill().fillna(p["median"])
    x = (a.to_numpy(float) * np.array(p["scale"]) + np.array(p["offset"])).astype("f")
    pos = np.arange(0, len(x) - c["window"] + 1, c["stride"])
    if len(pos) == 0:
        raise ValueError("Input shorter than one window")
    d = Windows(
        x,
        pos,
        c["window"],
        np.full(len(pos), -1),
        time.dt.as_unit("ns").astype("int64").to_numpy() / 1e9,
        np.full(len(x), -1),
        np.zeros(len(x), int),
    )
    r = m.predict(d)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        dict(
            time=time.iloc[d.end].to_numpy(),
            confidence=r["confidence"],
            before=r["before"],
            **r["audit"]
        )
    ).to_csv(out / "scores.csv", index=False)
    online(m, r, out)
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("checkpoint")
    a.add_argument("csv")
    a.add_argument("--out", type=Path, default=Path("scored"))
    v = a.parse_args()
    score(v.checkpoint, v.csv, v.out)
