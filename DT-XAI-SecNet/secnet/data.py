"""File adapters, leakage checks, lazy windows and Eq. 20–32."""

from dataclasses import dataclass
from pathlib import Path
import re, yaml
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def config(name):
    settings = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/settings.yaml").read_text()
    )
    return dict(
        name=name,
        **settings[name],
        **{k: settings[k] for k in ["training", "fusion", "risk", "seeds"]},
    )


def synthetic(c):
    # Every partition contains several complete cycles of all classes.
    rng = np.random.default_rng(1234)
    w = c["window"]
    k = len(c["classes"])
    labels = np.repeat(np.tile(np.arange(k), 12), 2 * w)
    labels.reshape(-1, 2 * w)[:, :w] = 0
    t = np.arange(len(labels))
    u = (np.sin(t / (w * 0.75)) > 0).astype(float)
    x = np.stack([np.sin(t / w + i) + 0.25 * u for i in range(6)], 1) + rng.normal(
        0, 0.05, (len(t), 6)
    )
    idx = np.flatnonzero(labels)
    x[idx, (labels[idx] - 1) % 6] += 2.5 + labels[idx] // 6
    f = pd.DataFrame(x, columns=list("abcdef"))
    f["mode"] = u
    f["time"] = pd.date_range("2020-01-01", periods=len(t), freq="s")
    f["class"] = labels
    f["binary"] = (labels > 0).astype(int)
    return [f], dict(
        controls=["mode"],
        links=[] if c["name"] == "edge" else [["a", "mode"], ["b", "mode"]],
        network=["a", "b"] if c["name"] == "edge" else [],
        criticality={"a": 3, "b": 2},
    )


def key(s):
    return re.sub("[^a-z0-9]", "", str(s).lower())


def load(root, c, task):
    root = Path(root) / c["name"]
    spec = (
        yaml.safe_load((root / "schema.yaml").read_text()) or {}
        if (root / "schema.yaml").exists()
        else {}
    )
    files = spec.get("files") or [
        p.name
        for p in sorted(root.glob("*"))
        if p.suffix.lower() in (".csv", ".xlsx") and p.name != "events.csv"
    ]
    if not files:
        raise FileNotFoundError(f"No files in {root}. See docs/data.md")
    frames = []
    for entry in files:
        s = entry if isinstance(entry, dict) else dict(path=entry)
        path = root / s["path"]
        opts = dict(header=s.get("header", 0))
        if path.suffix.lower() == ".xlsx":
            f = pd.read_excel(path, **opts)
        else:
            f = pd.read_csv(
                path, sep=s.get("sep", ","), decimal=s.get("decimal", "."), low_memory=False, **opts
            )
        f.columns = f.columns.str.strip()
        if f.columns.duplicated().any():
            raise ValueError("Duplicate feature names")
        cols = {key(i): i for i in f}

        def find(field, names):
            return s.get(field, spec.get(field)) or next(
                (cols[key(n)] for n in names if key(n) in cols), None
            )

        time = find(
            "timestamp", ["timestamp", "frame.time_epoch", "frame.time", "time", "datetime"]
        )
        date = find("date", ["date"])
        if time is None:
            raise ValueError("A real timestamp is required for " + str(path))
        raw = f[time] if not date else f[date].astype(str) + " " + f[time].astype(str)
        unit = s.get("unit", spec.get("unit"))
        if unit is None and pd.api.types.is_numeric_dtype(raw):
            unit = "s"
        ts = pd.to_datetime(
            raw,
            utc=True,
            **(
                {"unit": unit}
                if unit
                else {
                    "format": s.get("format", spec.get("format", "mixed")),
                    "dayfirst": spec.get("dayfirst", False),
                }
            ),
        )
        b = find(
            "binary",
            [
                "Normal/Attack",
                "Attack LABLE (1:No Attack, -1:Attack)",
                "attack",
                "attack_label",
                "label",
                "binary",
            ],
        )
        m = find("category", ["attack_type", "class", "category"])
        lookup = {key(v): i for i, v in enumerate(c["classes"])}
        lookup.update({str(i): i for i in range(len(c["classes"]))})
        lookup.update({key(a): int(v) for a, v in spec.get("aliases", {}).items()})
        cls = f[m].map(lambda v: lookup.get(key(v), -1)).to_numpy() if m else np.full(len(f), -1)
        if s.get("normal"):
            y = np.zeros(len(f), int)
        elif b:
            v = f[b].astype(str).str.strip().str.lower().str.replace(" ", "", regex=False)
            signed = s.get(
                "signed",
                spec.get(
                    "signed",
                    c["name"] == "wadi"
                    and (bool(v.isin(["-1", "-1.0"]).any()) or "noattack" in key(b)),
                ),
            )
            y = v.map(
                {
                    "normal": 0,
                    "attack": 1,
                    "0": 0,
                    "0.0": 0,
                    "1": int(not signed),
                    "1.0": int(not signed),
                    "-1": 1,
                    "-1.0": 1,
                    "false": 0,
                    "true": 1,
                }
            )
            if y.isna().any():
                raise ValueError(f"Unrecognized labels in {path}")
            y = y.to_numpy(int)
        elif m and min(cls) >= 0:
            y = (cls > 0).astype(int)
        elif "events" in s:
            y = np.zeros(len(f), int)
        else:
            raise ValueError(f"Missing labels for {path}. Declare normal files explicitly.")
        if "events" in s:
            for r in pd.read_csv(root / s["events"]).itertuples(index=False, name=None):
                start, end, category = r
                mask = ts.between(
                    pd.to_datetime(start, utc=True), pd.to_datetime(end, utc=True)
                ).to_numpy()
                y[mask] = 1
                cls[mask] = lookup[key(category)]
        cls[y == 0] = 0
        if task != "binary" and np.any((y == 1) & ((cls <= 0) | (cls >= len(c["classes"])))):
            raise ValueError("Provide attack class aliases or events in schema.yaml")
        excluded = (
            [time, date, b, m]
            + spec.get("drop", [])
            + [
                j
                for j in f
                if key(j).startswith(("attack", "label", "unnamed"))
                or key(j) in ("row", "index", "id", "normalattack")
            ]
        )
        features = spec.get("features") or [i for i in f if i not in excluded]
        if set(features) & set(excluded):
            raise ValueError("Label, time or excluded column in feature list")
        z = f[features].copy()
        z["time"] = ts
        z["binary"] = y
        z["class"] = cls
        if ts.isna().any():
            raise ValueError("Missing timestamp")
        z = z.sort_values("time", kind="stable").drop_duplicates()
        if c["name"] != "edge":
            z = z.drop_duplicates("time", keep="last")
        frames.append(z.reset_index(drop=True))
    if c["name"] in ["hai", "edge"]:
        frames = [
            pd.concat(frames)
            .sort_values("time", kind="stable")
            .drop_duplicates()
            .reset_index(drop=True)
        ]
    return frames, spec


def split(f, w, whole):
    y = f.binary.to_numpy()
    n = len(f)
    borders = []
    for ratio in [0.70, 0.85]:
        i = int(n * ratio)
        if whole:
            while 0 < i < n and y[i - 1] and y[i]:
                i += 1
        borders.append(i)
    a, b = borders
    return [f.iloc[: max(0, a - w)], f.iloc[a : max(a, b - w)], f.iloc[b:]]


@dataclass
class Windows:
    raw: np.ndarray
    starts: np.ndarray
    w: int
    y: np.ndarray
    times: np.ndarray
    truth: np.ndarray
    series: np.ndarray

    def __len__(self):
        return len(self.y)

    def x(self, idx):
        return self.raw[self.starts[idx][..., None] + np.arange(self.w)]

    @property
    def end(self):
        return self.starts + self.w - 1


def prepare(c, root=None, task="binary", unlabelled=False, time_only=False):
    frames, s = load(root, c, task) if root else synthetic(c)
    w = c["window"]
    step = c["stride"]
    parts = list(
        zip(
            *(
                split(f, w, c["name"] in ["swat", "wadi"] and not unlabelled and not time_only)
                for f in frames
            )
        )
    )

    def clean(f):
        a = f.drop(columns=["time", "class", "binary"]).replace([np.inf, -np.inf], np.nan)
        cat = s.get("categorical", [])
        for j in a:
            if j not in cat and not pd.api.types.is_numeric_dtype(a[j]):
                a[j] = pd.to_numeric(
                    a[j].astype(str).str.replace(",", ".", regex=False), errors="coerce"
                )
        return pd.get_dummies(a, columns=cat, dtype=float).ffill()

    tr = pd.concat([clean(f) for f in parts[0]])
    tr = tr.loc[:, (tr.isna().mean() <= s.get("max_missing", 0.5)) & (tr.nunique() > 1)]
    if tr.empty:
        raise ValueError("No usable training features")
    median = tr.median()
    scaler = MinMaxScaler().fit(tr.fillna(median))
    names = list(tr)
    c["columns"] = names
    for field in ["controls", "network"]:
        c[field] = [names.index(v) for v in s.get(field, [])]
    c["links"] = [(names.index(p), names.index(q)) for p, q in s.get("links", [])]
    c["groups"] = [
        [names.index(v) for v in g]
        for g in s.get(
            "groups",
            [
                g
                for g in [
                    [v for v in names if v not in s.get("controls", [])],
                    s.get("controls", []),
                ]
                if g
            ],
        )
    ]
    if sorted(j for g in c["groups"] for j in g) != list(range(len(names))):
        raise ValueError("Groups must partition all retained columns once")
    c["criticality"] = [s.get("criticality", {}).get(v, 1) for v in names]
    if any(v <= 0 for v in c["criticality"]):
        raise ValueError("Criticality must be positive")
    c["rules"] = s.get("rules", [])
    c["preprocessing"] = dict(
        median=median.to_dict(),
        scale=scaler.scale_.tolist(),
        offset=scaler.min_.tolist(),
        categorical=s.get("categorical", []),
    )
    out = []
    for part, files in enumerate(parts):
        raw = []
        labels = []
        times = []
        ids = []
        starts = []
        offset = 0
        for i, f in enumerate(files):
            if not len(f):
                continue
            z = clean(f).reindex(columns=names)
            for j in names:
                if any(j.startswith(k + "_") for k in s.get("categorical", [])):
                    z[j] = z[j].fillna(0)
            raw.append(scaler.transform(z.fillna(median)).astype("f"))
            labels.append(f.binary.to_numpy())
            times.append(f.time.dt.as_unit("ns").astype("int64").to_numpy() / 1e9)
            ids.append(np.full(len(f), i))
            pos = np.arange(0, len(f) - w + 1, step)
            if c["name"] != "edge":
                gaps = np.cumsum(f.time.diff().dt.total_seconds().fillna(1).ne(1).to_numpy())
                pos = pos[gaps[pos + w - 1] == gaps[pos]]
            starts.append(offset + pos)
            offset += len(f)
        if not starts or not sum(map(len, starts)):
            raise ValueError(
                f"No windows in partition {part}. Check timestamps, file lengths and guard gaps."
            )
        pos = np.concatenate(starts)
        truth = np.concatenate(labels)
        count = np.r_[0, truth.cumsum()]
        y = (count[pos + w] - count[pos] >= w * c["rho"]).astype(int)
        if task != "binary" and not (unlabelled and part < 2):
            cls = np.concatenate([f["class"].to_numpy() for f in files])
            for i in np.flatnonzero(y):
                row = cls[pos[i] : pos[i] + w]
                row = row[row > 0]
                freq = np.bincount(row)
                y[i] = row[::-1][freq[row[::-1]].argmax()]
        if unlabelled and part < 2:
            y.fill(-1)
            truth.fill(-1)
        out.append(
            Windows(
                np.concatenate(raw), pos, w, y, np.concatenate(times), truth, np.concatenate(ids)
            )
        )
    return out


def batches(n, size=256):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


class Features:
    def __init__(self, d, c, raw=False):
        self.c = c
        self.raw = raw
        normal = d.raw if np.all(d.truth < 0) else d.raw[d.truth == 0]
        if not len(normal):
            raise ValueError("Training requires normal observations")
        self.mu = normal.mean(0)
        self.sd = normal.std(0).clip(1e-5)

    def __call__(self, x):
        mu = x.mean(1)
        sd = x.std(1, ddof=1)
        if self.raw:
            return x[:, -1]
        vals = [
            x[:, -1],
            mu,
            sd,
            x.min(1),
            x.max(1),
            np.median(x, 1),
            np.ptp(np.quantile(x, [0.25, 0.75], axis=1), axis=0),
            (x * x).mean(1),
        ]
        centered = x - mu[:, None]
        std = centered / (x.std(1)[:, None] + 1e-7)
        vals.extend(
            [
                (std**3).mean(1),
                (std**4).mean(1) - 3,
                abs(np.diff(x, axis=1)).mean(1),
                abs(mu - self.mu) / self.sd,
            ]
        )
        for h in (1, 5, 10):
            if h < x.shape[1]:
                vals.extend(
                    [
                        x[:, -1] - x[:, -1 - h],
                        (centered[:, h:] * centered[:, :-h]).sum(1) / ((centered**2).sum(1) + 1e-8),
                    ]
                )
        for p, q in self.c["links"]:
            vals.append((std[:, :, p] * std[:, :, q]).mean(1, keepdims=True))
        for field in ("network", "controls"):
            ids = self.c[field]
            if ids:
                a = x[:, :, ids]
                vals.extend([a.sum(1), a.mean(1), (np.diff(a, axis=1) != 0).sum(1)])
        return np.concatenate(vals, 1).astype("f")

    def transform(self, d):
        return np.concatenate([self(d.x(i)) for i in batches(len(d))])
