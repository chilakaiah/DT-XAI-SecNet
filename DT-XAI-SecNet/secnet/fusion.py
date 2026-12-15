import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score


def auc(y, p):
    vals = [roc_auc_score(y == j, col) for j, col in enumerate(p.T) if 0 < (y == j).sum() < len(y)]
    return np.mean(vals) if vals else np.nan


def ece(y, p):
    conf = p.max(1)
    bins = np.minimum((conf * 15).astype(int), 14)
    return abs(np.bincount(bins, weights=(p.argmax(1) == y) - conf)).sum() / len(y)


def prob(x):
    return softmax(x.astype(float), axis=1)


def fuse(ps, rel, gamma, method="adaptive"):
    p = np.stack(list(ps.values()), 1)
    r = np.array([rel[n] for n in ps])
    entropy = -(p * np.log(p.clip(1e-12))).sum(2) / np.log(p.shape[2])
    weights = softmax(gamma * r * (1 - entropy), axis=1)
    if method == "fixed":
        weights[:] = r / r.sum()
    if method in ["average", "vote"]:
        weights[:] = 1 / p.shape[1]
    if method == "vote":
        p = np.eye(p.shape[-1])[p.argmax(2)]
    return (p * weights[:, :, None]).sum(1), weights


class Fusion:
    def __init__(self, c, reference=False):
        self.c = c
        self.reference = reference
        self.maps = {}
        self.rel = {}

    def fit(self, vals, y):
        c = self.c
        for name, x in vals.items():
            if name in ("cb", "tcn"):
                loss = lambda t: np.mean(((prob(x / t) - np.eye(x.shape[1])[y]) ** 2).sum(1))
                self.maps[name] = (
                    c["temperatures"][int(name == "tcn")]
                    if self.reference
                    else float(minimize_scalar(loss, bounds=(0.2, 8), method="bounded").x)
                )
            else:
                self.maps[name] = []
                for j, col in enumerate(prob(x).T):
                    binary = (y == j).astype(int)
                    if len(np.unique(binary)) < 2:
                        cal = None
                    elif name == "rf":
                        cal = IsotonicRegression(out_of_bounds="clip").fit(col, binary)
                    else:
                        cal = LogisticRegression().fit(col[:, None], binary)
                    self.maps[name].append(cal)
        ps = self.apply(vals)
        for name, p in ps.items():
            a = auc(y, p)
            r = np.dot(
                c["fusion"]["reliability"],
                [
                    f1_score(y, p.argmax(1), average="macro", zero_division=0),
                    a if np.isfinite(a) else 0.5,
                    1 - ece(y, p),
                ],
            )
            self.rel[name] = float(
                c["reliability"][["rf", "xgb", "cb", "tcn"].index(name)] if self.reference else r
            )
        self.gamma = c["gamma"]
        self.threshold = c["threshold"]
        if not self.reference:
            best = -1
            for g in dict.fromkeys([self.gamma, 1, 2, 3, 4, 5, 6]):
                p, _ = fuse(ps, self.rel, g)
                for t in (
                    [c["threshold"]] + list(np.arange(0.25, 0.76, 0.025))
                    if p.shape[1] == 2
                    else [0.5]
                ):
                    score = f1_score(y, self.decide(p, t), average="macro", zero_division=0)
                    if score > best:
                        best = score
                        self.gamma = g
                        self.threshold = float(t)
        return self

    def apply(self, vals, calibrate=True):
        ps = {}
        for n, x in vals.items():
            if not calibrate:
                ps[n] = prob(x)
                continue
            if n in ("cb", "tcn"):
                ps[n] = prob(x / self.maps[n])
                continue
            p = prob(x)
            for j, cal in enumerate(self.maps[n]):
                if cal is not None:
                    p[:, j] = (
                        cal.predict(p[:, j])
                        if n == "rf"
                        else cal.predict_proba(p[:, j, None])[:, 1]
                    )
            p = p.clip(1e-10)
            ps[n] = p / p.sum(1, keepdims=True)
        return ps

    def predict(self, vals, method="adaptive", calibrate=True):
        ps = self.apply(vals, calibrate)
        p, w = fuse(ps, self.rel, self.gamma, method)
        a, b = np.sort(p, axis=1)[:, -2:].T
        conf = np.dot(self.c["fusion"]["confidence"], [b, b - a])
        return p, w, conf, self.decide(p, self.threshold), ps

    def decide(self, p, t):
        return (p[:, 1] >= t).astype(int) if p.shape[1] == 2 else p.argmax(1)
