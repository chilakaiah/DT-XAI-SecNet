"""Stride-anchored expected states and audit-only threat recommendations."""

import numpy as np
from sklearn.linear_model import Ridge
from .data import batches


class Twin:
    def __init__(self, c):
        self.c = c
        self.edge = c["name"] == "edge"
        self.weights = np.array(c["criticality"], float)
        self.weights /= self.weights.sum()
        self.lag, self.alpha = c["arx"]

    def design(self, x, g):
        return np.c_[
            x[:, -self.lag - 1 : -1, g].reshape(len(x), -1),
            x[:, -1, [j for j in self.c["controls"] if j not in g]],
        ]

    def state(self, x):
        return x.mean(1) if self.edge else x[:, -1]

    def fit(self, tr, va, adapt=False):
        def normal(d):
            if adapt:
                return np.arange(len(d))
            n = np.r_[0, d.truth.cumsum()]
            return np.where(n[d.starts + d.w] == n[d.starts])[0]

        ids = normal(tr)
        v = normal(va)
        if not len(ids) or not len(v):
            raise ValueError("Need clean train and validation windows for twin")
        self.models = []
        # Accumulate sufficient statistics for ridge with an unpenalized intercept.
        if not self.edge:
            for g in self.c["groups"]:
                gram = rhs = 0
                for sl in batches(len(ids)):
                    x = tr.x(ids[sl])
                    a = np.c_[self.design(x, g), np.ones(len(x))]
                    gram += a.T @ a
                    rhs += a.T @ x[:, -1, g]
                gram.flat[:: len(gram) + 1] += self.alpha
                gram[-1, -1] -= self.alpha
                self.models.append((g, np.linalg.solve(gram, rhs)))
        states = np.concatenate([self.state(tr.x(ids[sl])) for sl in batches(len(ids))])
        self.center = states.mean(0)
        self.spread = states.std(0).clip(1e-4)
        self.bounds = np.quantile(states, [0.001, 0.999], axis=0)
        self.pairs = []
        for p, q in self.c["links"]:

            def diff(x):
                return x[:, -1, [p, q]] - x[:, -2, [p, q]]

            a = np.concatenate([diff(tr.x(ids[sl])) for sl in batches(len(ids))])
            model = Ridge(alpha=self.alpha).fit(a[:, 1:], a[:, 0])
            self.pairs.append((p, q, model, max(1e-4, (a[:, 0] - model.predict(a[:, 1:])).std())))
        self.transitions = {}
        for j in self.c["controls"]:
            a = tr.raw[tr.end[ids] - 1, j]
            b = tr.raw[tr.end[ids], j]
            self.transitions[j] = set(zip(a, b))
        res = np.concatenate([self.residual(va.x(v[sl])) for sl in batches(len(v))])
        self.sd = res.std(0).clip(1e-4)
        delta = abs(res / self.sd) @ self.weights
        self.limit = np.quantile(delta, 0.99)
        self.plausible = np.median(
            np.concatenate([self.observe(va.x(v[sl]))[1] for sl in batches(len(v))])
        )
        return self

    def residual(self, x):
        expected = np.broadcast_to(self.center, (len(x), len(self.center))).copy()
        for g, coef in self.models:
            expected[:, g] = np.c_[self.design(x, g), np.ones(len(x))] @ coef
        return self.state(x) - expected

    def observe(self, x):
        state = self.state(x)
        evidence = abs(self.residual(x) / self.sd) * self.weights
        delta = evidence.sum(1)
        consistency = []
        for p, q, m, sd in self.pairs:
            a = x[:, -1, [p, q]] - x[:, -2, [p, q]]
            consistency.append(np.exp(-abs(a[:, 0] - m.predict(a[:, 1:])) / sd))
        chi = np.mean(consistency, 0) if consistency else np.ones(len(x))
        net = self.c["network"] or (list(range(len(self.center))) if self.edge else [])
        traffic = (
            np.exp(-abs((state[:, net] - self.center[net]) / self.spread[net]).mean(1))
            if net
            else np.ones(len(x))
        )
        checks = [((state >= self.bounds[0]) & (state <= self.bounds[1])).mean(1)]
        for j, allowed in self.transitions.items():
            checks.append(np.array([pair in allowed for pair in zip(x[:, -2, j], x[:, -1, j])]))
        for rule in self.c["rules"]:
            # Bounds on a named linear balance or an interlock in normalized units.
            value = sum(x[:, -1, self.c["columns"].index(n)] * k for n, k in rule["terms"].items())
            checks.append((value >= rule["min"]) & (value <= rule["max"]))
        eta = np.array([0.45, 0, 0.4, 0.15] if self.edge else [0.35, 0.30, 0.20, 0.15])
        if not net:
            eta[2] = 0
        if not consistency:
            eta[1] = 0
        plaus = (eta / eta.sum()) @ np.stack([np.exp(-delta), chi, traffic, np.mean(checks, 0)])
        return delta, plaus, evidence / (delta[:, None] + 1e-12)

    def assess(self, d, p, confidence, pred):
        delta, plaus, evidence = [
            np.concatenate(a) for a in zip(*(self.observe(d.x(sl)) for sl in batches(len(d))))
        ]
        risk = np.array(self.c["risk"]["weights"]) @ np.stack(
            [1 - p[:, 0], delta / (1 + delta), 1 - plaus, 1 - confidence]
        )
        levels = np.digitize(risk, self.c["risk"]["levels"])
        f = self.c["fusion"]
        route = np.where(
            confidence >= f["high"],
            "confirmed",
            np.where(confidence >= f["low"], "verify", "defer"),
        )
        final = pred.copy()
        final[(route == "verify") & (delta < self.limit) & (plaus >= self.plausible)] = 0
        action = np.array(["Monitor", "Verify context", "Analyst alert", "Immediate review"])[
            levels
        ].astype("U30")
        action[route == "defer"] = "Expert review"
        return (
            dict(
                final=final,
                route=route,
                risk=risk,
                level=np.array(["Low", "Moderate", "High", "Critical"])[levels],
                action=action,
                deviation=delta,
                plausibility=plaus,
            ),
            evidence,
        )
