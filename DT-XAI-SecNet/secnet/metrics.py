import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    average_precision_score,
    log_loss,
)
from .fusion import auc, ece


def evaluate(y, p, pred):
    k = p.shape[1]
    one = np.eye(k)[y]
    scores = dict(
        accuracy=accuracy_score(y, pred),
        roc_auc=auc(y, p),
        ece=ece(y, p),
        nll=log_loss(y, p, labels=np.arange(k)),
        brier=np.mean(((p - one) ** 2).sum(1)),
    )
    scores["pr_auc"] = np.mean(
        [
            average_precision_score(one[:, j], p[:, j])
            for j in range(1 if k == 2 else 0, k)
            if one[:, j].any()
        ]
        or [np.nan]
    )
    for avg in ["macro", "weighted"] + (["binary"] if k == 2 else []):
        a, b, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        scores.update({avg + "_f1": f})
        if avg == ("binary" if k == 2 else "macro"):
            scores.update(precision=a, recall=b, f1=f)
    scores["far"] = np.mean(pred[y == 0] > 0) if (y == 0).any() else np.nan
    return scores


def events(d, pred):
    rows = []
    for j in np.unique(d.series):
        idx = np.where(d.series == j)[0]
        a = np.diff(np.r_[0, d.truth[idx], 0])
        for begin, end in zip(idx[0] + np.where(a == 1)[0], idx[0] + np.where(a == -1)[0]):
            alerts = d.end[(d.end >= begin) & (d.end < end) & (pred > 0)]
            rows.append(
                dict(
                    start=d.times[begin],
                    series=j,
                    detected=bool(len(alerts)),
                    delay=d.times[alerts[0]] - d.times[begin] if len(alerts) else np.nan,
                )
            )
    return pd.DataFrame(rows, columns=["start", "series", "detected", "delay"])


def paired(y, before, after):
    neg = y == 0
    b = int(((before > 0) & (after == 0) & neg).sum())
    c = int(((after > 0) & (before == 0) & neg).sum())
    return dict(
        fp_corrected=b,
        fp_added=c,
        mcnemar_exact=stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0,
    )


def summary(df, out):
    rows = []
    tests = []
    for name, group in df.groupby("model"):
        v = group.f1.to_numpy()
        n = len(v)
        rows.append(
            dict(
                model=name,
                runs=n,
                f1_mean=v.mean(),
                sd=v.std(ddof=1) if n > 1 else np.nan,
                ci95_half=stats.t.ppf(0.975, n - 1) * stats.sem(v) if n > 1 else np.nan,
            )
        )
        if name not in ["lr", "svm", "rf", "xgb", "cnn", "bilstm", "tcn"] or n < 3:
            continue
        d = (
            (df[df.model == "full"].set_index("seed").f1 - group.set_index("seed").f1)
            .dropna()
            .to_numpy()
        )
        if len(d) != n:
            continue
        if np.ptp(d) > 0 and stats.shapiro(d).pvalue >= 0.05:
            stat, p = stats.ttest_rel(d, np.zeros(n))
            effect = d.mean() / d.std(ddof=1)
            method = "paired t, dz"
        else:
            nz = d[d != 0]
            r = stats.rankdata(abs(nz))
            stat = r[nz > 0].sum()
            effect = abs(stat - r.sum() / 2) / (0.5 * np.linalg.norm(r)) if len(r) else 0
            sums = np.array([0.0])
            for rank in r:
                sums = np.r_[sums, sums + rank]
            p = (abs(sums - r.sum() / 2) >= abs(stat - r.sum() / 2)).mean()
            method = "exact signed-rank, r"
        tests.append(
            dict(
                model=name,
                method=method,
                statistic=stat,
                p=p,
                effect=effect,
                delta=d.mean(),
                ci95_half=stats.t.ppf(0.975, n - 1) * stats.sem(d),
            )
        )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    if tests:
        a = pd.DataFrame(tests).sort_values("p")
        a["holm_p"] = np.minimum(
            1, np.maximum.accumulate(a.p.to_numpy() * np.arange(len(a), 0, -1))
        )
        a.to_csv(out / "paired.csv", index=False)


def consistency(base, seeds):
    from itertools import combinations

    top = []
    for seed in seeds:
        a = np.load(base / str(seed) / "evidence.npz")["attention"]
        k = int(np.ceil(a.shape[1] * 0.1))
        top.append(np.argsort(-a, axis=1)[:, :k])
    scores = []
    for i, j in combinations(range(len(top)), 2):
        overlap = (top[i][:, :, None] == top[j][:, None, :]).any(2).mean()
        scores.append(dict(seed_a=seeds[i], seed_b=seeds[j], top_decile_overlap=overlap))
    pd.DataFrame(scores).to_csv(base / "attention_consistency.csv", index=False)
