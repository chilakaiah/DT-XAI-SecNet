from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.prop_cycle": plt.cycler(
            color=["#106978", "#bd562a", "#614897", "#268861", "#ca8c22", "#5b7993"]
        ),
    }
)


def save(fig, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(str(path) + "." + ext, dpi=600, bbox_inches="tight")
    plt.close(fig)


def heat(data, x, y, path):
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * data.shape[1] + 2), max(3, 0.44 * len(data) + 1)))
    a = data.to_numpy()
    im = ax.imshow(a, cmap="GnBu", aspect="auto")
    for (i, j), v in np.ndenumerate(a):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:.3f}" if np.nanmax(a) <= 1 else str(int(v)),
                ha="center",
                va="center",
                color="white" if v > np.nanmin(a) + 0.6 * np.ptp(a[np.isfinite(a)]) else "black",
                fontsize=8,
            )
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(data)), data.index)
    ax.set(xlabel=x, ylabel=y)
    save(fig, path)


def bars(s, x, path):
    fig, ax = plt.subplots(figsize=(5, max(2, len(s) * 0.24 + 1)))
    s.sort_values().plot.barh(ax=ax, color="#126b7c")
    ax.set_xlabel(x)
    save(fig, path)


def plots(frame, history, table, c, out):
    folder = out / "figures"
    labels = c["labels"]
    y = frame.truth.to_numpy()
    pred = frame.final.to_numpy()
    heat(
        pd.DataFrame(
            confusion_matrix(y, pred, labels=range(len(labels))), index=labels, columns=labels
        ),
        "Predicted class",
        "True class",
        folder / "confusion",
    )
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for j, n in enumerate(labels):
        if j == 0 and len(labels) == 2:
            continue
        if len(np.unique(y == j)) < 2:
            continue
        p = frame["p_" + n]
        a, b, _ = roc_curve(y == j, p)
        axes[0].plot(a, b, label=n)
        b, a, _ = precision_recall_curve(y == j, p)
        axes[1].plot(a, b)
        b, a = calibration_curve(y == j, p, n_bins=10)
        axes[2].plot(a, b, "o-", markersize=3)
    for ax, (x, ylabel) in zip(
        axes,
        [
            ("False positive rate", "True positive rate"),
            ("Recall", "Precision"),
            ("Predicted probability", "Observed frequency"),
        ],
    ):
        ax.set(xlabel=x, ylabel=ylabel, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    for ax in [axes[0], axes[2]]:
        ax.plot([0, 1], [0, 1], "--", color=".65")
    if len(labels) > 2:
        axes[0].legend(loc="upper right", bbox_to_anchor=(1, -0.25), fontsize=7, ncol=2)
    save(fig, folder / "curves")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5))
    losses = pd.DataFrame(history)
    losses.index += 1
    losses.plot(ax=axes[0, 0])
    axes[0, 0].set(xlabel="Epoch", ylabel="Weighted loss")
    frame.filter(regex="^weight_").rename(columns=lambda j: j[7:]).plot.box(ax=axes[0, 1])
    axes[0, 1].set_ylabel("Fusion weight")
    axes[1, 0].plot(frame.deviation, lw=0.9)
    axes[1, 0].set(xlabel="Window index", ylabel="Weighted deviation")
    axes[1, 1].plot(frame.risk, lw=0.9)
    axes[1, 1].set(xlabel="Window index", ylabel="Threat risk", ylim=(0, 1))
    save(fig, folder / "training_fusion_twin")
    scores = table.set_index("model")
    bars(
        scores.loc[["before_twin", "full"], "far"] * 100,
        "False alarm rate (%)",
        folder / "false_alarms",
    )
    bars(scores.f1 * 100, "F1 (%)", folder / "performance")
    if (out / "evidence.npz").exists():
        att = np.load(out / "evidence.npz")["attention"][:40]
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.colorbar(ax.imshow(att, aspect="auto", cmap="viridis"), label="Attention weight")
        ax.set(xlabel="Time step", ylabel="Window index")
        save(fig, folder / "attention")
    if (out / "local.csv").exists():
        a = pd.read_csv(out / "local.csv")
        for j in ["shap", "lime"]:
            bars(
                a[j].abs().groupby(a.channel).mean().nlargest(15),
                "Mean absolute " + j.upper() + " contribution",
                folder / j,
            )
    if (out / "latency.csv").exists():
        a = pd.read_csv(out / "latency.csv")
        bars(a[["prediction_ms", "xai_ms", "total_ms"]].mean(), "Latency (ms)", folder / "latency")


def intervals(out):
    path = out / "paired.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.errorbar(data.delta * 100, data.model, xerr=data.ci95_half * 100, fmt="o", capsize=3)
    ax.axvline(0, color=".6", ls="--")
    ax.set_xlabel("Paired F1 difference (percentage points)")
    save(fig, out / "paired_ci")
