from types import SimpleNamespace
import numpy as np, pandas as pd, pytest, torch, yaml
from secnet.data import config, prepare, synthetic, split, Features
from secnet.fusion import fuse, Fusion
from secnet.metrics import summary, paired
from secnet.twin import Twin
from secnet.pipeline import Pipeline
from predict import score


@pytest.mark.parametrize("name", ["swat", "wadi", "hai", "edge"])
def test_classes_and_no_overlap(name):
    c = config(name)
    tr, va, te = prepare(c, None, "multi")
    for d in (tr, va, te):
        assert len(np.unique(d.y)) == len(c["classes"])
        assert np.isfinite(Features(tr, c)(d.x(slice(0, 3)))).all()
    assert va.times[0] - tr.times[-1] > c["window"]
    assert te.times[0] - va.times[-1] > c["window"]


@pytest.mark.parametrize("name", ["swat", "wadi", "hai", "edge"])
def test_adapter(tmp_path, name):
    c = config(name)
    f = synthetic(c)[0][0]
    path = tmp_path / name
    path.mkdir()
    if name == "swat":
        f = f.rename(columns={"time": " Timestamp", "binary": "Normal/Attack"})
        f["Normal/Attack"] = f["Normal/Attack"].map({1: "A ttack", 0: "Normal"})
    elif name == "wadi":
        f = f.rename(columns={"binary": "Attack LABLE (1:No Attack, -1:Attack)"})
        f.iloc[:, -1] = 1 - 2 * f.iloc[:, -1]
    elif name == "hai":
        f = f.rename(columns={"time": "timestamp", "binary": "attack"})
        f["attack_P1"] = f.attack
    else:
        f = f.rename(
            columns={"time": "frame.time", "binary": "Attack_label", "class": "Attack_type"}
        )
        f.Attack_type = f.Attack_type.map(dict(enumerate(c["classes"])))
    f.to_csv(path / "stream.csv", index=False)
    a = prepare(c, tmp_path, "multi")
    b = prepare(config(name), None, "multi")
    assert c["columns"] == list("abcdef") + ["mode"]
    for d, e in zip(a, b):
        np.testing.assert_array_equal(d.y, e.y)


def test_fusion_entropy():
    p, w = fuse(
        {"a": np.array([[0.5, 0.5]]), "b": np.array([[0.95, 0.05]])}, {"a": 1.0, "b": 1.0}, 4
    )
    assert w[0, 1] > w[0, 0] and np.allclose(p.sum(1), 1)


def test_twin_routes():
    c = config("swat")
    tr, va, d = prepare(c)
    t = Twin(c).fit(tr, va)
    n = len(d)
    p = np.tile([0.2, 0.8], (n, 1))
    conf = np.resize([0.85, 0.55, 0.54], n)
    t.limit = np.inf
    t.plausible = 0
    a, e = t.assess(d, p, conf, np.ones(n, int))
    assert np.all(a["final"] == (conf != 0.55))
    assert np.all((a["risk"] >= 0) & (a["risk"] <= 1))
    assert np.allclose(e.sum(1), 1)


def test_adaptation():
    c = config("hai")
    tr, va, te = prepare(c, None, "binary", True)
    assert np.all(tr.y == -1) and np.all(va.truth == -1) and np.all(te.y >= 0)


def test_paired(tmp_path):
    assert paired(np.array([0, 1]), np.ones(2), np.zeros(2))["fp_corrected"] == 1
    df = pd.DataFrame(
        [
            dict(model=m, seed=i, f1=0.8 + i * 0.001 if m == "full" else 0.7)
            for m in ["full", "lr", "svm"]
            for i in range(10)
        ]
    )
    summary(df, tmp_path)
    a = pd.read_csv(tmp_path / "paired.csv")
    assert (a.holm_p < 0.05).all()


def test_end_to_end(tmp_path):
    torch.set_num_threads(2)
    c = config("swat")
    c["labels"] = ["Normal", "Attack"]
    c["training"].update(epochs=1, trees=5, channels=8, filters=8, hidden=8)
    ds = prepare(c)
    m = Pipeline(c, 42, "cpu").fit(ds)
    p = m.predict(ds[2])
    assert np.allclose(p["p"].sum(1), 1)
    assert not any(t.requires_grad for t in m.net.enc.parameters())
    path = tmp_path / "model.joblib"
    m.save(path)
    f = synthetic(c)[0][0]
    f.tail(len(ds[2].raw)).drop(columns=["class", "binary"]).to_csv(
        tmp_path / "test.csv", index=False
    )
    r = score(path, tmp_path / "test.csv", tmp_path)
    np.testing.assert_allclose(p["p"], r["p"], atol=1e-5)
    assert len((tmp_path / "threats.jsonl").read_text().splitlines()) == len(ds[2])
