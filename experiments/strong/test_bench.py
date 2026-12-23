"""Dry run of the kernel-side runner on tiny synthetic tables (checks plumbing, not accuracy)."""
import json

import arms_b1
import arms_wave1
import arms_wave2
import arms_wave3
import arms_c1
import arms_c2
import bench
import lab
import numpy as np
import pytest


@pytest.mark.parametrize("wave", [arms_wave1, arms_wave2, arms_wave3, arms_b1, arms_c1, arms_c2], ids=["w1", "w2", "w3", "b1", "c1", "c2"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_every_arm_runs(tmp_path, monkeypatch, task, wave):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    X[:, 4] = rng.integers(0, 4, 400)
    X[rng.random(400) < 0.1, 0] = np.nan
    X[rng.random(400) < 0.05, 4] = np.nan
    s = np.nan_to_num(X[:, 0]) + X[:, 1] * X[:, 2] + (X[:, 4] == 1)
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.array([0, 0, 0, 0, 1], bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 25)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    recs = bench.cell(("toy", task, 0, wave.ARMS))
    bad = [(r["arm"], r["error"]) for r in recs if "error" in r]
    assert not bad, bad[:2]
    assert len(recs) == len(wave.ARMS)
    base = bench.score(task, y, np.zeros((400, 3)) if task == "multiclass" else np.full((400, 1), y.mean() if task == "regression" else 0.0))[0]
    # 240 noisy rows and 25 rounds: only require that no arm diverges and most arms learn.
    assert max(r["valid"] for r in recs) < 1.05 * base, max(recs, key=lambda r: r["valid"])
    assert np.median([r["valid"] for r in recs]) < 0.95 * base
    json.dumps(recs)


def test_library_bundle_is_importable_and_small(tmp_path):
    import base64
    import zipfile

    import push

    data = push.library_zip(None)
    (tmp_path / "lib.zip").write_bytes(data)
    names = zipfile.ZipFile(tmp_path / "lib.zip").namelist()
    assert "repleafgbm/core/pair_growth.py" in names and not any("__pycache__" in n for n in names)
    assert data == push.library_zip(None), "the bundle must be reproducible"
    assert len(base64.b64encode(data)) < 400_000


def test_team_arms_reuse_fits_and_choose_on_validation_only(monkeypatch):
    """Test labels must not move the race or the weights, and members already fitted are not refitted."""
    r = np.random.default_rng(0)
    ntr, nva, n = 50, 200, 450
    y = r.normal(size=n)
    good, bad = y + 0.3 * r.normal(size=n), y + 1.5 * r.normal(size=n)
    calls = []

    def fake(X, yy, cat, a, b, task, k, seed, p):
        calls.append(p["id"])
        return {"g": good, "b": bad}[p["id"]][a:, None], 7

    monkeypatch.setattr(bench, "fit_lab", fake)
    bench._FITS.clear()
    members = [("lab", {"id": "b"}), ("lab", {"id": "g"})]
    args = (None, None, ntr, nva, "regression", 1, 0)
    out = {}
    for how in ("race", "mean", "weights"):
        raw, _, extra = bench.fit_team(args[0], y, *args[1:], dict(members=members, how=how))
        out[how] = raw, extra["weights"]
    assert calls == ["b", "g"]
    assert out["race"][1] == [0, 1] and out["mean"][1] == [0.5, 0.5] and out["weights"][1][1] > 0.8
    y2 = y.copy()
    y2[ntr + nva:] = 1e6
    raw, _, extra = bench.fit_team(None, y2, *args[1:], dict(members=members, how="weights"))
    assert extra["weights"] == out["weights"][1]
