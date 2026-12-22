"""Dry run of the kernel-side runner on tiny synthetic tables (checks plumbing, not accuracy)."""
import json

import arms_b1
import arms_wave1
import arms_wave2
import arms_wave3
import bench
import lab
import numpy as np
import pytest


@pytest.mark.parametrize("wave", [arms_wave1, arms_wave2, arms_wave3, arms_b1], ids=["w1", "w2", "w3", "b1"])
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
