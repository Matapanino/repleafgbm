"""Every arm of the comparison must run on the awkward shapes of the real tables: a failure there would count against an idea."""
import arms_sv1
import arms_sv2
import numpy as np
import pytest
from bench import cell
from smoke import table


ARMS = list({a[0]: a for a in arms_sv1.ARMS + arms_sv2.ARMS}.values())


def shape(kind):
    """Small made-up tables with one awkward property each."""
    r = np.random.default_rng(3)
    X, cat, y = table(3, 137 if kind == "tiny" else 260)
    cat, n = list(cat), len(y)
    if kind == "all_categorical":
        X = np.column_stack([r.integers(0, 3, n), r.integers(0, 2, n), np.where(np.abs(y) > 8, 1, r.integers(0, 2, n))]).astype(float)
        cat = [1, 1, 1]
    elif kind == "rare_levels":  # most levels are absent from some training part, and one column is missing half the time
        X = np.column_stack([X, r.integers(0, 90, n).astype(float), np.where(r.random(n) < 0.5, np.nan, r.normal(size=n))])
        cat += [1, 0]
    elif kind == "ties":  # 12 distinct times, and the earliest rows are all censored
        y = np.sign(y) * np.maximum(np.ceil(np.abs(y) / 2).clip(max=12), 1)
        y[np.abs(y) == 1] = -1.0
    elif kind == "wide":
        X, cat = np.column_stack([X, r.normal(size=(n, 150)), np.zeros(n)]), cat + [0] * 151
    elif kind == "few_events":
        y = np.where((y > 0) & (r.random(n) < 0.75), -y, y)
    return X, cat, y


@pytest.mark.parametrize("arm", ARMS, ids=lambda a: a[0])
@pytest.mark.parametrize("kind", ["tiny", "all_categorical", "rare_levels", "ties", "wide", "few_events"])
def test_arm_runs_on(kind, arm, tmp_path):
    if arm[0].startswith("sk_"):
        pytest.importorskip("sksurv")
    X, cat, y = shape(kind)
    np.savez(tmp_path / "t.npz", X=X.astype(np.float32), cat=np.array(cat, bool), y=y)
    r = cell((tmp_path, "t", 0, *arm))
    assert not [f["failed"] for f in r["folds"] if "failed" in f]
    assert all(np.isfinite(v) for f in r["folds"] for v in f.values()) and all(f["ibs"] < 0.4 for f in r["folds"])
