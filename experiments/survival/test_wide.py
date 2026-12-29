"""The wider rivals on synthetic rows only."""
import models as M
import numpy as np
from smoke import table


def test_aft_folds_keep_known_rows_apart_and_average_the_rest(monkeypatch):
    X, cat, y = table(2, 240)
    y = y / np.median(abs(y))
    seen = []

    def member(p, X, cat, y, ntr, nva, seed):  # the score names the model, the held-out rows follow the training rows
        k = float(len(seen))
        seen.append((X[ntr:ntr + nva].copy(), k))
        score = np.full(len(y), k)
        return score, dict(picked=0, rounds=1, valid=0.0, curves=lambda r, at: score[r][:, None] + np.zeros(len(at)))

    monkeypatch.setattr(M, "fit_pick", member)
    raw, info = M.fit_aft_folds({}, X, cat, y, 120, 40, 7)
    assert sorted(set(raw[:160])) == [0, 1, 2, 3]
    np.testing.assert_array_equal(raw[160:], 1.5)
    for held, k in seen:
        np.testing.assert_array_equal(X[:160][raw[:160] == k], held)
    at = np.array([1.0, 2.0])
    np.testing.assert_array_equal(info["curves"](slice(100, 200), at), np.c_[raw, raw][100:200])


def test_aft_folds_scores_order_rows():
    X, cat, y = table(2, 240)
    out = M.run("aft_folds", dict(family="xgboost", among=[dict(
        objective="survival:aft", max_depth=2, min_child_weight=5,
        aft_loss_distribution=law, aft_loss_distribution_scale=1) for law in ("normal", "logistic")]),
        X, cat, y, 120, 40, 7)
    assert out["c"] > 0.55 and out["ibs"] < out["ibs_km"]
    assert {f"picked_{k}" for k in range(4)} <= out.keys()
