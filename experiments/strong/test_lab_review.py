"""What five independent reviewers found on 2026-12-24 (LOG.md, "Review by claude -p"). Every switch is off by default."""
import arms_f2
import lab
import numpy as np
import pytest

G = {k: v for k, _, v in arms_f2.ARMS}
LINES, RECIPE = G["S_full_node"], G["S_fn_cat"]
NUM = lambda d: np.zeros(d, np.uint8)  # noqa: E731


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("lab"))


def rmse(f, y, n):
    """Root mean squared error on the test rows, which start at row ``n``."""
    return float(np.sqrt(np.mean((f["raw"][n - len(y):, 0] - y[n:]) ** 2)))


@pytest.mark.parametrize("exact", [1, 2])
def test_trees_do_not_undo_a_line_of_the_log_odds(dll, exact):
    # The full line used to be taken out of the gradients by their first-order change, which has the wrong sign in the tails.
    r = np.random.default_rng(1)
    x = r.normal(size=6000)
    y = (r.random(6000) < 1 / (1 + np.exp(-2.5 * x))).astype(float)
    X, out = np.c_[x, r.normal(size=6000)], x[4000:] > 2
    p = {**LINES, "node_line": 0, "rounds": 10, "patience": 99, "glm_exact": exact}
    by = [np.mean([lab.fit(dll, X, y, NUM(2), 4000, 1000, "binary", **{**p, "lr": lr, "seed": s})["raw"][out, 0].mean() for s in range(3)]) for lr in (0.05, 0.0)]
    assert by[0] - by[1] > -0.03  # was -0.33


def test_two_classes_step_alike_as_binary_and_as_softmax(dll):
    r = np.random.default_rng(1)
    X = r.normal(size=(3000, 2))
    y = (X[:, 0] + r.logistic(size=3000) > 0).astype(float)
    p = dict(symmetric=1, max_depth=1, min_data=1, rounds=1, patience=5, l2=1e-6)
    b = lab.fit(dll, X, y, NUM(2), 2000, 500, "binary", **p)["raw"][:, 0]
    for mc, ratio in ((0, 2.0), (1, 1.0)):
        m = lab.fit(dll, X, y, NUM(2), 2000, 500, "multiclass", n_classes=2, **p, mc_step=mc)["raw"]
        assert np.ptp(m[:, 1] - m[:, 0]) / np.ptp(b) == pytest.approx(ratio, rel=1e-3)


def test_a_level_set_whose_effect_flips_with_another_column(dll):
    # The levels were always ordered by their mean over the whole sample, whatever the nodes of the level had to say.
    bad = {1: 0, 2: 0}
    for s in range(6):
        r = np.random.default_rng(s)
        a, c = r.choice([-1.0, 1.0], 5000), r.integers(0, 12, 5000).astype(float)
        y = 2 * a + a * r.permutation(np.resize([1.0, -1.0], 12))[c.astype(int)]
        for k in bad:
            f = lab.fit(dll, np.c_[a, c], y, np.array([0, 1], np.uint8), 3000, 1000, "regression", symmetric=1, sym_cat=k, max_depth=2, min_data=1, rounds=1, lr=1.0, l2=1e-6, cat_min_group=10, seed=s)
            bad[k] += rmse(f, y, 4000) > 0.2
    assert bad == {1: 6, 2: 0}


def test_lines_stop_at_their_price_on_noise(dll):
    def loss(price):
        z = []
        for s in range(4):
            r = np.random.default_rng(50 + s)
            X, y = r.normal(size=(4300, 30)), r.normal(size=4300)
            f = lab.fit(dll, X, y, NUM(30), 240, 4000, "regression", **{**LINES, "node_line": 0, "ob_num": 0, "lr": 0.0, "rounds": 200, "patience": 999, "glm_price": price, "seed": s})
            z.append(f["curve"][199] / y[240:4240].std())
        return np.mean(z)
    assert loss(1.0) < 1.01 < loss(0.0)


def test_pair_columns_with_long_tails_keep_their_bins(dll):
    r = np.random.default_rng(3)
    X = np.exp(2.0 * r.normal(size=(6000, 2)))
    y = np.sin(np.log(X[:, 0] * X[:, 1]))
    e = [rmse(lab.fit(dll, X, y, NUM(2), 3000, 1000, "regression", symmetric=1, max_depth=4, ob_num=4, ob_ops=3, rounds=60, lr=0.2, ob_edges=k), y, 4000) for k in (0, 1)]
    assert e[1] < 0.8 * e[0]


def test_columns_of_two_levels_are_numbers_and_long_codes_are_levels(dll):
    r = np.random.default_rng(4)
    c, b, z = r.integers(0, 40, 3000), r.integers(0, 2, 3000), r.normal(size=3000)
    y = r.normal(size=40)[c] + z * b + 0.1 * r.normal(size=3000)
    p = {**RECIPE, "rounds": 60}
    fit = lambda X, cat, **q: lab.fit(dll, X, y, np.array(cat, np.uint8), 2000, 500, "regression", **{**p, **q})["raw"]  # noqa: E731
    X = np.c_[c, b, z].astype(float)
    assert np.array_equal(fit(X, [1, 1, 0], cat_two=1), fit(X, [1, 0, 0]))
    far = X * np.array([10, 1, 1])  # codes up to 390: such a column was cut like a number
    assert not np.array_equal(fit(X, [1, 1, 0]), fit(far, [1, 1, 0]))
    assert np.sqrt(np.mean((fit(far, [1, 1, 0], cat_many=1)[:, 0] - y[2000:]) ** 2)) < 1.1 * np.sqrt(np.mean((fit(X, [1, 1, 0])[:, 0] - y[2000:]) ** 2))


NEW = dict(glm_exact=2, mc_step=1, flat_hess=1, leaf_clip=4.0, score_noise=1.0, glm_price=1.0, glm_imp=1, ob_edges=1, sym_cat=2, cat_two=1, cat_many=1)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("name", [*NEW, "all"])
def test_every_switch_runs_and_touches_only_its_task(dll, name, task):
    r = np.random.default_rng(5)
    X = np.c_[r.normal(size=(900, 4)), np.exp(2 * r.normal(size=(900, 2))), r.integers(0, 12, 900), r.integers(0, 2, 900)]
    s = X[:, 0] + (X[:, 1] * X[:, 2] > 0) + X[:, 7] * X[:, 3] + (X[:, 6] % 3 == 0) + 0.3 * r.normal(size=900)
    y = {"regression": s, "binary": (s > 1).astype(float), "multiclass": np.digitize(s, [0, 1.5]).astype(float)}[task]
    cat = np.array([0, 0, 0, 0, 0, 0, 1, 1], np.uint8)
    p = {**RECIPE, "rounds": 40, "patience": 99}
    a = lab.fit(dll, X, y, cat, 500, 200, task, n_classes=3, **p)
    b = lab.fit(dll, X, y, cat, 500, 200, task, n_classes=3, **{**p, **(NEW if name == "all" else {name: NEW[name]})})
    assert np.isfinite(b["raw"]).all() and b["valid"] < 1.5 * a["valid"]  # 40 rounds on 500 rows: it runs, no more
    if (name in ("glm_exact", "flat_hess", "leaf_clip") and task == "regression") or (name == "mc_step" and task != "multiclass") or name == "cat_many":
        assert np.array_equal(a["raw"], b["raw"])
    elif name not in ("leaf_clip", "glm_price", "ob_edges", "sym_cat"):  # these need not bite on a small easy table
        assert not np.array_equal(a["raw"], b["raw"])


def test_an_arm_that_cannot_act_copies_the_first_arm(monkeypatch):
    import bench
    r = np.random.default_rng(0)
    X = np.c_[r.normal(size=(500, 2)), r.integers(0, 2, 500)].astype(float)
    tables = {"plain": (X, X[:, 0] + r.normal(size=500), NUM(3)), "sets": (X, X[:, 0] + r.normal(size=500), np.array([0, 0, 1], np.uint8))}
    monkeypatch.setattr(bench, "load", tables.get)
    calls = []
    monkeypatch.setattr(bench, "fit_lab", lambda X, y, cat, ntr, nva, task, k, seed, p: (calls.append(p) or np.zeros((len(X) - ntr, 1)), 1))
    arms = [("base", "lab", {})] + [(k, "lab", {"@only": k, "lr": 0.1}) for k in ("class", "multiclass", "missing", "cat", "two", "many")]
    ran = {}
    for name in tables:
        rows = bench.cell((name, "regression", 3, arms))
        assert len(rows) == len(arms) and all(np.isfinite(q["test"]) for q in rows)
        ran[name] = [q["arm"] for q in rows if "copied" not in q]
    assert ran == {"plain": ["base"], "sets": ["base", "cat", "two"]}
    assert all("@only" not in p for p in calls)


def test_verdict_of_the_review_screen():
    import verdict_k1 as V
    r = dict(seeds=[-0.4, -0.2], hi=-0.1, lo=-0.5, win=0.6, mean=-0.3)
    assert V.wins(r) and not V.harms(r)
    assert not V.wins({**r, "hi": 0.1}) and not V.wins({**r, "seeds": [-0.8, 0.1]})
    assert V.harms({**r, "lo": 0.1}) and V.harms({**r, "mean": 0.6, "seeds": [0.4, 0.8]}) and not V.harms({**r, "mean": 0.6, "seeds": [-0.1, 1.3]})
