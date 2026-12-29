import numpy as np
import pytest
import toys


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return toys.lab.build(tmp_path_factory.mktemp("build"))


@pytest.mark.parametrize("kind", toys.WORLDS)
def test_every_world_can_be_learned(dll, kind):
    X, y, cat, task = toys.world(kind, 400, np.random.default_rng(0))
    assert X.shape == (400, toys.D) and np.isfinite(y).all() and not np.isinf(X).any()
    assert set(np.unique(y)) == set(range({"binary": 2, "multiclass": 4}[task])) if task != "regression" else y.std() > 0.5
    one, sec, f = toys.run(dll, kind, 300, 0, toys.BASES["S_full_node"], rounds=3)
    many, *_ = toys.run(dll, kind, 300, 0, toys.BASES["S_full_node"], rounds=60)
    assert many < one


def test_a_world_is_the_same_for_every_arm():
    a, b = (toys.world("prod", 50, np.random.default_rng([3, 1])) for _ in range(2))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
