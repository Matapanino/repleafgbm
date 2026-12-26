"""Rust fit time per round. Run with PYTHONPATH=src RAYON_NUM_THREADS=1 (or 4)."""

import os
from time import perf_counter

import numpy as np
import pandas as pd

from repleafgbm import RepLeafRegressor


def main() -> None:
    threads = os.environ["RAYON_NUM_THREADS"]
    os.environ["REPLEAFGBM_NUM_THREADS"] = threads
    rounds = 20
    print("threads  rows x cols   pairs off   all on   (ms/round, best of 3)")
    for n, p in ((6000, 20), (10000, 40), (10000, 100)):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(n, p - 2))
        a, b = rng.integers(12, size=(2, n))
        y = x[:, 0] + (x[:, 1] > x[:, 2]) + x[:, 3] * x[:, 4] + (a % 2) + rng.normal(size=n)
        df = pd.DataFrame(x, columns=[f"x{j}" for j in range(p - 2)])
        df["a"], df["b"] = pd.Categorical(a), pd.Categorical(b)
        times = []
        for pairs in (0.0, 1.0):
            best = np.inf
            for _ in range(3):
                model = RepLeafRegressor(
                    split_backend="rust", random_state=42, n_estimators=rounds,
                    leaf_model="constant", grow_policy="oblivious", max_depth=6,
                    num_leaves=64, min_samples_leaf=1, level_cat_subsets=True,
                    min_data_per_group=10, linear_steps=20, subsample=0.8,
                    subsample_freq=1, split_pairs=pairs,
                )
                start = perf_counter()
                model.fit(df, y)
                best = min(best, perf_counter() - start)
            times.append(best * 1000 / rounds)
        print(f"{threads:>7} {n:5} x {p:3} {times[0]:11.2f} {times[1]:8.2f}", flush=True)


if __name__ == "__main__":
    main()
