"""Cox's model with an effect that changes over time: hazard h0(t) exp(F(x) + a(t) G(x)).

Raw scores have two columns, F and G. ``a(t)`` rises from early to late events and is constant
within blocks of time, so each block is an ordinary Cox model with the score ``F + a G``. The
loss, its gradients and the baseline are therefore put together from those of
:mod:`repleafgbm.core.survival` (docs/math.md).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from repleafgbm.core.booster import Booster
from repleafgbm.core.leaf_models import BaseLeafModel, ConstantLeafModel, LeafValues
from repleafgbm.core.survival import CoxDeviance, CoxPH, checked_time, log_baseline_hazard

#: Blocks of time, and the standard deviation of a(t) over the events, which is the unit of G.
BLOCKS, SPREAD = 16, 0.5


class TimeBlocks:
    """Blocks of time with equal numbers of training events, and what prediction needs of each."""

    def __init__(self, y: np.ndarray, weight: np.ndarray | None) -> None:
        w = np.ones(len(y)) if weight is None else weight
        event = (y > 0) & (w > 0)
        times, at = np.unique(y[event], return_inverse=True)
        count = np.bincount(at, w[event])
        middle = (np.cumsum(count) - count / 2) / count.sum()
        used, first = np.unique((middle * BLOCKS).astype(np.int64), return_index=True)
        #: First event time of each block that has an event, and the value of a(t) from then on.
        self.start = times[first]
        self.value = SPREAD * np.sqrt(12) * ((used + 0.5) / BLOCKS - 0.5)
        #: Per block, the log hazard collected in it up to each of its event times.
        self.log_hazard: list[np.ndarray] = []

    def tables(
        self, y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None
    ) -> Iterator[tuple[float, np.ndarray, np.ndarray, tuple]]:
        """Per block with an event, a small table whose Cox loss is the block's part of the loss.

        In the loss of a block the events of all others are censored. So the rows that left before
        it do not matter, and those that stay longer matter by the sum of their risks only: one
        censored row stands for them. Yields a(t), the rows of the block followed by the later
        ones, the share of each later row in their sum, and the table (times, scores, weights).
        """
        time = checked_time(y)
        block = np.maximum(np.searchsorted(self.start, time, side="right") - 1, 0)
        order = np.argsort(block, kind="stable")
        w = np.ones(len(y)) if weight is None else weight[order]
        y, (f, g), last = y[order], raw[order].T, -time.max()
        with np.errstate(divide="ignore"):
            log_w = np.log(w)
        ends = np.cumsum(np.bincount(block, minlength=len(self.start)))
        for a, begin, end in zip(self.value, np.r_[0, ends[:-1]], ends):
            table = y[begin:end], f[begin:end] + a * g[begin:end], w[begin:end]
            if not ((table[0] > 0) & (table[2] > 0)).any():
                continue
            log_risk = log_w[end:] + f[end:] + a * g[end:]
            top = log_risk.max(initial=-np.inf)
            if top == -np.inf:  # no later row has weight
                yield a, order[begin:], np.zeros(len(log_risk)), table
                continue
            share = np.exp(log_risk - top)
            total = share.sum()
            table = tuple(np.r_[v, one] for v, one in zip(table, (last, top + np.log(total), 1.0)))
            yield a, order[begin:], share / total, table

    def fit_baseline(
        self, y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None
    ) -> np.ndarray:
        """Learn the hazard of a row with both scores 0; return the event times.

        ``y`` and ``weight`` are those that the blocks were made from.
        """
        times, self.log_hazard = [], []
        for *_, table in self.tables(y, raw, weight):
            at, log_hazard = log_baseline_hazard(*table)
            times.append(at)
            self.log_hazard.append(log_hazard)
        return np.concatenate(times)

    def single_score(self, raw: np.ndarray) -> np.ndarray:
        """The score of the row without a changing effect that has the same mean survival curve.

        The mean is over the ends of the blocks. Where G is 0 it is F.
        """
        scores = raw[:, :1] + raw[:, 1:] * self.value
        base = np.array([v[-1] for v in self.log_hazard])

        def log_hazard_of_mean(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """``log(-log(mean curve))``, exact near 0 and near 1, and its slope in the score."""
            h = np.cumsum(np.exp(np.minimum(base + score, 700.0)), axis=1)
            first = h[:, 0]
            rest = np.exp(h[:, :1] - h)
            with np.errstate(divide="ignore", invalid="ignore"):  # slope is 0/0 if h underflows
                hazard = np.where(
                    first < 1.0,
                    -np.log1p(np.expm1(-h).mean(axis=1)),
                    first - np.log(rest.mean(axis=1)),
                )
                slope = (h * rest).sum(axis=1) / rest.sum(axis=1) / hazard
                return np.log(hazard), slope

        want, _ = log_hazard_of_mean(scores)
        low, high = scores.min(axis=1), scores.max(axis=1)
        out = (low + high) / 2
        for _ in range(60):  # Newton's steps, or halves where they leave the bounds
            got, slope = log_hazard_of_mean(out[:, None])
            low, high = np.where(got < want, out, low), np.where(got < want, high, out)
            with np.errstate(invalid="ignore", divide="ignore"):
                step = out + (want - got) / slope
            new = np.where((step >= low) & (step <= high), step, (low + high) / 2)
            done = np.abs(new - out) <= 1e-13 * (1.0 + np.abs(out))
            out = new
            if done.all():
                break
        return out

    def cumulative_hazard(self, raw: np.ndarray, upto: np.ndarray) -> np.ndarray:
        """One row per row of ``raw``; ``upto`` counts the event times that a column includes."""
        out, before, n = np.zeros((len(raw), len(upto))), np.zeros((len(raw), 1)), 0
        for a, log_hazard in zip(self.value, self.log_hazard):
            score = raw[:, :1] + a * raw[:, 1:]
            here = (upto > n) & (upto <= n + len(log_hazard))
            at = np.r_[log_hazard[upto[here] - n - 1], log_hazard[-1]]
            collected = before + np.exp(np.minimum(at + score, 700.0))
            out[:, here], before = collected[:, :-1], collected[:, -1:]
            n += len(log_hazard)
        return out

    def to_dict(self) -> dict:
        return {
            "start": self.start.tolist(),
            "value": self.value.tolist(),
            "log_hazard": [v.tolist() for v in self.log_hazard],
        }

    @classmethod
    def from_dict(cls, state: dict) -> TimeBlocks:
        blocks = cls.__new__(cls)
        blocks.start, blocks.value = (
            np.asarray(state[k], dtype=np.float64) for k in ("start", "value")
        )
        blocks.log_hazard = [np.asarray(v, dtype=np.float64) for v in state["log_hazard"]]
        return blocks


class TimeVaryingCox(CoxPH):
    """Cox's loss with the score ``F + a(t) G``; as in :class:`CoxPH`, the Hessian is a bound.

    A loaded model has no ``blocks`` here, because only training needs them.
    """

    name = "cox_time_varying"

    def __init__(self, blocks: TimeBlocks | None = None) -> None:
        self.blocks = blocks

    def init_score(self, y: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        super().init_score(y, weight)
        return np.zeros(2)

    def weighted_grad_hess(
        self, y: np.ndarray, raw_pred: np.ndarray, weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        sums = np.zeros((4, len(y)))  # gradients of F and G, Hessians of F and G
        for a, rows, share, table in self.blocks.tables(y, raw_pred, weight):
            n = len(rows) - len(share)
            g, h = (np.r_[v[:n], v[-1] * share] for v in super().weighted_grad_hess(*table))
            for total, part in zip(sums, (g, a * g, h, a * a * h)):
                total[rows] += part
        return sums[:2].T, sums[2:].T


class TimeVaryingDeviance(CoxDeviance):
    """:class:`TimeVaryingCox` per event, with the blocks of the training rows."""

    def __init__(self, blocks: TimeBlocks) -> None:
        self.blocks = blocks

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None
    ) -> float:
        loss = events = 0.0
        for *_, (y, score, w) in self.blocks.tables(y_true, y_pred, weight):
            count = w[y > 0].sum()
            loss += count * super().__call__(y, score, w)
            events += count
        if not events:
            raise ValueError("the partial likelihood needs at least one event")
        return float(loss / events)


def _gain(leaf_rows: list[np.ndarray], grad: np.ndarray, hess: np.ndarray, l2: float) -> float:
    return sum(grad[r].sum() ** 2 / (hess[r].sum() + l2) for r in leaf_rows)


#: The largest step of a leaf of G. The steps of F are logarithms, those of G are not: with next to
#: no expected events in a leaf of few rows they have no bound, and later rounds cannot take such a
#: step back. With the default settings and weights around 1 leaves stay below.
LARGEST_STEP = 10.0


class _BetterTree(BaseLeafModel):
    """Grows a tree for each score and keeps the one with the larger gain, with its leaves.

    If both were kept, a second score with nothing to learn would add noise in every round.
    """

    def __init__(self, leaf_model: ConstantLeafModel, next_tree) -> None:
        #: The ridge of G is in the unit of G.
        self.leaves = leaf_model, ConstantLeafModel(l2=leaf_model.l2 * SPREAD**2)
        self.next_tree = next_tree
        self.kept = 0

    def grow(self, grad, hess, rows, features):
        grown = [self.next_tree(grad[:, k], hess[:, k], rows, features) for k in (0, 1)]
        gains = [
            _gain(leaf_rows, grad[:, k], hess[:, k], self.leaves[k].l2)
            for k, (_, leaf_rows) in enumerate(grown)
        ]
        self.kept = int(np.argmax(gains))
        return grown[self.kept]

    def fit_leaves(self, leaf_rows, grad, hess, Z=None) -> LeafValues:
        k = self.kept
        bias = np.zeros((len(leaf_rows), 2))
        bias[:, k] = self.leaves[k].fit_leaves(leaf_rows, grad[:, k], hess[:, k]).bias
        bias[:, 1] = bias[:, 1].clip(-LARGEST_STEP, LARGEST_STEP)
        return LeafValues(bias=bias, weights=np.zeros((len(leaf_rows), 0, 2)))


class TimeVaryingBooster(Booster):
    """One tree per round, for one of two scores; its leaves hold two values, one of them 0."""

    n_outputs = 2

    def _run_boosting(self, dataset, encoder, leaf_model, next_tree, **kw) -> Booster:
        better = _BetterTree(leaf_model, next_tree)
        return super()._run_boosting(dataset, encoder, better, next_tree=better.grow, **kw)
