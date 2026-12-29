"""A penalised linear Cox model whose scores boosting starts from.

The trees then have to learn only what a straight line on the log hazard misses. A
training row gets the score of a model that did not see it: scores fitted to the
row itself would look better than they are, and the trees would correct too little.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.core.survival import _RiskSets, cox_deviance

#: Most levels of one categorical column, and of all together, that get a coefficient of their own.
MAX_LEVELS, MAX_LEVEL_COLUMNS = 50, 500
FOLDS = 5
#: The penalty is searched downwards by this factor, until three steps bring nothing.
STEP, PATIENCE, SMALLEST = 2.0, 3, 0.1
#: A longer table searches it on a sample: about this many cells, but at least so many rows.
SEARCH_CELLS, SEARCH_ROWS = 1_000_000, 2_000


def _ordinary_range(x: np.ndarray) -> list[float] | None:
    """Range to cut a column at if a handful of its values lie absurdly far out, else None.

    One mistyped cell would otherwise make the standard deviation so large that all other rows
    look the same. It then counts as the most extreme ordinary value.
    """
    few = 2 + len(x) // 1000
    if len(x) <= 2 * few:
        return None
    inner = np.sort(x)[few:-few]
    usual = np.clip(x, inner[0], inner[-1])
    if np.abs(x - usual.mean()).max() <= 20 * usual.std() or usual.std() == 0:
        return None
    return [float(inner[0]), float(inner[-1])]


def row_identity(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One value per row; copies of a row, with the same target, have the same one."""
    table = np.ascontiguousarray(np.column_stack([X, y]))
    return table.view(np.dtype((np.void, table.itemsize * table.shape[1]))).ravel()


def deal(rows: np.ndarray, identity: np.ndarray, folds: int, rng: np.random.Generator):
    """Fold of each of ``rows``, at random; rows of one identity share a fold."""
    order = rng.permutation(len(rows))
    _, first, which = np.unique(identity[order], return_index=True, return_inverse=True)
    place = np.empty(len(first), dtype=np.int64)
    place[np.argsort(first)] = np.arange(len(first))
    fold = np.empty(len(rows), dtype=np.int64)
    fold[order] = place[which.ravel()] % folds
    return fold


def _curvature(Z: np.ndarray, s: _RiskSets, expected: np.ndarray) -> np.ndarray:
    """Second derivative of the loss with respect to the coefficients of ``Z``.

    Per event, the covariance of the columns over the rows at risk; of the k-th of d tied
    events, tied rows count only 1 - k/d (Efron), as in the loss.
    """
    risk = np.exp(s.log_risk - s.log_risk.max())
    latest_first = np.argsort(-s.group, kind="stable")
    last = np.searchsorted(-s.group[latest_first], -s.event_group, side="right") - 1
    first = np.flatnonzero(np.r_[True, np.diff(s.event_group) > 0])
    tied = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(s.rows)]))

    def at_events(x: np.ndarray) -> np.ndarray:
        ties = np.add.reduceat(x[s.rows], first)[tied]
        return np.cumsum(x[latest_first])[last] - s.share * ties

    total = np.maximum(at_events(risk), 1e-300)
    mean = np.empty((len(s.rows), Z.shape[1]))
    for j in range(Z.shape[1]):  # by column: the running sums are never held for all columns
        mean[:, j] = at_events(risk * Z[:, j]) / total
    mean *= np.sqrt(s.event_weight)[:, None]
    scaled = Z * np.sqrt(expected)[:, None]
    return scaled.T @ scaled - mean.T @ mean


def ridge_cox(
    Z: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    penalty: float,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Coefficients that minimize minus the log partial likelihood plus ``penalty / 2 * |b|^2``.

    Newton's method; a step is halved while it raises the loss.
    """
    events = weight[y > 0].sum()
    if not events > 0:
        return np.zeros(Z.shape[1])
    b = np.zeros(Z.shape[1]) if start is None else start

    def value(b: np.ndarray) -> float:
        return events * cox_deviance(y, Z @ b, weight) + 0.5 * penalty * (b @ b)

    now = value(b)
    for _ in range(50):
        s = _RiskSets(y, Z @ b, weight)
        expected = s.expected_events()
        gradient = Z.T @ (expected - weight * s.event) + penalty * b
        curvature = _curvature(Z, s, expected)
        curvature[np.diag_indices_from(curvature)] += penalty
        step = np.linalg.solve(curvature, gradient)
        gain = gradient @ step  # twice what the step takes off the loss
        new = value(b - step)
        for _ in range(30):
            if new <= now:
                break
            step = step / 2
            new = value(b - step)
        else:
            break
        b, now = b - step, new
        if gain < 1e-5 * events:
            break
    return b


class LinearCox:
    """Ridge Cox model on standardized raw columns, with its penalty chosen by cross-fitting.

    Numbers are centred, divided by their standard deviation and cut at 5 of them; a
    missing number counts as the median and gets a flag. The most frequent levels of a
    category get a column each, the others share one, and so do missing values.
    """

    def __init__(self) -> None:
        self.columns_: list[dict] = []
        self.coef_ = np.zeros(0)
        self.penalty_: float | None = None

    # ------------------------------------------------------------------ #
    def _describe(self, X: np.ndarray, categorical: set[int], rows: np.ndarray) -> None:
        """Choose the columns of the design and their scales from the given rows."""
        self.columns_ = []
        levels = {}
        for j in sorted(categorical):
            level, count = np.unique(X[rows, j], return_counts=True, equal_nan=True)
            known = ~np.isnan(level)
            levels[j] = level[known][np.argsort(-count[known], kind="stable")]
        most = MAX_LEVELS
        while most > 1 and sum(min(len(v), most) for v in levels.values()) > MAX_LEVEL_COLUMNS:
            most -= 1
        for j in range(X.shape[1]):
            x = X[rows, j]
            if j in categorical:
                level = np.sort(levels[j][:most])
                specs = [{"kind": "level", "value": float(v)} for v in level]
                specs.append({"kind": "rest", "value": level.tolist()})
            else:
                known = x[np.isfinite(x)]
                middle = float(np.median(known)) if len(known) else 0.0
                cut = _ordinary_range(known)
                specs = [{"kind": "number", "value": middle, "range": cut}]
            specs.append({"kind": "missing", "value": None})
            for spec in specs:
                spec["feature"] = j
                z = self._raw_column(X, spec)[rows]
                z = z[np.isfinite(z)]
                spec["mean"], spec["scale"] = float(z.mean()), float(z.std())
                if spec["scale"] > 1e-9 * abs(spec["mean"]):  # whatever the unit of the column
                    self.columns_.append(spec)

    @staticmethod
    def _raw_column(X: np.ndarray, spec: dict) -> np.ndarray:
        x, kind, value = X[:, spec["feature"]], spec["kind"], spec["value"]
        if kind == "number":
            x = np.where(np.isnan(x), value, x)
            return x if spec["range"] is None else np.clip(x, *spec["range"])
        if kind == "level":
            return (x == value).astype(np.float64)
        if kind == "missing":
            return np.isnan(x).astype(np.float64)
        return (~np.isnan(x) & ~np.isin(x, value)).astype(np.float64)

    def _column(self, X: np.ndarray, spec: dict) -> np.ndarray:
        return np.clip((self._raw_column(X, spec) - spec["mean"]) / spec["scale"], -5.0, 5.0)

    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = np.empty((len(X), len(self.columns_)), order="F")
        for i, spec in enumerate(self.columns_):
            Z[:, i] = self._column(X, spec)
        return Z

    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: np.ndarray,
        categorical: np.ndarray,
        y: np.ndarray,
        weight: np.ndarray | None,
        seed: int | None,
    ) -> np.ndarray:
        """Fit on signed times ``y`` and return one score per row, from a model that did not see it.

        ``categorical`` holds the indices of the columns whose numbers are codes. Rows of
        weight 0 count as new rows.
        """
        n = len(y)
        w = np.ones(n) if weight is None else np.asarray(weight, dtype=np.float64)
        used = np.flatnonzero(w > 0)
        used = used[np.argsort(-np.abs(y[used]), kind="stable")]  # so later sorts are cheap
        self._describe(X, {int(j) for j in categorical}, used)
        Z = self._design(X)
        events, censored = used[y[used] > 0], used[y[used] < 0]
        self.offset_, self.coef_, self.penalty_ = 0.0, np.zeros(Z.shape[1]), None
        if Z.shape[1] == 0 or len(events) < 2:
            return np.zeros(n)
        # Events carry the information, so their weight is the unit of the penalty.
        w = w / w[events].mean()
        back = None
        if Z.shape[1] > len(used):  # the solution lies in the span of the rows
            _, size, back = np.linalg.svd(Z[used], full_matrices=False)
            keep = size > 1e-9 * size[0]
            back = back[keep]
            Z = Z @ back.T
        rng = np.random.default_rng(seed)
        folds = min(FOLDS, len(events))
        fold = np.full(n, -1)
        identity = row_identity(X, y)
        for rows in (events, censored):
            fold[rows] = deal(rows, identity[rows], folds, rng)
        coefs: list[np.ndarray | None] = [None] * folds

        def held_out(rows: np.ndarray, w: np.ndarray, penalty: float) -> np.ndarray:
            scores = np.zeros(n)
            for k in range(folds):
                fit, held = rows[fold[rows] != k], rows[fold[rows] == k]
                share = w[fit].sum() / w[rows].sum()
                Z_fit = np.asfortranarray(Z[fit])
                b = coefs[k] = ridge_cox(Z_fit, y[fit], w[fit], penalty * share, coefs[k])
                scores[held] = Z[held] @ b - np.average(Z[rows] @ b, weights=w[rows])
            return scores

        rows, w_rows = self._sample(used, y, w, max(SEARCH_ROWS, SEARCH_CELLS // Z.shape[1]), rng)
        scores, since = np.zeros(n), 0
        best = cox_deviance(y[rows], scores[rows], w_rows[rows])  # of no effect at all
        penalty = max(3000.0, w_rows[rows][y[rows] > 0].sum(), 30.0 * len(self.columns_))
        while penalty > SMALLEST and since < PATIENCE:
            candidate = held_out(rows, w_rows, penalty)
            loss = cox_deviance(y[rows], candidate[rows], w_rows[rows])
            if loss < best:
                best, self.penalty_, scores, since = loss, penalty, candidate, 0
            else:
                since += 1
            penalty /= STEP
        if self.penalty_ is None:
            return np.zeros(n)
        if len(rows) < len(used):
            scores = held_out(used, w, self.penalty_)
        self.coef_ = ridge_cox(Z[used], y[used], w[used], self.penalty_, np.mean(coefs, axis=0))
        self.offset_ = float(np.average(Z[used] @ self.coef_, weights=w[used]))
        unused = w == 0
        scores[unused] = Z[unused] @ self.coef_ - self.offset_
        if back is not None:
            self.coef_ = self.coef_ @ back
        return scores

    @staticmethod
    def _sample(
        rows: np.ndarray, y: np.ndarray, w: np.ndarray, size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """About ``size`` rows, up to half of them events; weights that restore the risk sets."""
        if len(rows) <= size:
            return rows, w
        w, keep, event = w.copy(), np.zeros(len(rows), dtype=bool), y[rows] > 0
        events = min(int(event.sum()), size // 2)
        for part, count in ((event, events), (~event, size - events)):
            part = np.flatnonzero(part)
            count = min(count, len(part))
            keep[rng.permutation(part)[:count]] = True
            w[rows[part]] *= len(part) / max(count, 1)
        rows = rows[keep]
        return rows, w / w[rows][y[rows] > 0].mean()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Log relative hazard; 0 on average over the training rows."""
        out = np.full(len(X), -self.offset_)
        for spec, coef in zip(self.columns_, self.coef_):  # never the whole design at once
            out += coef * self._column(X, spec)
        return out

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "columns": self.columns_,
            "coef": self.coef_.tolist(),
            "offset": self.offset_,
            "penalty": self.penalty_,
        }

    @classmethod
    def from_dict(cls, state: dict) -> LinearCox:
        model = cls()
        model.columns_, model.penalty_ = state["columns"], state["penalty"]
        model.coef_, model.offset_ = np.asarray(state["coef"], dtype=np.float64), state["offset"]
        return model
