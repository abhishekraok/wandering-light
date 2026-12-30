"""Use past search results to compare new solvers on a common random subset.

Keep the population and candidate policies fixed before drawing. The correction
is unbiased over the draw, even if the old solvers are poor predictors.
"""

from dataclasses import dataclass

import numpy as np


def _risk(grades, work):
    """Estimate vote errors by predicting each old solver from its peers."""

    def group(vote, cost):
        # Unanimous failure, mixed, unanimous success, each split by work.
        outcome = np.where(vote == 0, 0, np.where(vote == 1, 2, 1))
        return 4 * outcome + np.searchsorted(np.quantile(cost, [0.25, 0.5, 0.75]), cost)

    y, c = grades.sum(1), work.sum(1)
    peers = grades.shape[1] - 1
    loss = np.zeros(12)
    count = np.zeros_like(loss)
    for g, w in zip(grades.T, work.T, strict=True):
        vote = (y - g) / peers
        index = group(vote, (c - w) / peers)
        loss += np.bincount(index, weights=(g - vote) ** 2, minlength=12)
        count += np.bincount(index, minlength=12)
    smoothed = (loss + 32 * loss.sum() / count.sum()) / (count + 32)
    return smoothed[group(grades.mean(1), work.mean(1))]


def _allocate(risk, work, fraction):
    """Minimize sum(risk / p) with budgets for expected requests and work."""
    if not risk.any():
        return np.full(len(work), fraction)
    unit = np.ones(len(work))
    cost = work / work.mean() if work.any() else unit
    budget = fraction * len(work)

    def scale(mix, weights):
        # At the optimum, p is a clipped multiple of sqrt(risk / cost).
        # The cost is a mixture of the two constraints' prices.
        price = (1 - mix) + mix * cost
        ratio = np.sqrt(risk / np.maximum(price, 1e-22))

        def clip(factor):
            return np.clip(factor * ratio, fraction / 4, 1)

        low, high = 0.0, 1 / ratio.min()
        for _ in range(54):
            mid = (low + high) / 2
            if clip(mid) @ weights > budget:
                high = mid
            else:
                low = mid
        return clip(low)

    p = scale(0, unit)
    if p @ cost <= budget:
        return p
    p = scale(1, cost)
    if p.sum() <= budget:
        return p
    # Both constraints bind. Raising the cost weight lowers expected work.
    low, high = 0.0, 1.0
    for _ in range(42):
        mid = (low + high) / 2
        if scale(mid, unit) @ cost > budget:
            low = mid
        else:
            high = mid
    return scale(high, unit)


def _pivotal(probability, work, rng):
    """Round every prefix to its floor or ceiling, preserving each marginal."""
    chosen = probability == 1
    u = 0.0
    draws = iter(rng.random(len(work)))
    for i in np.argsort(-work, kind="stable"):
        v = probability[i]
        if v == 1:
            continue
        if u == 0:
            carry, u = i, v
            continue
        total = u + v
        if total <= 1:
            # One gets zero. The other carries the combined probability.
            if next(draws) >= u / total:
                carry = i
            u = total
            if total == 1:
                chosen[carry] = True
                u = 0.0
        else:
            # One is selected. The other carries the balance.
            if next(draws) < (1 - v) / (2 - total):
                chosen[carry] = True
                carry = i
            else:
                chosen[i] = True
            u = total - 1
    if u:
        chosen[carry] = next(draws) < u
    return np.flatnonzero(chosen)


@dataclass(frozen=True)
class Comparison:
    indices: np.ndarray
    probability: np.ndarray
    prediction: np.ndarray

    def estimate(self, grades):
        """Return a corrected mean per new solver in the supplied column order.

        Pass a vector or matrix with one row per selected index, in order.
        The result can fall outside [0, 1]. Clipping introduces bias.
        """
        g = np.asarray(grades, dtype=float)
        if g.ndim not in (1, 2) or len(g) != len(self.indices):
            raise ValueError("expected a grade row for each selected request")
        if not np.all((g >= 0) & (g <= 1)):
            raise ValueError("expected grades between zero and one")
        f, p = self.prediction[self.indices], self.probability[self.indices]
        if g.ndim == 2:
            f, p = f[:, None], p[:, None]
        return self.prediction.mean() + ((g - f) / p).sum(0) / len(self.prediction)


def sample(grades, work, fraction, *, rng, uniform=False):
    """Plan a shared evaluation from aligned request-by-solver histories.

    Supply binary grades, nonnegative work and a NumPy random generator.
    Target at most fraction of requests and of past mean work in expectation.
    Actual new work can differ. One earlier solver or no disagreements gives
    uniform probabilities. Use uniform=True to force that control.
    """
    y = np.asarray(grades, dtype=float)
    c = np.asarray(work, dtype=float)
    if y.ndim != 2 or not y.size or c.shape != y.shape:
        raise ValueError("expected aligned nonempty matrices of grades and work")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("expected binary grades")
    if not np.all(np.isfinite(c) & (c >= 0)):
        raise ValueError("expected finite nonnegative work")
    if not 0 < fraction <= 1:
        raise ValueError("expected a fraction in (0, 1]")
    costs = c.mean(1)
    p = np.full(len(y), fraction, dtype=float)
    if not uniform and fraction < 1 and y.shape[1] > 1:
        p = _allocate(_risk(y, c), costs, fraction)
    return Comparison(_pivotal(p, costs, rng), p, y.mean(1))
