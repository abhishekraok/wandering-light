"""Learn additive search costs from a stream of (question vector, action path).

The solver supplies a feature vector per request and stable identifiers for
the actions in its submitted path. A snapshot is a dictionary of arrays.
Storage between requests is independent of the length of the stream.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import islice

import numpy as np


def doubling_batches(groups, vocabulary_size, *, served=0):
    """Yield (groups already served, next group batch) without looking ahead.

    Refresh search prices after a quarter vocabulary of requests, then
    whenever that prefix doubles. The scheduler buffers one batch. A
    group can be one request or all variants of a common source.
    After a checkpoint, double from the actual prefix served on prior data.
    """
    it = iter(groups)
    start = served
    stop = 2 * served if served else max(1, vocabulary_size // 4)
    while batch := list(islice(it, stop - start)):
        yield start, batch
        start, stop = stop, 2 * stop


def prices(model, row=None, *, condition=1):
    """Twice the negative log probabilities, before any solver-specific rounding."""
    logits = model["prior"]
    if condition and row is not None and "weight" in model:
        x = (row - model["center"]) / model["scale"]
        logits = logits + condition * (x @ model["weight"])
    return 2 * (np.logaddexp.reduce(logits) - logits)


@dataclass
class Occurrences:
    votes: int
    count: int
    cross: np.ndarray


class Candidates:
    """Bounded Misra-Gries counters and question sums for recurring actions.

    A full table cancels one vote from every item on an unseen event.
    A surviving entry keeps its actual observations since admission.
    Overlapping candidates are allowed, so their matches do not add
    observations to the underlying distribution of questions.
    """

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("expected positive candidate capacity")
        self.capacity = capacity
        self.entries = {}
        self.sweeps = 0

    @property
    def nbytes(self):
        """Numerical state only, counting two 64-bit counters per item."""
        return sum(e.cross.nbytes + 16 for e in self.entries.values())

    def observe(self, row, items):
        for key in items:
            rec = self.entries.get(key)
            if rec is not None:
                rec.votes += 1
                rec.count += 1
                rec.cross += row
            elif len(self.entries) < self.capacity:
                self.entries[key] = Occurrences(1, 1, np.array(row, dtype=float))
            else:
                self.sweeps += 1
                for item, rec in list(self.entries.items()):
                    rec.votes -= 1
                    if not rec.votes:
                        del self.entries[item]


def _action_index(names):
    names = tuple(names)
    index = {name: i for i, name in enumerate(names)}
    if not names or len(names) != len(index):
        raise ValueError("expected a nonempty vocabulary of distinct actions")
    return index


def _distribution(weights):
    x = np.asarray(weights, dtype=float)
    total = x.sum()
    if x.ndim != 1 or (x < 0).any() or not 0 < total < np.inf:
        raise ValueError("expected a nonnegative vector with positive finite mass")
    return x / total


class ForecastMemory:
    """Use similarity in a donor policy to reprice local actions online.

    For forecasts p and r the similarity is sum(p * r / reference).
    Store summed forecasts per local action, with one reference forecast
    per column for smoothing. No mapping between vocabularies is needed.
    """

    def __init__(self, names, reference):
        self.index = _action_index(names)
        self.reference = _distribution(reference)
        if (self.reference == 0).any():
            raise ValueError("expected a strictly positive reference")
        self.sums = np.tile(self.reference[:, None], (1, len(self.index)))

    @property
    def nbytes(self):
        """Size of the numerical state, independent of the stream length."""
        return self.reference.nbytes + self.sums.nbytes

    def _forecast(self, forecast):
        p = _distribution(forecast)
        if p.shape != self.reference.shape:
            raise ValueError("forecast and reference must have the same length")
        return p

    def observe(self, forecast, actions):
        """Record each priced call in a submitted path, including repeats."""
        p = self._forecast(forecast)
        for name, count in Counter(actions).items():
            if name in self.index:
                self.sums[:, self.index[name]] += count * p

    def prices(self, forecast, base):
        """Multiply local probabilities by mean similarity, preserving cost scale.

        Local probabilities are proportional to exp(-base / 2).
        Round and clip in the solver after this update.
        """
        costs = np.asarray(base, dtype=float)
        if costs.shape != (len(self.index),) or not np.isfinite(costs).all():
            raise ValueError("expected one finite cost per local action")
        p = self._forecast(forecast)
        ratio = ((p / self.reference) @ self.sums) / self.sums.sum(axis=0)
        native = np.exp((costs.min() - costs) / 2)
        native /= native.sum()
        return costs - 2 * np.log(ratio / (ratio @ native))


class ActionMoments:
    """Predict relative action frequencies by ridge regression on past paths.

    Each action occurrence is one observation of the question. Shrink
    actions with little evidence and damp the prediction before adding
    it to the log prior. Ignore actions outside the priced vocabulary.
    """

    def __init__(self, names):
        self.index = _action_index(names)
        self.frequency = np.zeros(len(self.index))
        self.gram = self.cross = None

    @property
    def nbytes(self):
        """Size of the numerical training statistics."""
        return sum(
            a.nbytes for a in (self.frequency, self.gram, self.cross) if a is not None
        )

    def observe(self, row, actions):
        x = np.asarray(row, dtype=float)
        if x.ndim != 1 or (self.cross is not None and len(x) != len(self.cross)):
            raise ValueError("expected a fixed-length feature vector")
        if self.gram is None:
            self.gram = np.zeros((len(x), len(x)))
            self.cross = np.zeros((len(x), len(self.index)))
        y = np.zeros_like(self.frequency)
        for name in actions:
            if name in self.index:
                y[self.index[name]] += 1
        self.gram += np.outer(x * y.sum(), x)
        self.cross += np.outer(x, y)
        self.frequency += y

    def estimate(self, candidates=()):
        """Append optional new actions to a frozen predictor in the given order."""
        if self.gram is None:
            raise ValueError("cannot estimate from an empty stream")
        n = self.frequency
        total = n.sum()
        cross = self.cross
        center = cross.sum(1) / total if total else None
        extra = list(candidates)
        if extra:
            n = np.r_[n, [c.count for c in extra]]
            cross = np.column_stack((cross, *(c.cross for c in extra)))
        prior = np.log((n + 1) / (n.sum() + len(n)))
        if not total:
            return {"prior": prior}  # no priced actions so far
        cov = self.gram / total - np.outer(center, center)
        scale = np.sqrt(np.diag(cov).clip(0)).clip(0.25)
        cov /= np.outer(scale, scale)
        residual = (cross - center[:, None] * n) / scale[:, None]
        # 16 pseudo-observations at the mean, 5% ridge, half strength.
        weight = 0.5 * np.linalg.solve(
            cov + 0.05 * np.eye(len(center)), residual / (n + 16)
        )
        return {
            "prior": prior,
            "center": center,
            "scale": scale,
            "weight": weight,
        }
