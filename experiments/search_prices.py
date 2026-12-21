"""Learn additive search costs from a stream of (question vector, action path).

The solver supplies a feature vector per request and stable identifiers for
the actions in its submitted path. A snapshot is a dictionary of arrays.
Storage between requests is independent of the length of the stream.
"""

from itertools import islice

import numpy as np


def doubling_batches(groups, vocabulary_size):
    """Yield (groups already served, next group batch) without looking ahead.

    Refresh search prices after a quarter vocabulary of requests, then
    whenever that prefix doubles. The scheduler buffers one batch. A
    group can be one request or all variants of a common source.
    """
    it = iter(groups)
    start, stop = 0, max(1, vocabulary_size // 4)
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


class ActionMoments:
    """Predict relative action frequencies by ridge regression on past paths.

    Each action occurrence is one observation of the question. Shrink
    actions with little evidence and damp the prediction before adding
    it to the log prior. Ignore actions outside the priced vocabulary.
    """

    def __init__(self, names):
        names = tuple(names)
        self.index = {name: i for i, name in enumerate(names)}
        if not names or len(names) != len(self.index):
            raise ValueError("expected a nonempty vocabulary of distinct actions")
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

    def estimate(self):
        """Freeze the current predictor. Later observations leave it unchanged."""
        if self.gram is None:
            raise ValueError("cannot estimate from an empty stream")
        n = self.frequency
        total = n.sum()
        prior = np.log((n + 1) / (total + len(n)))
        if not total:
            return {"prior": prior}  # no priced actions so far
        center = self.cross.sum(1) / total
        cov = self.gram / total - np.outer(center, center)
        scale = np.sqrt(np.diag(cov).clip(0)).clip(0.25)
        cov /= np.outer(scale, scale)
        residual = (self.cross - center[:, None] * n) / scale[:, None]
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
