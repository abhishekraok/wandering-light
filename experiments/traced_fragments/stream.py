"""Learn from first submissions on a stream of disjoint training problems."""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from collections import Counter, defaultdict

import numpy as np

from experiments.learned_words.run import parent, tuning

from . import library
from .policy import features


def batches(tasks, sources, *, seed):
    """Keep each generating program and all its copies in a single batch."""
    from experiments.traced_values.carve import solution_groups

    if any(t.split != "train" for t in tasks):
        raise ValueError("a stream needs a training payload")
    parents = {t.behaviour: t.behaviour.rsplit("@", 1)[0] for t in tasks}
    # A source outside the payload can link a question to a duplicate
    # program. Compute the whole closure before filtering to training.
    with sources.open() as handle:
        groups = solution_groups(map(json.loads, handle))
    ids = set(parents.values())
    if missing := ids - groups.keys():
        warnings.warn(
            f"{len(missing) / len(ids):.2%} of source IDs missing, grouping by question only",
            stacklevel=2,
        )
    by_group = defaultdict(list)
    for task in tasks:
        name = parents[task.behaviour]
        by_group[groups.get(name, parent(task.behaviour))].append(task)
    order = sorted(
        key
        for key, group in by_group.items()
        if not any(tuning(t.behaviour) for t in group)
    )
    random.Random(seed).shuffle(order)
    # Doubling the prefix keeps the total volume of replay linear.
    result = []
    for a, b in ((0, 1), (1, 2), (2, 4), (4, 8)):
        selected = order[a * len(order) // 8 : b * len(order) // 8]
        result.append((a, [t for key in selected for t in by_group[key]]))
    return result


def fit(rows, words, *, conditional, regularization=16, steps=40):
    """Small full-batch softmax fit, with no optimizer state between updates."""
    y = np.array([[c[w.name] for w in words] for _, c in rows], float)
    prior = np.log((1 + y.sum(0)) / (y.sum() + len(words)))
    if not conditional:
        return {"prior": prior}
    x = np.stack([features(t.inputs, t.outputs) for t, _ in rows])
    center, scale = x.mean(0), x.std(0).clip(0.25)
    x = (x - center) / scale
    mass = y.sum(1, keepdims=True)
    # The covariance of a categorical draw is bounded by I/2. Use this
    # curvature bound to take accelerated steps on the regularized loss.
    eye = np.eye(x.shape[1])
    bound = regularization * eye + (0.5 * x.T * mass.T) @ x
    pre = np.linalg.solve(bound, eye)
    step = pre @ x.T
    weight = z = np.zeros((x.shape[1], len(words)))
    for i in range(steps):
        logits = prior + x @ z
        p = np.exp(logits - logits.max(1, keepdims=True))
        residual = p * (mass / p.sum(1, keepdims=True)) - y
        old = weight
        weight = z - step @ residual - regularization * (pre @ z)
        z = weight + (i / (i + 3)) * (weight - old)
    return {"prior": prior, "center": center, "scale": scale, "weight": weight}


class Moments:
    """One-pass estimator of relative word frequencies from fixed-size moments.

    Each word occurrence is one observation of the task. Ridge predicts
    the relative change from the marginal rate. Shrink classes with little
    evidence, then damp that prediction before adding it to the log prior.
    """

    def __init__(self, words):
        self.index = {w.name: i for i, w in enumerate(words)}
        self.frequency = np.zeros(len(words))
        self.gram = self.cross = None
        self.digest = hashlib.sha256(b"[")

    def observe(self, task, actions):
        x = features(task.inputs, task.outputs)
        if self.gram is None:
            self.gram = np.zeros((len(x), len(x)))
            self.cross = np.zeros((len(x), len(self.index)))
        else:
            self.digest.update(b", ")
        self.digest.update(json.dumps([task.behaviour, actions]).encode())
        y = np.zeros_like(self.frequency)
        for name in actions:
            if name in self.index:
                y[self.index[name]] += 1
        self.gram += np.outer(x * y.sum(), x)
        self.cross += np.outer(x, y)
        self.frequency += y

    def estimate(self):
        if self.gram is None:
            raise ValueError("cannot estimate from an empty stream")
        digest = self.digest.copy()
        digest.update(b"]")
        meta = {
            "word_names": list(self.index),
            "extra": [],
            "training_sha256": digest.hexdigest(),
            "state_bytes": self.gram.nbytes + self.cross.nbytes + self.frequency.nbytes,
        }
        n = self.frequency
        total = n.sum()
        prior = np.log((n + 1) / (total + len(n)))
        if not total:
            return {"prior": prior}, meta  # all paths were reads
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
        }, meta


def refit(examples, words, *, library_size=0, conditional=True):
    """Fit in the original language until the last update, then induce once."""
    if library_size:
        rows, extra, compression = library.induce(examples, library_size)
        words = words + library.learned_words(extra)
    else:
        rows = [(t, Counter(a)) for t, a in examples]
        extra, compression = [], 0.0
    paths = [(t.behaviour, a) for t, a in examples]
    return (
        words,
        fit(rows, words, conditional=conditional),
        {
            "extra": extra,
            "compression": compression,
            "word_names": [w.name for w in words],
            "training_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        },
    )
