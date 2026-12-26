"""Learn from first submissions on a stream of disjoint training problems."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from experiments.learned_words.run import parent, tuning
from experiments.search_prices import ActionMoments, doubling_batches

from . import library
from .policy import features, relation_features


@dataclass(frozen=True)
class Shown:
    behaviour: str
    split: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def load_shown(path):
    """Project only request IDs, split and visible examples from plain or gzipped JSONL."""
    from pydantic import TypeAdapter

    schema = TypeAdapter(Shown)
    with path.open("rb") as raw:
        opener = gzip.open if raw.read(2) == b"\x1f\x8b" else open
    with opener(path, "rb") as handle:
        return [schema.validate_json(line) for line in handle]


def _ranks(rows):
    """Equal ranks share a group. Numeric order precedes the seeded shuffle."""
    ranks = {}
    for row in rows:
        if (
            set(row) != {"id", "rank"}
            or not isinstance(row["id"], str)
            or type(row["rank"]) is not int
            or row["id"] in ranks
        ):
            raise ValueError(
                "expected a unique source id and integer rank per route row"
            )
        ranks[row["id"]] = row["rank"]
    return ranks


def batches(tasks, sources, *, seed, vocabulary_size=None, ranked=False):
    """Keep each generating program and all its copies in a single batch."""
    if any(t.split != "train" for t in tasks):
        raise ValueError("a stream needs a training payload")
    parents = {t.behaviour: t.behaviour.rsplit("@", 1)[0] for t in tasks}
    # A source outside the payload can link a question to a duplicate
    # program. Compute the whole closure before filtering to training.
    with sources.open() as handle:
        if ranked:
            groups = _ranks(map(json.loads, handle))
        else:
            from experiments.traced_values.carve import solution_groups

            groups = solution_groups(map(json.loads, handle))
    ids = set(parents.values())
    if missing := ids - groups.keys():
        if ranked:
            raise ValueError("a source ID is missing from the rank schedule")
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
    if vocabulary_size is not None:
        return [
            (seen, [t for key in keys for t in by_group[key]])
            for seen, keys in doubling_batches(order, vocabulary_size)
        ]
    # Doubling the prefix keeps the total volume of replay linear.
    result = []
    for a, b in ((0, 1), (1, 2), (2, 4), (4, 8)):
        selected = order[a * len(order) // 8 : b * len(order) // 8]
        result.append((a, [t for key in selected for t in by_group[key]]))
    return result


def fit(rows, words, *, conditional, regularization=16, steps=40, relational=False):
    """Small full-batch softmax fit, with no optimizer state between updates."""
    y = np.array([[c[w.name] for w in words] for _, c in rows], float)
    prior = np.log((1 + y.sum(0)) / (y.sum() + len(words)))
    if not conditional:
        return {"prior": prior}
    encode = relation_features if relational else features
    x = np.stack([encode(t.inputs, t.outputs) for t, _ in rows])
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
    model = {"prior": prior, "center": center, "scale": scale, "weight": weight}
    if relational:
        model["relational"] = np.asarray(True)
    return model


class Moments:
    """Adapt stack tasks to the generic estimator and record the training prefix."""

    def __init__(self, words, *, relational=False, grow=None):
        self.library = library.OnlineLibrary(words, *grow) if grow else None
        self.relational = relational
        self.stats = ActionMoments(w.name for w in words)
        self.digest = hashlib.sha256(b"[")

    @property
    def ready(self):
        return self.stats.gram is not None

    def observe(self, task, actions):
        encode = relation_features if self.relational else features
        row = encode(task.inputs, task.outputs)
        if self.library:
            actions = self.library.observe(row, actions)
        if self.ready:
            self.digest.update(b", ")
        self.digest.update(json.dumps([task.behaviour, actions]).encode())
        self.stats.observe(row, actions)

    def estimate(self):
        digest = self.digest.copy()
        digest.update(b"]")
        extra, candidates = self.library.select() if self.library else ([], [])
        model = self.stats.estimate(candidates)
        if self.relational:
            model["relational"] = np.asarray(True)
        return model, {
            "word_names": [*self.stats.index, *(e["word"].name for e in extra)],
            "extra": extra,
            "training_sha256": digest.hexdigest(),
            "state_bytes": self.stats.nbytes
            + (self.library.table.nbytes if self.library else 0),
        }


def refit(examples, words, *, library_size=0, conditional=True, relational=False):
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
        fit(rows, words, conditional=conditional, relational=relational),
        {
            "extra": extra,
            "compression": compression,
            "word_names": [w.name for w in words],
            "training_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
        },
    )
