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
from experiments.search_prices import ActionMoments, Occurrences, doubling_batches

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


def batches(
    tasks,
    sources,
    *,
    seed,
    vocabulary_size=None,
    ranked=False,
    served=0,
    group_ends=None,
):
    """Keep each source group intact. Ranked practice can derive IDs from payload order."""
    if any(t.split != "train" for t in tasks):
        raise ValueError("a stream needs a training payload")
    parents = {t.behaviour: t.behaviour.rsplit("@", 1)[0] for t in tasks}
    if ranked and sources is None:
        # Assign ranks before dropping any tuning groups. No solution-based linkage.
        groups = {}
        for source in parents.values():
            groups.setdefault(source, len(groups))
    else:
        # Sources outside the payload can link duplicate programs across splits.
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
        batches = []
        for seen, keys in doubling_batches(order, vocabulary_size, served=served):
            if group_ends is not None:
                # Count groups before flattening variants or cutting the prefix.
                group_ends[seen] = seen + len(keys)
            batches.append((seen, [t for key in keys for t in by_group[key]]))
        return batches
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

    def save_state(self, path, meta):
        """Export only sufficient statistics and bounded candidate keys, after the final fit."""
        labels = (
            "seed",
            "commit",
            "dirty",
            "wandb_run.url",
            "config",
            "payload_sha256",
            "stream_sha256",
            "stream_order",
            "resume_stream_sha256",
            "source",
        )
        header = {k: meta[k] for k in labels if k in meta}
        header.update(
            version=1,
            groups=meta["stream_groups"],
            base=list(self.stats.index),
            relational=self.relational,
            training_sha256=meta["final_update"]["training_sha256"],
        )
        arrays = {
            "frequency": self.stats.frequency,
            "gram": self.stats.gram,
            "cross": self.stats.cross,
        }
        if self.library:
            table = self.library.table
            header.update(
                grow=[self.library.limit, table.capacity],
                sweeps=table.sweeps,
                entries=[[key, e.votes, e.count] for key, e in table.entries.items()],
            )
            arrays["sums"] = np.array(
                [e.cross for e in table.entries.values()]
            ).reshape(len(table.entries), len(self.stats.cross))
        with path.open("xb") as handle:
            np.savez(handle, metadata=json.dumps(header, default=str), **arrays)

    def restore(self, path):
        """Load into a fresh learner. The first price update activates the restored templates."""

        def nested(x):
            return tuple(map(nested, x)) if isinstance(x, list) else x

        with np.load(path, allow_pickle=False) as z:
            h = json.loads(str(z["metadata"]))
            grow = (
                [self.library.limit, self.library.table.capacity]
                if self.library
                else None
            )
            if (
                h.get("version") != 1
                or h["base"] != list(self.stats.index)
                or h["relational"] != self.relational
                or h.get("grow") != grow
                or type(h["groups"]) is not int
                or h["groups"] <= 0
            ):
                raise ValueError("incompatible stream state or vocabulary")
            stats = self.stats
            stats.frequency, stats.gram, stats.cross = (
                z["frequency"],
                z["gram"],
                z["cross"],
            )
            width, actions = stats.cross.shape
            if (
                stats.gram.shape != (width, width)
                or stats.frequency.shape != (actions,)
                or actions != len(stats.index)
            ):
                raise ValueError("inconsistent stream state dimensions")
            if self.library:
                table = self.library.table
                table.sweeps = h["sweeps"]
                sums = z["sums"]
                if len(h["entries"]) > table.capacity or sums.shape != (
                    len(h["entries"]),
                    width,
                ):
                    raise ValueError("inconsistent stream candidates")
                table.entries = {
                    nested(key): Occurrences(votes, count, row.copy())
                    for (key, votes, count), row in zip(h["entries"], sums, strict=True)
                }
        # The old hex digest becomes element zero of this segment's JSON path history.
        self.digest.update(json.dumps(h["training_sha256"]).encode())
        return h["groups"], h["training_sha256"]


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
