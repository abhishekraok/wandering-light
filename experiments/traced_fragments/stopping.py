"""Learn when to stop at an early join. Decisions only see shown pairs and code."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from experiments.learned_words.run import tuning
from wandering_light.stack_pbe_eval import OP_BY_NAME

_OPS = sorted(OP_BY_NAME)


def _features(inputs, outputs, program, encode):
    counts = Counter(program)
    n = max(len(program), 1)
    lengths = [len(x) + len(y) for x, y in zip(inputs, outputs, strict=True)]
    return np.r_[
        np.log1p([sum(lengths), max(lengths), n, len(counts)]),
        len(counts) / n,
        len(set(outputs)) / len(outputs),
        [np.log1p(counts[a]) for a in _OPS],
        encode(inputs, outputs),
    ]


def _priority(model, inputs, outputs, x):
    z = (x - model["stop_center"]) / model["stop_scale"]
    error = float(z @ model["stop_weight"] + model["stop_offset"])
    # Deterministic tie break, exactly representable alongside the score.
    digest = hashlib.sha256(repr((tuple(inputs), tuple(outputs))).encode()).digest()
    return error, int.from_bytes(digest[:6], "big")


def decide(model, inputs, outputs, program, encode):
    x = _features(inputs, outputs, program, encode)
    score = _priority(model, inputs, outputs, x)
    return score, score <= tuple(model["stop_limit"])


def fit(tasks, paths, encode):
    """One label per practice question. Include proposals rejected by the teacher."""
    eligible = {
        t.behaviour: t for t in tasks if t.split == "train" and not tuning(t.behaviour)
    }
    trials = []
    for path in paths:
        with path.open() as handle:
            for row in map(json.loads, handle):
                trial = row.get("checked_exit")
                if not trial or type(trial["solved"]) is not bool:
                    continue
                task = eligible.pop(row["behaviour"], None)
                if task is not None:
                    trials.append((task.inputs, task.outputs, trial))
    if not trials:
        raise ValueError("no early labels from --verify-early practice")
    x = np.stack([_features(i, o, t["program"], encode) for i, o, t in trials])
    y = np.array([not t["solved"] for _, _, t in trials], float)
    center, scale = x.mean(0), np.maximum(0.25, x.std(0))
    z = (x - center) / scale
    model = {
        "stop_center": center,
        "stop_scale": scale,
        "stop_offset": y.mean(),
        "stop_weight": np.linalg.solve(
            z.T @ z + 16 * np.eye(z.shape[1]), z.T @ (y - y.mean())
        ),
    }
    # The threshold accepts the lowest-risk 70% of training proposals.
    scores = sorted(
        _priority(model, i, o, v) for (i, o, _), v in zip(trials, x, strict=True)
    )
    model["stop_limit"] = np.array(scores[round(0.7 * len(scores)) - 1])
    return model
