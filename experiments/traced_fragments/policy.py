"""Estimate the cost of each stack word from verified search traces.

Each occurrence is a classification target. Copy instructions have a
separate fixed price. The conditional model adds regularized log-odds to
the marginal model. Only the fitted matrix travels with the solver.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, sha256, tuning
from wandering_light.stack_machine import Int, Lst, parse_stack
from wandering_light.stack_pbe import BASIS, load

from .words import vocabulary


def numbers(x):
    if isinstance(x, Int):
        return (x.value,)
    if isinstance(x, Lst):
        return tuple(n for item in x.items for n in numbers(item))
    return ()


def describe(x):
    v = numbers(x)
    n = len(v)
    return [
        isinstance(x, Int),
        not n,
        n == 1,
        n == 2,
        n == 3,
        math.log1p(n),
        len(set(v)) / max(n, 1),
        v == tuple(sorted(v)),
        v == tuple(sorted(v, reverse=True)),
        min(v, default=0) < 0,
        all(i > 0 for i in v),
        all(i % 2 == 0 for i in v),
        all(i % 2 != 0 for i in v),
        all(i in (0, 1) for i in v),
        math.log1p(max(map(abs, v), default=0)) / 2,
        any(isinstance(t, Lst) for t in getattr(x, "items", ())),
    ]


def compare(x, y):
    a, b = numbers(x), numbers(y)
    i, j = len(a), len(b)
    s, t = set(a), set(b)
    return [
        isinstance(x, Int),
        x == y,
        s == t,
        t <= s,
        s <= t,
        len(s & t) / max(1, len(t)),
        i == j,
        i > j,
        abs(i - j) == 1,
        i == 2 * j,
        j == 2 * i,
        j == a[0] if a else False,
        b == (i,),
        b == (len(s),),
        bool(a and b) and a[0] == b[0],
        bool(a and b) and a[-1] == b[-1],
        b == a[:j],
        b == a[i - j :],
        tuple(sorted(a)) == tuple(sorted(b)),
        b == (sum(a),),
        b == (min(a, default=None),),
        b == (max(a, default=None),),
        min(b, default=0) >= min(a, default=0),
        max(b, default=0) <= max(a, default=0),
        max(map(abs, b), default=0) > 2 * max(map(abs, a), default=0),
    ]


def features(inputs, outputs):
    """Permutation-invariant summaries over the shown pairs and arguments."""
    rows = []
    seen = set()
    for given, wanted in zip(inputs, outputs, strict=True):
        xs = parse_stack(given, basis=BASIS)
        (y,) = parse_stack(wanted, basis=BASIS)
        seen.add(y)
        args = np.array([describe(x) + compare(x, y) for x in xs], dtype=np.float64)
        rows.append([len(xs), *describe(y), *args.mean(0), *args.max(0)])
    a = np.array(rows)
    return np.concatenate(([len(seen) / len(rows)], a.mean(0), a.std(0)))


def training_rows(tasks, paths):
    """One label per mining task. Earlier verified trajectories win ties."""
    by_name = {
        t.behaviour: t for t in tasks if not tuning(t.behaviour) and t.split == "train"
    }
    used = set()
    for path in paths:
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                name = row["behaviour"]
                if row.get("solved") is not True or name not in by_name or name in used:
                    continue
                used.add(name)
                yield by_name[name], Counter(row["actions"])


def fit(rows, words, regularization):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = np.stack([features(t.inputs, t.outputs) for t, _ in rows])
    y = torch.tensor(
        [[counts[w.name] for w in words] for _, counts in rows], dtype=torch.float64
    )
    center, scale = x.mean(0), np.maximum(x.std(0), 0.25)
    x = torch.from_numpy((x - center) / scale)
    prior = torch.log((y.sum(0) + 1) / (y.sum() + len(words)))
    weight = torch.zeros(
        (x.shape[1], len(words)), dtype=torch.float64, requires_grad=True
    )
    opt = torch.optim.LBFGS([weight], max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        logits = prior + x @ weight
        obj = (
            -(y * logits.log_softmax(1)).sum()
            + 0.5 * regularization * weight.square().sum()
        )
        obj.backward()
        return obj

    opt.step(loss)
    return {
        "prior": prior.numpy(),
        "weight": weight.detach().numpy(),
        "center": center,
        "scale": scale,
    }


class Policy:
    def __init__(self, words, model, *, strength, condition):
        self.base = np.array([w.cost for w in words])
        self.strength = strength
        self.condition = condition
        self.model = model

    def __call__(self, inputs, outputs):
        m = self.model
        logits = m["prior"]
        if self.condition:
            x = (features(inputs, outputs) - m["center"]) / m["scale"]
            logits = logits + self.condition * (x @ m["weight"])
        price = 2 * (np.logaddexp.reduce(logits) - logits)
        blended = self.base + self.strength * (price - self.base)
        return np.clip(np.rint(blended), 3, 24).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--reg", type=float, default=16)
    args = parser.parse_args()
    meta = provenance(sys.argv)
    rows = list(training_rows(load(args.train), args.rows))
    words = vocabulary()
    model = fit(rows, words, args.reg)
    meta.update(
        seed=0,
        config=vars(args),
        word_names=[w.name for w in words],
        train_sha256=sha256(args.train),
        rows_sha256=[sha256(p) for p in args.rows],
        fit_tasks=len(rows),
    )
    with args.out.open("xb") as f:
        np.savez(f, **model, metadata=json.dumps(meta, default=str))
    print(f"Wrote {args.out}, {len(rows)} verified labels")


if __name__ == "__main__":
    main()
