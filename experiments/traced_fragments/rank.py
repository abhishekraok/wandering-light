"""Learn from alternatives to verified programs or their subprograms on mine."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, rows_of, sha256, tuning
from wandering_light.stack_pbe import load

from .words import vocabulary


def descriptors(candidates, words):
    """Describe the program and its agreement with other hypotheses."""
    by_name = {w.name: w for w in words}
    support = Counter(a for c in candidates for a in set(c["actions"]))
    features = []
    for i, c in enumerate(candidates):
        ops = c["actions"]
        used = [by_name[a] for a in ops if a in by_name]
        copies = [a for a in ops if a.startswith("copy-")]
        lengths = [len(w.body) for w in used]
        fixed = [w.cost for w in used]
        cover = sum(support[a] for a in ops) / (len(ops) * len(candidates))
        features.append(
            [
                i == 0,
                math.log1p(i),
                math.log1p(c["attempts"]),
                c["cost"] / 5,
                math.log1p(len(c["program"])),
                math.log1p(max(lengths, default=0)),
                len(ops),
                len(set(ops)),
                len(copies),
                len(set(copies)),
                sum(fixed) / 5,
                max(fixed, default=0) / 5,
                sum(not w.args for w in used),
                cover * 3,
                *[w.name in ops for w in words],
            ]
        )
    return np.asarray(features, dtype=float)


def pick(candidates, words, weight):
    if len(candidates) < 2 or weight is None:
        return 0
    return int((descriptors(candidates, words) @ weight).argmax())


def fit(rows, eligible, words, penalty):
    pairs = []
    sizes = []
    for row in rows:
        options = row.get("candidates", [])
        if row["behaviour"] not in eligible or row["solved"] is None:
            continue
        if {c["solved"] for c in options} != {True, False}:
            continue
        x = descriptors(options, words)
        right = np.array([c["solved"] for c in options])
        margins = (x[right, None, :] - x[None, ~right, :]).reshape(-1, x.shape[1])
        pairs.extend(margins)
        sizes.extend([len(margins)] * len(margins))
    if not pairs:
        raise ValueError(
            "no training tasks with a mixture of correct and wrong candidates"
        )
    return preference(pairs, sizes, penalty)


def fit_effects(rows, eligible, penalty):
    """Predict which partial results are worth extending from the search trace."""
    pairs = []
    sizes = []
    positive = []
    for row in rows:
        if row["behaviour"] not in eligible or row.get("solved") is not True:
            continue
        choices = row.get("contrasts")
        if not choices:
            continue
        good, other = np.asarray(choices, dtype=float).transpose(1, 0, 2)
        pairs.extend(good - other)
        sizes.extend([len(choices)] * len(choices))
        positive.extend(good)
    if not pairs:
        raise ValueError("no competing subprograms in verified mining rows")
    w, n, k = preference(pairs, sizes, penalty)
    # Delay effects below the median score of winning subprograms.
    return np.r_[-w, np.median(np.asarray(positive) @ w)], n, k


def preference(pairs, sizes, penalty):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    delta = torch.from_numpy(np.asarray(pairs))
    weight = torch.zeros(delta.shape[1], dtype=torch.float64, requires_grad=True)
    count = torch.tensor(sizes, dtype=torch.float64)
    optimizer = torch.optim.LBFGS([weight], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        # Equal weight per task regardless of the number of alternatives.
        obj = (torch.nn.functional.softplus(-(delta @ weight)) / count).sum()
        obj = obj + 0.5 * penalty * weight.square().sum()
        obj.backward()
        return obj

    optimizer.step(loss)
    return weight.detach().numpy(), round((1 / count).sum().item()), len(sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--penalty", type=float, default=5)
    parser.add_argument("--effects", action="store_true")
    args = parser.parse_args()
    allowed = {
        t.behaviour
        for t in load(args.train)
        if t.split == "train" and not tuning(t.behaviour)
    }
    words = vocabulary(lift=json.loads(args.pool.read_text())["config"]["lift"])
    rows = rows_of(args.pool)
    with rows.open() as f:
        rows_iter = map(json.loads, f)
        if args.effects:
            weight, tasks, pairs = fit_effects(rows_iter, allowed, args.penalty)
        else:
            weight, tasks, pairs = fit(rows_iter, allowed, words, args.penalty)
    meta = provenance(sys.argv)
    meta.update(
        seed=0,
        config=vars(args),
        word_names=[w.name for w in words],
        train_sha256=sha256(args.train),
        pool_sha256=sha256(args.pool),
        rows_sha256=sha256(rows),
        mixed_tasks=tasks,
        pairs=pairs,
    )
    with args.out.open("xb") as f:
        np.savez(f, weight=weight, metadata=json.dumps(meta, default=str))
    print(f"{tasks} tasks with alternatives, {pairs} comparisons")


if __name__ == "__main__":
    main()
