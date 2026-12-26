"""Learn how to recover a missing operand by solving ordinary synthesis tasks.

Observe y=f(x, u). Pose (y, u) -> x, then test the resulting program on fresh
arguments. A rule is just a proposal. The forward VM must always check the join.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, sha256, tuning
from experiments.world_behaviours import dev_split
from wandering_light.stack_machine import Int, Lst, format_value, parse_stack
from wandering_light.stack_pbe import BASIS, load

from .library import learned_words
from .probe import Probe
from .search import Solver
from .words import vocabulary

VALUES = 32
DEMONSTRATIONS = 8
THRESHOLD = 0.8


def _kind(x):
    if isinstance(x, Int):
        return "i"
    if isinstance(x, Lst):
        return "l"
    return None


def argument_pools(tasks, seed):
    """Keep repeated values together. Never use grading pairs, tune or dev."""
    counts = defaultdict(Counter)
    # World-v3 dev is carved out of the payload labelled train.
    excluded = dev_split.dev_ids()
    for task in tasks:
        if (
            task.split != "train"
            or task.behaviour in excluded
            or tuning(task.behaviour)
        ):
            continue
        for row in (*task.inputs, *task.outputs):
            for x in parse_stack(row, basis=BASIS):
                if kind := _kind(x):
                    counts[kind][x] += 1
    rng = random.Random(seed)
    pools = [{}, {}, {}]
    for kind, counter in counts.items():
        values = sorted(counter, key=format_value)
        rng.shuffle(values)
        for j, pool in enumerate(pools):
            # Random order weighted by observed frequency, without replacement.
            pool[kind] = sorted(values[j::3], key=lambda x: rng.expovariate(counter[x]))
    # Keep the third partition unseen for measuring transfer.
    return pools[:2]


def questions(words, pools, probe, seed):
    """Share forward trials across all operations with the same signature."""
    signatures = defaultdict(list)
    for j, w in enumerate(words):
        if w.args:
            signatures[w.args, False].append(j)
            if len(w.args) == 2 and w.args[0] == w.args[1]:
                signatures[w.args, True].append(j)  # f(x, x)
    seen = defaultdict(lambda: ([], []))
    rng = random.Random(seed)
    for (args, diagonal), ids in signatures.items():
        for group, pool in enumerate(pools):
            columns = [pool.get(t, [])[:128] for t in args]
            if len(args) == 2 and not diagonal:
                rng.shuffle(columns[1])
            inputs = list(zip(*columns, strict=False))[:VALUES]
            if not inputs:
                continue
            for j in ids:
                for xs, y in zip(inputs, probe(words[j].body, inputs), strict=True):
                    if _kind(y) is None:
                        continue
                    for x in range(1 if diagonal else len(xs)):
                        row = (y,) if diagonal or len(xs) == 1 else (y, xs[1 - x])
                        key = j, x, "".join(map(_kind, row))
                        seen[key][group].append((row, xs[x]))
    for key, parts in sorted(seen.items()):
        if any(
            len(p) < DEMONSTRATIONS
            or len({y for _, y in p}) < 4
            or len({xs[0] for xs, _ in p}) < 4
            for p in parts
        ):
            continue
        if any(xs[0] != y for xs, y in parts[0]):
            yield key, *parts


def recoverable(pairs):
    """Empirical upper bound when the same inverse input has multiple labels."""
    votes = defaultdict(Counter)
    for xs, y in pairs:
        votes[xs][y] += 1
    return sum(max(c.values()) for c in votes.values()) / len(pairs)


def demonstrations(question, seed):
    """Keep one teaching case per result of the forward call."""
    (f, x, args), train, _ = question
    if recoverable(train) < THRESHOLD:
        return []
    rng = random.Random(seed + 100000 * f + 1000 * x + 131 * len(args))
    sample = {}
    pairs = train.copy()
    rng.shuffle(pairs)
    for xs, y in pairs:
        sample.setdefault(xs[0], (xs, y))
        if len(sample) == DEMONSTRATIONS:
            break
    return list(sample.values())


def validate_rule(question, forward, probe, body, cost, path):
    """A candidate must recover inputs on a separate set of forward calls."""
    (_, x, args), _, validate = question
    tests, wanted = zip(*validate, strict=True)
    actual = probe(body, tests)
    accuracy = sum(a == b for a, b in zip(actual, wanted, strict=True)) / len(wanted)
    if accuracy < THRESHOLD:
        return None
    return {
        "name": forward.name,
        "forward": forward.body,
        "signature": forward.args,
        "operand": x,
        "args": args,
        "body": body,
        "cost": min(160, cost),
        "actions": path,
        "validation": accuracy,
    }


def teach(question, solver, probe, attempts, seed):
    (f, x, args), _, _ = question
    sample = demonstrations(question, seed)
    if not sample:
        return 0, None
    result = solver.solve(
        tuple(" ".join(map(format_value, xs)) for xs, _ in sample),
        tuple(format_value(y) for _, y in sample),
        attempts=attempts,
    )
    if result["termination"] not in ("found", "exhausted", "budget"):
        raise RuntimeError(
            f"Inverse search stopped at {f}, {x}, {args}: {result['termination']}"
        )
    spent = result["attempts"]
    body = result["program"]
    if body is None or len(body) > 1024:
        return spent, None
    path = list(result["actions"])
    names = [a for a in path if not a.startswith("copy-")]
    if not names or f"copy-{len(args) - 1}" not in path:
        return spent, None
    words = {w.name: w for w in solver.words}
    calls = [words[name] for name in names]
    reads = [f"copy-{i}" for i in reversed(range(len(args)))]
    if len(calls) == 1 and calls[0].args == args and path == [*reads, calls[0].name]:
        body = calls[0].body
    return spent, validate_rule(
        question, solver.words[f], probe, body, sum(w.cost for w in calls), path
    )


def align(rules, words):
    """Keep original menu IDs when a library drops or redefines an action."""
    indices = {(w.name, w.args, w.body): j for j, w in enumerate(words)}
    return {
        i: (indices[key], r["operand"], r["args"], r["body"], r["cost"])
        for i, r in enumerate(rules)
        if (key := (r["name"], r["signature"], tuple(r["forward"]))) in indices
    }


# Workers inherit a compiled VM and the same immutable vocabulary.
_WORK = None


def _solve(question):
    return teach(question, *_WORK)


def main():
    global _WORK  # noqa: PLW0603 - set once before forking
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, help="take only the learned vocabulary")
    parser.add_argument("--lift", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    meta = provenance(sys.argv)
    files = [args.payload, dev_split.MANIFEST]
    words = vocabulary(lift=args.lift)
    if args.model:
        files.append(args.model)
        with np.load(args.model) as f:
            words.extend(learned_words(json.loads(str(f["metadata"])).get("extra", [])))
    solver = Solver(words, lazy=True, cache_calls=True)
    probe = Probe()
    pools = argument_pools(load(args.payload), args.seed)
    cases = list(questions(words, pools, probe, args.seed))
    _WORK = solver, probe, args.attempts, args.seed
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(_solve, cases))
    rules = [r for _, r in results if r is not None]
    meta.update(
        seed=args.seed,
        config=vars(args)
        | {"values": VALUES, "demonstrations": DEMONSTRATIONS, "threshold": THRESHOLD},
        data={str(p): sha256(p) for p in files},
        attempts=sum(n for n, _ in results),
        rules=rules,
    )
    with args.out.open("x") as handle:
        json.dump(meta, handle, indent=2, default=str)
    if cases:
        print(f"Validated inverses for {len(rules) / len(cases):.2%} of eligible roles")


if __name__ == "__main__":
    main()
