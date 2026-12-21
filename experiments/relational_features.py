"""Invariant features for requests with aligned examples and opaque leaves."""

import math

import numpy as np


def _summary(seq, depth):
    n, u = len(seq), len(set(seq))
    return [
        depth,
        depth == 0,
        depth > 1,
        not seq,
        n == 1,
        math.log1p(n),
        u / max(n, 1),
        u == 1,
        u == n,
    ]


def _relation(x, y):
    a, b = set(x), set(y)
    i, j = len(x), len(y)
    shared = len(a & b)
    return [
        i == j,
        i < j,
        abs(i - j) == 1,
        math.log1p(i) - math.log1p(j),
        x == y,
        a == b,
        a <= b,
        b <= a,
        shared / max(1, len(b)),
        shared / max(1, len(a)),
    ]


def _overlap(sets):
    union = set.union(*sets)
    common = set.intersection(*sets)
    return [
        len(common) / max(1, len(union)),
        len(union) / max(1, sum(map(len, sets))),
        not common,
        len(union) == len(common),
        len(set(map(len, sets))) == 1,
    ]


def relations(pairs):
    """Summarize (arguments, target) pairs under any consistent leaf renaming.

    Each argument and target is (tuple of leaves, tree depth). Only equality
    of leaves matters. Compare both within each pair and across examples.
    """
    rows, seen, inputs, outputs = [], set(), [], []
    for args, (y, depth) in pairs:
        if not args:
            return None
        seen.add((y, depth))
        inputs.append({v for x, _ in args for v in x})
        outputs.append(set(y))
        signals = [_summary(x, k) + _relation(x, y) for x, k in args]
        if len(signals) == 1:
            stats = signals[0] * 2
        else:
            a = np.asarray(signals, dtype=float)
            stats = [*a.mean(0), *a.max(0)]
        rows.append([len(args), *_summary(y, depth), *stats])
    if not rows:
        return None
    a, b = set.union(*inputs), set.union(*outputs)
    left = [x - y for x, y in zip(inputs, outputs, strict=True)]
    right = [y - x for x, y in zip(inputs, outputs, strict=True)]
    shared = [x & y for x, y in zip(inputs, outputs, strict=True)]
    summary = [len(seen) / len(rows)]
    for column in (inputs, outputs, shared, left, right):
        summary.extend(_overlap(column))
    summary.extend(
        [a <= b, b <= a, len(a & b) / max(1, len(b)), len(a & b) / max(1, len(a))]
    )
    z = np.asarray(rows, dtype=float)
    mean = z.mean(0)
    return np.concatenate([summary, mean, np.sqrt(((z - mean) ** 2).mean(0))])
