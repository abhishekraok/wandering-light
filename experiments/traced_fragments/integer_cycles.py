"""Extend a learned integer update table by discovering cycles along its input axis."""

from dataclasses import replace
from itertools import pairwise

from .edit_state import EditMachine


def _cycle(rows, *, outward):
    # Keep destination names opaque. Each step predicts the change in every
    # emission and the state reached, including the one after initialization.
    steps = [
        tuple((v - u, dest) for (u, _), (v, dest) in zip(a, b, strict=True))
        for a, b in pairwise(rows)
    ]
    n = len(steps)
    best = None
    for p in range(1, n // 2 + 1):
        # Everything after the last mismatch repeats with period p.
        start = next(
            (i + 1 for i in range(n - p - 1, -1, -1) if steps[i] != steps[i + p]), 0
        )
        if start + 2 * p > n:
            continue
        if not outward and (
            start
            or any(a != b for (_, a), (_, b) in zip(rows[0], rows[p], strict=True))
        ):
            continue
        # Shortest description first, then shortest period.
        if best is None or (start + p, p) < best:
            best = start + p, p
            if not start:
                break
    if best is None:
        return None
    size, period = best
    return _jump(rows, size - period, period)


def _jump(rows, start, period):
    gain = tuple(
        y - x for (x, _), (y, _) in zip(rows[start], rows[start + period], strict=True)
    )

    def predict(j):
        # Use arrival states. A transient can end in a different
        # state from the one reached at the end of the first cycle.
        turns, pos = divmod(j - start - 1, period)
        row = rows[start + 1 + pos]
        return tuple((x + turns * d, q) for (x, q), d in zip(row, gain, strict=True))

    return predict


def extend_integers(machine: EditMachine, symbols) -> EditMachine | None:
    """Add symbols to an integer machine learned on a complete range -b to b.

    Fit one common cycle across zero or one growing out in each direction.
    No teacher calls are made. Returns None if neither fit is supported.
    A plateau or a change outside the training range can fool either fit.
    """
    extra = tuple(symbols)
    inputs = machine.initial.keys()
    if not inputs or any(type(x) is not int for x in (*inputs, *extra)):
        raise ValueError("expected integer symbols")
    b = len(inputs) // 2
    if inputs != set(range(-b, b + 1)):
        raise ValueError("expected a complete input interval centered on zero")
    states = range(len(machine.representatives))
    rows = [
        (machine.initial[x], *(machine.transitions[i, x] for i in states))
        for x in range(-b, b + 1)
    ]
    if any(type(v) is not int for row in rows for v, _ in row):
        raise ValueError("expected integer answers and changes")
    whole = _cycle(rows, outward=False)
    if whole is None:
        pos = _cycle(rows[b:], outward=True)
        neg = _cycle(rows[b::-1], outward=True)
        if pos is None or neg is None:
            return None

    initial = machine.initial.copy()
    edges = machine.transitions.copy()
    for x in set(extra) - inputs:
        if whole is not None:
            row = whole(x + b)
        elif x > 0:
            row = pos(x)
        else:
            row = neg(-x)
        initial[x] = row[0]
        for i, edge in enumerate(row[1:]):
            edges[i, x] = edge
    return replace(machine, initial=initial, transitions=edges)
