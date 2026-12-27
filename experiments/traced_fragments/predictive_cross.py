"""Choose histories and continuations by testing a partially observed table."""

from itertools import chain, islice, product
from random import Random

from .predictive import Basis, Machine, _contexts, _query
from .predictive_shared import _apply


def _matchings(height, width, seed):
    """Pair each row with a nonempty suffix twice, cycling the shorter axis."""
    rng = Random(seed)
    if width > 1:
        for _ in range(2):
            columns = list(range(1, width))
            rng.shuffle(columns)
            for i in range(max(height, len(columns))):
                yield i % height, columns[i % len(columns)]


def _representatives(indices, signature):
    first = {}
    for i in indices:
        first.setdefault(signature(i), i)
    return first.values()


def identify_sparse(query, prefixes, suffixes, *, seed=0, limit=6):
    """Propose a Basis from a subset of the questions used by identify.

    A wrong prediction supplies both a new history and a continuation to
    predict. After two random matchings, test combinations of distinct
    observations, subject to the same extra question budget. An interaction
    outside the probes can still be missed. Validate on independent examples.

    Return None for missing observations, an all-zero answer column or a
    detected rank above limit. The teacher must return integers or None.
    """
    prefixes, suffixes = _contexts(prefixes, suffixes)
    rows, cols = range(len(prefixes)), range(len(suffixes))
    answers = {}
    updates = []
    left, right = [], []

    def ask(cells):
        fresh = list(dict.fromkeys(cell for cell in cells if cell not in answers))
        if not fresh:
            return True
        values = _query(
            query, [prefixes[i] + suffixes[j] for i, j in fresh], len(fresh)
        )
        if values is None:
            return False
        if any(type(x) is not int for x in values[0]):
            raise ValueError("expected integer responses")
        answers.update(zip(fresh, values[0], strict=True))
        return True

    def residual(i, j):
        # Fraction-free elimination. The value is a bordered minor of
        # the current pivot matrix, so the previous pivot divides exactly.
        x, previous = answers[i, j], 1
        for pivot, column, row in updates:
            x = (pivot * x - column[i] * row[j]) // previous
            previous = pivot
        return x

    def interactions():
        histories = _representatives(
            rows, lambda i: tuple(answers[i, j] for j in right)
        )
        tests = _representatives(cols, lambda j: tuple(answers[i, j] for i in left))
        return (c for c in product(histories, tests) if c not in answers)

    if not ask((i, 0) for i in rows):
        return None
    choice = next(((i, 0) for i in rows if answers[i, 0]), None)
    if choice is None:
        return None

    probes = list(_matchings(len(rows), len(cols), seed))
    budget = len(probes)
    while choice is not None:
        if len(left) >= limit:
            return None
        i, j = choice
        if not ask(chain(((i, k) for k in cols), ((k, j) for k in rows))):
            return None
        left.append(i)
        right.append(j)
        column = [residual(k, j) for k in rows]
        row = [residual(i, k) for k in cols]
        updates.append((column[i], column, row))
        if len(left) == 1 and not ask(probes):
            return None
        choice = next((c for c in probes if residual(*c)), None)
        if choice is None and budget:
            extra = list(islice(interactions(), budget + 1))
            if len(extra) > budget:
                break
            if not ask(extra):
                return None
            budget -= len(extra)
            probes.extend(extra)
            choice = next((c for c in extra if residual(*c)), None)
    return Basis(
        tuple(prefixes[i] for i in left),
        tuple(suffixes[j] for j in right),
        tuple(tuple(answers[i, j] for j in right) for i in left),
    )


def consistent_coordinates(basis: Basis, machine: Machine | None):
    """Check the claimed meanings of a predictive machine's coordinates.

    Each selected prefix must produce its observed row. Each continuation
    must recover its own coordinate as the answer for any starting state.
    The latter is a rational identity. Use basis.reproduced_by(machine)
    to check that the interpreter can run the grid with integer states.
    Neither check guarantees correct answers on new sequences.
    """
    if machine is None:
        return False
    for prefix, row in zip(basis.prefixes, basis.matrix, strict=True):
        state = None
        for symbol in prefix:
            if symbol not in machine.rules:
                return False
            initial, transition = machine.rules[symbol]
            state = initial if state is None else _apply(state, transition)
            if state is None:
                return False
        if state != row:
            return False

    # For suffix s in position j, T_s e_0 = e_j. Start with the readout
    # column and multiply from the last symbol back to the first.
    n = len(basis.matrix)
    for j, suffix in enumerate(basis.suffixes):
        readout = (1,) + (0,) * (n - 1)
        scale = 1
        for symbol in reversed(suffix):
            if symbol not in machine.rules:
                return False
            columns, d = machine.rules[symbol][1]
            readout = tuple(
                sum(a * b for a, b in zip(row, readout, strict=True))
                for row in zip(*columns, strict=True)
            )
            scale *= d
        if any(x != (scale if i == j else 0) for i, x in enumerate(readout)):
            return False
    return True
