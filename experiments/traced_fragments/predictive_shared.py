"""Share reachable predictions of frozen linear machines over a fixed alphabet.

The reduction preserves the rational systems on this alphabet. Integer execution
rejects a fraction in a retained state or readout. A discarded hidden coordinate
could have made an original Machine fail even when the reduced run succeeds.
"""

from bisect import insort
from collections import deque
from dataclasses import dataclass
from math import gcd, lcm

from .predictive import Machine, _alphabet, _step


def _insert(span, row):
    """Keep integer echelon rows, ordered by their first nonzero coordinate."""
    v = list(row)
    for i, pivot in span:
        if v[i]:
            a, b = pivot[i], v[i]
            v = [a * x - b * y for x, y in zip(v, pivot, strict=True)]
    i = next((k for k, x in enumerate(v) if x), None)
    if i is None:
        return False
    scale = gcd(*v)
    insort(span, (i, tuple(x // scale for x in v)))
    return True


def _joint(machines, alphabet, coords):
    """Lift each block-diagonal update to sparse columns with one denominator."""
    indices = {c: j for j, c in enumerate(coords)}
    rules = {}
    for symbol in alphabet:
        if any(symbol not in m.rules for m in machines):
            raise ValueError("every machine must cover the alphabet")
        blocks = [m.rules[symbol] for m in machines]
        d = lcm(*(step[1] for _, step in blocks))
        first, columns = [], []
        for i, j in coords:
            if i is None:
                first.append(1)
                columns.append(((0, d),))
                continue
            initial, (matrix, divisor) = blocks[i]
            first.append(initial[j])
            columns.append(
                tuple(
                    (indices[i, k], a * (d // divisor))
                    for k, a in enumerate(matrix[j])
                    if a
                )
            )
        rules[symbol] = tuple(first), (columns, d)
    return rules


def _reachable(rules):
    """Breadth first over independent histories. Keep scaling for teaching."""
    span, witnesses = [], []
    queue = deque([((), None, 1)])
    while queue:
        history, row, scale = queue.popleft()
        for symbol, (first, (columns, d)) in rules.items():
            if row is None:
                values = first
            else:
                values = tuple(sum(row[i] * a for i, a in col) for col in columns)
            if _insert(span, values):
                item = ((*history, symbol), values, 1 if row is None else scale * d)
                witnesses.append(item)
                queue.append(item)
    return tuple(i for i, _ in span), witnesses


def _combine(decoder, columns, denominator=1):
    """Convert sparse linear forms on the decoded row into dense state columns."""
    weights, scale = decoder
    n = len(weights[0]) if weights else 0
    result = tuple(
        tuple(sum(weights[i][j] * a for i, a in col) for j in range(n))
        for col in columns
    )
    d = scale * denominator
    common = gcd(d, *(x for col in result for x in col))
    return tuple(tuple(x // common for x in col) for col in result), d // common


def share(machines: tuple[Machine, ...], alphabet, *, constant=False):
    """Keep independent coordinates, preferring answers, then hidden predictions.

    The order of the alphabet determines witness order. Symbols outside it
    are unavailable, even if all input machines know them. With constant=True,
    keep a leading one so a learned answer can include an intercept.
    """
    machines, alphabet = tuple(machines), _alphabet(alphabet)
    if not machines or any(not m.rules for m in machines):
        raise ValueError("expected machines covering the alphabet")
    sizes = [len(next(iter(m.rules.values()))[0]) for m in machines]
    coords = [(None, -1)] if constant else []
    for j in range(max(sizes)):
        coords.extend((i, j) for i, size in enumerate(sizes) if j < size)
    rules = _joint(machines, alphabet, coords)
    keep, witnesses = _reachable(rules)

    # H is the witness table on retained coordinates. Solve once for both
    # the full decoder and the map from arbitrary witness labels to weights.
    # Each integer row represents the true state times its history's scale.
    paths = tuple(path for path, _, _ in witnesses)
    basis = [tuple(row[j] for j in keep) for _, row, _ in witnesses]
    targets = [
        (*row, *(scale if i == j else 0 for j in range(len(keep))))
        for i, (_, row, scale) in enumerate(witnesses)
    ]
    columns, d = _step(basis, targets)
    # A zero span decodes every original coordinate to zero.
    decoder = (columns[: len(coords)] or ((),) * len(coords), d)
    fit = columns[len(coords) :], d
    compact = {}
    for symbol, (first, (matrix, divisor)) in rules.items():
        step = _combine(decoder, (matrix[i] for i in keep), divisor)
        compact[symbol] = tuple(first[i] for i in keep), step
    start = 1 if constant else 0
    answer_ids = range(start, start + len(machines))
    outputs = _combine(decoder, [((i, 1),) for i in answer_ids])
    return Shared(compact, outputs, tuple(coords[i] for i in keep), paths, fit)


def _apply(state, transform):
    columns, d = transform
    result = []
    for col in columns:
        value, remainder = divmod(
            sum(x * y for x, y in zip(state, col, strict=True)), d
        )
        if remainder:
            return None
        result.append(value)
    return tuple(result)


def _run(rules, readout, sequence):
    """Return one answer tuple per prefix, or None on any failed step."""
    result = []
    state = None
    for symbol in sequence:
        if symbol not in rules:
            return None
        first, step = rules[symbol]
        state = first if state is None else _apply(state, step)
        if state is None or (answers := _apply(state, readout)) is None:
            return None
        result.append(answers)
    return tuple(result)


@dataclass(frozen=True)
class Shared:
    """Coordinate ids are (machine, slot), with (None, -1) for the constant.

    Slot zero is the current answer. Rules and readout use the Machine
    convention of (integer columns, divisor). Output order follows the donors.
    """

    rules: dict
    readout: tuple
    coordinates: tuple
    histories: tuple
    _fit: tuple

    def run(self, sequence):
        """Return one answer tuple per prefix, or None on any failed step."""
        return _run(self.rules, self.readout, sequence)

    def teach(self, labels):
        """Fit a scalar answer in histories order, or None for missing labels.

        Any complete set of integer labels can be interpolated. Predicting a
        new teacher requires its answer to be linear on the retained state.
        """
        labels = tuple(labels)
        if len(labels) != len(self.histories):
            raise ValueError("expected one label per witness")
        if None in labels:
            return None
        if any(type(y) is not int for y in labels):
            raise ValueError("expected integer labels")
        readout = _combine(self._fit, [tuple(enumerate(labels))])
        return Answer(self.rules, readout)


@dataclass(frozen=True)
class Answer:
    """A new scalar prediction using the original shared transitions."""

    rules: dict
    readout: tuple

    def run(self, sequence):
        result = _run(self.rules, self.readout, sequence)
        return None if result is None else tuple(row[0] for row in result)
