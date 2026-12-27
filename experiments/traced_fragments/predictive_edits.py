"""Change an item anywhere in a nonempty stream using only its final state.

The algebra is exact over the rationals on the supplied machine's alphabet.
It does not certify the original teacher or guarantee integral predictions.
Execution rejects fractional states, so a successful edit need not imply
that every intermediate prefix of a fresh run would pass.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

from .predictive import Machine, _step
from .predictive_shared import _apply, _insert


def _multiply(row, columns):
    return tuple(sum(x * y for x, y in zip(row, col, strict=True)) for col in columns)


def _product(left, right):
    return tuple(_multiply(row, right) for row in zip(*left, strict=True))


def reversible(machine: Machine):
    """Return an editor if invertible, commuting updates share one empty state.

    For singleton state s and symbol transition T, the implied empty row is
    s T⁻¹. When this row is common, every history is its product with one
    transition per item. Commutation lets us cancel any one of them at the end.
    """
    if not machine.rules:
        return None
    inverse, span, generators = {}, [], []
    empty = None
    for symbol, (first, (columns, d)) in machine.rules.items():
        n = len(first)
        eye = tuple(tuple(d * (i == j) for j in range(n)) for i in range(n))
        # Solving against the columns solves the transposed system. Turn
        # the solution columns back into columns of the untransposed inverse.
        try:
            rows, divisor = _step(columns, eye)
        except StopIteration:
            return None
        undo = tuple(zip(*rows, strict=True))
        inverse[symbol] = undo, divisor
        start = tuple(Fraction(x, divisor) for x in _multiply(first, undo))
        if empty is None:
            empty = start
        elif empty != start:
            return None

        # The commutator is bilinear. Checking a basis of numerator matrices
        # suffices for all transitions, including their rational scalings.
        if _insert(span, chain.from_iterable(columns)):
            if any(_product(m, columns) != _product(columns, m) for m in generators):
                return None
            generators.append(columns)
    return Editor(machine.rules, inverse, empty, len(generators))


@dataclass(frozen=True)
class Editor:
    """Rules and inverses use Machine's integer columns and positive divisors.

    empty is the implied rational starting row. operators is the rank of the
    transition span. The editor keeps no stream or position information.
    """

    rules: dict
    inverse: dict
    empty: tuple
    operators: int

    def start(self, sequence):
        """Return the full final state, or None on empty input or a failed step."""
        state = None
        for symbol in sequence:
            if symbol not in self.rules:
                return None
            first, step = self.rules[symbol]
            state = tuple(first) if state is None else _apply(state, step)
            if state is None:
                return None
        return state

    def replace(self, state, old, new):
        """Replace one occurrence. The caller must know that old is present."""
        if not state or old not in self.inverse or new not in self.rules:
            return None
        undo, scale = self.inverse[old]
        columns, d = self.rules[new][1]
        # Divide only after both products. Undoing a singleton can expose a
        # fractional empty state even when the replacement is integral.
        return _apply(_multiply(state, undo), (columns, scale * d))
