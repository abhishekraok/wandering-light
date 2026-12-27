"""Extract a linear state from integer answers to short continuations.

A state predicts the answer now and after each selected suffix. Linear
dependence on a finite table need not persist on unseen sequences.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import batched
from math import gcd, lcm


def _query(query, inputs, width):
    answers = query(inputs)
    if not isinstance(answers, Sequence) or len(answers) != len(inputs):
        raise ValueError("expected one answer per query")
    if None in answers:
        return None
    if any(type(x) is not int for x in answers):
        raise ValueError("expected integer answers")
    return tuple(batched(answers, width))


def _alphabet(symbols):
    alphabet = tuple(symbols)
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("expected a nonempty alphabet of distinct symbols")
    return alphabet


def _contexts(prefixes, suffixes):
    prefixes = tuple(map(tuple, prefixes))
    suffixes = tuple(map(tuple, suffixes))
    if not prefixes or not all(prefixes):
        raise ValueError("expected nonempty prefixes")
    if not suffixes or suffixes[0]:
        raise ValueError("expected the empty suffix first")
    return prefixes, suffixes


def identify(query, prefixes, suffixes, *, limit=6):
    """Select independent suffixes, starting with the answer itself.

    The query receives a list of symbol tuples and returns integers or None entries.
    Return None on incomplete observations, a zero first column or excessive rank.
    """
    prefixes, suffixes = _contexts(prefixes, suffixes)
    rows = _query(query, [p + s for p in prefixes for s in suffixes], len(suffixes))
    if rows is None:
        return None

    # Each stored column vanishes at all earlier pivots. Eliminate without
    # permuting the rows, so ties always use the earliest remaining prefix.
    indices, columns, pivots = [], [], []
    for j, column in enumerate(zip(*rows, strict=True)):
        v = list(column)
        for i, pivot in zip(indices, pivots, strict=True):
            if v[i]:
                a, b = pivot[i], v[i]
                v = [a * x - b * y for x, y in zip(v, pivot, strict=True)]
        i = next((k for k, value in enumerate(v) if value), None)
        if i is None:
            if j == 0:
                return None
            continue
        if len(indices) >= limit:
            return None
        indices.append(i)
        columns.append(j)
        scale = gcd(*v)
        pivots.append([x // scale for x in v])
    return Basis(
        tuple(prefixes[i] for i in indices),
        tuple(suffixes[j] for j in columns),
        tuple(tuple(rows[i][j] for j in columns) for i in indices),
    )


@dataclass(frozen=True)
class Basis:
    prefixes: tuple
    suffixes: tuple
    matrix: tuple

    def responses(self, query, alphabet):
        """Return one column per (prefix, suffix), with symbols down each column.

        The empty prefix comes first for initialization, then the selected
        prefixes in pivot order. The suffix varies faster than the prefix.
        """
        alphabet = _alphabet(alphabet)
        inputs = [
            (*p, x, *s)
            for p in ((), *self.prefixes)
            for s in self.suffixes
            for x in alphabet
        ]
        return _query(query, inputs, len(alphabet))

    def reproduced_by(self, machine):
        """Check the pivot grid by running the machine, without calling the teacher.

        A discrepancy refutes the fit. Agreement does not cover other inputs.
        """
        if machine is None:
            return False
        for prefix, row in zip(self.prefixes, self.matrix, strict=True):
            for suffix, target in zip(self.suffixes, row, strict=True):
                answers = machine.run(prefix + suffix)
                if answers is None or answers[-1] != target:
                    return False
        return True

    def compile(self, alphabet, responses):
        """Accept measured or predicted response columns. Missing values fail."""
        alphabet = _alphabet(alphabet)
        if responses is None:
            return None
        n = len(self.matrix)
        columns = tuple(responses)
        if len(columns) != n * (n + 1):
            raise ValueError("wrong number of response columns")
        if any(
            c is not None and (not isinstance(c, Sequence) or len(c) != len(alphabet))
            for c in columns
        ):
            raise ValueError("expected one entry per symbol in each column")
        if any(c is None or None in c for c in columns):
            return None
        if any(type(x) is not int for c in columns for x in c):
            raise ValueError("expected integer responses")
        rules = {}
        by_symbol = zip(*columns, strict=True)
        for symbol, values in zip(alphabet, by_symbol, strict=True):
            matrix = batched(values[n:], n)
            rules[symbol] = values[:n], _step(self.matrix, matrix)
        return Machine(rules)


def _step(basis, matrix):
    """Solve H T = d M and store the columns of T and positive denominator d."""
    n = len(basis)
    rows = [list(map(Fraction, [*h, *m])) for h, m in zip(basis, matrix, strict=True)]
    for i in range(n):
        k = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[k] = rows[k], rows[i]
        pivot = rows[i][i]
        rows[i] = [x / pivot for x in rows[i]]
        for k, row in enumerate(rows):
            a = row[i]
            if k != i and a:
                rows[k] = [x - a * y for x, y in zip(row, rows[i], strict=True)]
    solution = [row[n:] for row in rows]
    d = lcm(*(x.denominator for row in solution for x in row))
    columns = zip(*solution, strict=True)
    return tuple(tuple(int(x * d) for x in column) for column in columns), d


@dataclass(frozen=True)
class Machine:
    rules: dict

    def run(self, sequence):
        """Predict every nonempty prefix, or return None if any step fails."""
        answers = []
        state = None
        for symbol in sequence:
            if symbol not in self.rules:
                return None
            initial, (columns, d) = self.rules[symbol]
            if state is None:
                state = initial
            else:
                values = []
                for col in columns:
                    dot = sum(x * y for x, y in zip(state, col, strict=True))
                    value, remainder = divmod(dot, d)
                    if remainder:
                        return None
                    values.append(value)
                state = values
            answers.append(state[0])
        return tuple(answers)
