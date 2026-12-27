"""Learn which short questions to ask when a symbol is first encountered."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

from .predictive import Basis, _alphabet, _query, _step
from .predictive_shared import _insert


def _symbols(alphabet, numeric):
    xs = _alphabet(alphabet)
    if numeric and any(type(x) is not int for x in xs):
        raise ValueError("numeric plans require integer symbols")
    return xs


@dataclass(frozen=True)
class SymbolQueries:
    """Selected (prefix, suffix) pairs and an exact linear reconstruction."""

    contexts: tuple
    numeric: bool
    coefficients: tuple
    denominator: int

    def responses(self, query, alphabet):
        """Predict a table for Basis.compile, or None on missing or fractional data."""
        xs = _symbols(alphabet, self.numeric)
        columns = [(1,) * len(xs)]
        if self.numeric:
            columns.append(xs)
        if self.contexts:
            rows = [(*p, x, *s) for p, s in self.contexts for x in xs]
            measured = _query(query, rows, len(xs))
            if measured is None:
                return None
            columns.extend(measured)
        result = []
        for weights in self.coefficients:
            values = []
            for row in zip(*columns, strict=True):
                total = sum(w * v for w, v in zip(weights, row, strict=True))
                value, remainder = divmod(total, self.denominator)
                if remainder:
                    return None
                values.append(value)
            result.append(tuple(values))
        return tuple(result)


def plan_queries(basis: Basis, alphabet, responses, *, numeric=False):
    """Fit on familiar symbols, preferring questions with shorter contexts.

    Supply basis.responses(query, alphabet). Every plan can use a constant,
    and numeric=True also gives it the integer symbol. Linear relations can
    fail on unseen symbols, even when all predictions are integers. Check on
    independent sequences before trusting the resulting machine.
    """
    xs = _symbols(alphabet, numeric)
    contexts = list(product(((), *basis.prefixes), basis.suffixes))
    if responses is None:
        return None
    table = tuple(responses)
    if len(table) != len(contexts):
        raise ValueError("wrong number of response columns")
    for column in table:
        if column is None:
            return None
        if not isinstance(column, Sequence) or len(column) != len(xs):
            raise ValueError("expected one response per symbol")
        if None in column:
            return None
        if any(type(y) is not int for y in column):
            raise ValueError("expected integer responses")

    # Choose columns and pivot symbols. The resulting square submatrix
    # determines how to reconstruct every response in its original order.
    span = []
    columns = [(1,) * len(xs)]
    _insert(span, columns[0])
    use_symbol = numeric and _insert(span, xs)
    if use_symbol:
        columns.append(xs)
    selected = []

    def length(i):
        p, s = contexts[i]
        return len(p) + len(s)

    for i in sorted(range(len(table)), key=length):
        if _insert(span, table[i]):
            columns.append(table[i])
            selected.append(contexts[i])

    def pivots(data):
        return [[c[i] for c in data] for i, _ in span]

    coefficients, d = _step(pivots(columns), pivots(table))
    return SymbolQueries(tuple(selected), use_symbol, coefficients, d)
