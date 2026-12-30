"""Learn a simple streaming update from prefix answers that a caller already has.

The checks below can refute a proposal. They cannot certify an arbitrary
function, even on a finite alphabet. Retain the original function as a fallback.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate, chain
from random import Random


@dataclass(frozen=True)
class PrefixUpdate:
    """One selected symbol or one accumulated answer suffices as state."""

    operation: str
    values: dict

    def start(self, item):
        """Return (answer, selected item), or None outside the fitted alphabet."""
        if item not in self.values:
            return None
        return self.values[item], item

    def step(self, cursor, item):
        """Update an earlier cursor. A refusal propagates through the stream."""
        if cursor is None or item not in self.values:
            return None
        answer, old = cursor
        value = self.values[item]
        match self.operation:
            case "input/max":
                return self.start(max(old, item))
            case "input/min":
                return self.start(min(old, item))
            case "first":
                return cursor
            case "last":
                return value, item
            case "sum" | "join":
                return answer + value, item
            case "back":
                return value + answer, item
            case _:
                raise ValueError("Unknown prefix operation")

    def run(self, items):
        """Return all nonempty prefix answers, or None on an unknown symbol."""
        if isinstance(items, (tuple, list)):
            return self._batch(items)
        cursor = None
        result = []
        for item in items:
            cursor = self.start(item) if cursor is None else self.step(cursor, item)
            if cursor is None:
                return None
            result.append(cursor[0])
        return tuple(result)

    def _batch(self, items):
        if not items:
            return ()
        op, values = self.operation, self.values
        if op in ("input/max", "input/min", "first"):
            # An unseen symbol might never be selected. Reject it anyway.
            if not values.keys() >= set(items):
                return None
            if op == "first":
                return (values[items[0]],) * len(items)
            select = max if op == "input/max" else min
            return tuple(map(values.__getitem__, accumulate(items, select)))

        contributions = map(values.__getitem__, items)
        try:
            if op == "last":
                return tuple(contributions)
            if op in ("sum", "join"):
                return tuple(accumulate(contributions))
            if op == "back":
                return tuple(accumulate(contributions, lambda old, new: new + old))
        except KeyError:
            return None
        raise ValueError("Unknown prefix operation")

    def _known_final(self, items):
        """Each check is nonempty and consists only of known symbols."""
        match self.operation:
            case "first":
                return self.values[items[0]]
            case "last":
                return self.values[items[-1]]
            case "input/max":
                return self.values[max(items)]
            case "input/min":
                return self.values[min(items)]
            case "sum":
                return sum(self.values[x] for x in items)
            case "join" | "back":
                order = items if self.operation == "join" else reversed(items)
                return tuple(v for x in order for v in self.values[x])
            case _:
                raise ValueError("Unknown prefix operation")


def _change(op, earlier, answer):
    if earlier is None:
        return answer
    if op == "sum":
        return answer - earlier
    n = len(earlier)
    if not n:
        return answer
    if op == "join":
        return answer[n:] if answer[:n] == earlier else None
    return answer[:-n] if answer[-n:] == earlier else None


def _partner(a, order, values):
    # Prefer a neighbor whose contribution is different and observable.
    fallback = None
    for b in order:
        if values[b] != values[a]:
            if values[b]:
                return b
            if fallback is None:
                fallback = b
    return fallback if fallback is not None else next((b for b in order if b != a), a)


class PrefixPlan:
    """Share a set of requests and probe orders across multiple teachers.

    Use a small ordered alphabet of hashable symbols. The random preference
    orders take quadratic space in the alphabet size, once per plan.
    """

    def __init__(self, alphabet, histories, *, seed=0):
        self.alphabet = tuple(dict.fromkeys(alphabet))
        self.seed = seed
        rows = [tuple(h) for h in histories]
        items = tuple(chain.from_iterable(rows))
        if not items or not set(items).issubset(self.alphabet):
            raise ValueError("Expected nonempty evidence within the alphabet")
        self._keys = {
            "input/max": tuple(x for row in rows for x in accumulate(row, max)),
            "input/min": tuple(x for row in rows for x in accumulate(row, min)),
            "first": tuple(row[0] for row in rows for _ in row),
            "last": items,
        }
        self._starts = tuple(i == 0 for row in rows for i in range(len(row)))

    @cached_property
    def _orders(self):
        rng = Random(self.seed)
        orders = {}
        for a in self.alphabet:
            choices = list(self.alphabet)
            rng.shuffle(choices)
            orders[a] = choices
        return orders

    def _fit(self, replies):
        for op, keys in self._keys.items():
            values = {}
            if all(
                values.setdefault(k, v) == v for k, v in zip(keys, replies, strict=True)
            ):
                return op, values

        for op in ("sum",) if type(replies[0]) is int else ("join", "back"):
            values = {}
            earlier = None
            for start, k, v in zip(
                self._starts, self._keys["last"], replies, strict=True
            ):
                change = _change(op, None if start else earlier, v)
                if change is None or values.setdefault(k, change) != change:
                    break
                earlier = v
            else:
                return op, values
        return None

    def _checks(self, values):
        for a, order in self._orders.items():
            b = _partner(a, order, values)
            yield a, b
            yield (b,) * 16 + (a,) * 16

    def learn(self, answers, ask):
        """Fit the first consistent rule, check it, and return it or None.

        Flatten answers in history order, then prefix order, omitting the
        empty prefix. Use integers or tuples throughout. The callback gets
        a list of symbol tuples and returns one final answer per tuple.
        A missing answer (None) or failed check rejects the rule.
        """
        replies = tuple(answers)
        if len(replies) != len(self._starts):
            raise ValueError("Expected one answer for every nonempty prefix")
        kind = type(replies[0])
        if kind not in (int, tuple) or any(type(v) is not kind for v in replies):
            return None
        candidate = self._fit(replies)
        if candidate is None:
            return None
        op, values = candidate
        missing = [(a,) for a in self.alphabet if a not in values]
        if missing:
            for (a,), v in zip(missing, ask(missing), strict=True):
                if type(v) is not kind:
                    return None
                values[a] = v
        rule = PrefixUpdate(op, values)
        checks = list(self._checks(values))
        for h, v in zip(checks, ask(checks), strict=True):
            if type(v) is not kind or rule._known_final(h) != v:
                return None
        return rule
