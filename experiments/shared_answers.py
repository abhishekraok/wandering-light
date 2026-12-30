"""Learn to derive some answers in a batch from other answers or the request.

For deterministic functions on integer sequences or strings. Each returns an
integer, a string, or None for a refusal. A passing rule is a conjecture:
unseen inputs can give wrong answers, including silent changes to refusals.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from operator import neg
from typing import Literal, NamedTuple


def _unique(x):
    return "".join(dict.fromkeys(x)) if type(x) is str else tuple(dict.fromkeys(x))


_STEPS = {
    "identity": lambda x: x,
    "neg": neg,
    "abs": abs,
    "inc": lambda x: x + 1,
    "dec": lambda x: x - 1,
    "double": lambda x: x + x,
    "square": lambda x: x * x,
    "length": len,
    "reverse": lambda x: x[::-1],
    "sort": lambda x: "".join(sorted(x)) if type(x) is str else tuple(sorted(x)),
    "unique": _unique,
    "tail": lambda x: x[1:],
    "init": lambda x: x[:-1],
    "first": lambda x: x[0] if x else None,
    "last": lambda x: x[-1] if x else None,
    "min": lambda x: min(x, default=None),
    "max": lambda x: max(x, default=None),
    "sum": sum,
}
_SEQUENCE = ("length", "reverse", "sort", "unique", "tail", "init")
_OPTIONS = {
    int: ("neg", "abs", "inc", "dec", "double", "square"),
    str: _SEQUENCE,
    tuple: (*_SEQUENCE, "first", "last", "min", "max", "sum"),
}


def challenges(menu, budget):
    """Round-robin from shortest to longest, then inward, largest magnitudes first.

    Break ties in menu order. Supply legal inputs, e.g. tuples of integers or
    strings. A text symbol's magnitude is its code point.
    """
    if budget < 0:
        raise ValueError("negative challenge budget")
    groups = defaultdict(list)
    for x in dict.fromkeys(menu):
        values = map(ord, x) if type(x) is str else x
        groups[len(x)].append((max(map(abs, values), default=0), x))
    sizes = deque(sorted(groups))
    queues = deque()
    while sizes:
        n = sizes.pop() if len(queues) % 2 else sizes.popleft()
        queues.append(deque(x for _, x in sorted(groups[n], key=lambda pair: -pair[0])))
    selected = []
    while queues and len(selected) < budget:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


class Link(NamedTuple):
    source: int | Literal["input", "codes"]
    steps: tuple[str, ...]

    def function(self):
        first, *rest = map(_STEPS.__getitem__, self.steps)
        if not rest:
            return first
        (second,) = rest

        def apply(x):
            v = first(x)
            return None if v is None else second(v)

        return apply


def _schedule(edges, free):
    """Minimum direct calls for this graph with equal call costs.

    A component needs one call if nothing outside it can supply an answer.
    Connect all reachable children to these roots or to the input.
    """
    reach = [(1 << j) | sum(1 << k for k in row) for j, row in enumerate(edges)]
    for j, children in enumerate(reach):
        for i, mask in enumerate(reach):
            if mask & (1 << j):
                reach[i] |= children
    covered = 0
    for j in free:
        covered |= reach[j]
    roots = []
    for j, children in enumerate(reach):
        if covered & (1 << j):
            continue
        if any(mask >> j & 1 and not children >> i & 1 for i, mask in enumerate(reach)):
            continue
        roots.append(j)
        covered |= children

    plan = dict(free)
    queue = deque([*sorted(free), *roots])
    seen = set(queue)
    while queue:
        i = queue.popleft()
        for j, step in edges[i].items():
            if j not in seen:
                seen.add(j)
                plan[j] = Link(i, (step,))
                queue.append(j)
    return plan


def _images(xs):
    for name in _OPTIONS[type(xs[0])]:
        values = tuple(map(_STEPS[name], xs))
        if None not in values:
            yield name, values


def _propose(inputs, columns):
    targets = defaultdict(list)
    for j, values in enumerate(columns):
        if None not in values and len(set(values)) > 1:
            targets[values].append(j)
    free = {}
    for source, xs in inputs.items():
        for op, vals in [("identity", xs), *_images(xs)]:
            for j in targets.get(vals, ()):
                free.setdefault(j, Link(source, (op,)))
    for source, xs in inputs.items():
        for op, vals in _images(xs):
            for name, ys in _images(vals):
                for j in targets.get(ys, ()):
                    free.setdefault(j, Link(source, (op, name)))
    edges = [{} for _ in columns]
    for i, xs in enumerate(columns):
        if xs not in targets:
            continue
        for name, ys in [("identity", xs), *_images(xs)]:
            for j in targets.get(ys, ()):
                if i != j:
                    edges[i].setdefault(j, name)
    return _schedule(edges, free)


@dataclass(frozen=True)
class Plan:
    """Entries in evaluation order. A missing link requests the original column."""

    order: tuple[tuple[int, Link | None], ...]

    def run(self, rows, call, *, allowed=None):
        """Return columns in original order and the number of fallback calls by row.

        call(j, rows) returns one output per input for function j. Use allowed(j, y)
        to force direct execution for predictions outside a known interface limit.
        """
        answers = [None] * len(self.order)
        sources = {"input": rows}
        retries = 0
        for j, link in self.order:
            if link is None:
                column = call(j, rows)
            else:
                source = link.source
                if source == "codes" and source not in sources:
                    sources[source] = [tuple(map(ord, x)) for x in rows]
                xs = answers[source] if type(source) is int else sources[source]
                fn = link.function()
                column = [fn(x) if x is not None else None for x in xs]
                if allowed is not None or None in column:
                    missing = [
                        i
                        for i, y in enumerate(column)
                        if y is None or (allowed is not None and not allowed(j, y))
                    ]
                    if missing:
                        values = call(j, [rows[i] for i in missing])
                        for i, value in zip(missing, values, strict=True):
                            column[i] = value
                        retries += len(missing)
            if len(column) != len(rows):
                raise ValueError("one answer per request required")
            answers[j] = column
        return answers, retries


def learn(rows, columns, *, screen=16):
    """Propose on the first screen rows and validate on all remaining rows.

    Append any challenge inputs and their direct answers after the first batch.
    Provide homogeneous strings or tuples of integers and one output column per
    function. Each column has a fixed result type (int or str), plus refusals.
    """
    if not 1 <= screen < len(rows):
        raise ValueError("need a proposal batch and separate validation rows")
    if any(len(c) != len(rows) for c in columns):
        raise ValueError("unequal column lengths")
    for c in columns:
        kinds = {type(x) for x in c if x is not None}
        if len(kinds) > 1 or not kinds <= {int, str}:
            raise ValueError("each function must return integers or strings")
    kind = type(rows[0])
    if kind not in (str, tuple) or any(type(x) is not kind for x in rows):
        raise ValueError("expected strings or tuples of integers")
    if kind is tuple and any(type(y) is not int for x in rows for y in x):
        raise ValueError("expected integer items")
    inputs = {"input": rows}
    if type(rows[0]) is str:
        inputs = {"codes": [tuple(map(ord, x)) for x in rows], **inputs}
    proposed = _propose(
        {k: tuple(xs[:screen]) for k, xs in inputs.items()},
        [tuple(c[:screen]) for c in columns],
    )
    original = [(j, None) for j in range(len(columns)) if j not in proposed]
    ordered = []
    for j, link in proposed.items():
        i = link.source
        xs = columns[i] if type(i) is int else inputs[i]
        f = link.function()
        if all(
            x is not None and y is not None and f(x) == y
            for x, y in zip(xs[screen:], columns[j][screen:], strict=True)
        ):
            ordered.append((j, link))
        else:
            original.append((j, None))
    return Plan(tuple(original + ordered))
