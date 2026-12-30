"""Identify opaque operations by querying them on previously observed inputs.

An operation may have a new meaning. After distinguishing known behaviors,
optionally try to falsify the match. All planning uses the old observations.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

_MISSING = object()


def _key(value, kind):
    # Keep e.g. True and 1 distinct. None represents a failed call.
    return None if value is None else (kind(value), value)


class Match(NamedTuple):
    candidates: tuple
    asked: tuple[int, ...]


@dataclass
class _Leaf:
    names: tuple
    tests: list


@dataclass
class Plan:
    inputs: tuple
    _tree: object
    _kind: Callable

    def identify(self, call, *, checks=2):
        """Call with one tuple of operands per query. Return matches and queried indices.

        An empty tuple of candidates means no known behavior matched. Use
        checks=0 for closed-set recognition. Even a unique match has only
        been tested on the returned indices.
        """
        if checks not in (0, 1, 2) or type(checks) is not int:
            raise ValueError("expected zero, one or two checks")
        asked = []

        def ask(j):
            asked.append(j)
            return _key(call(self.inputs[j]), self._kind)

        node = self._tree
        while not isinstance(node, _Leaf):
            j, children = node
            node = children.get(ask(j))
            if node is None:
                return Match((), tuple(asked))
        for j, expected in node.tests[:checks]:
            if ask(j) != expected:
                return Match((), tuple(asked))
        return Match(node.names, tuple(asked))


def _compositions(sig, inputs, rows, unary):
    """Try a unary call after a known operation, or on one of its inputs."""
    values = {v for row in rows for v in row if v is not None}
    for kind, maps in unary.items():
        if not any(v[0] == kind for v in values):
            continue
        for lookup in maps:
            after = {
                v: lookup.get(v, _MISSING) if v[0] == kind else None for v in values
            }
            after[None] = None
            for row in rows:
                yield tuple(map(after.__getitem__, row))

    if len(sig) < 2:  # Unary pairs already appeared above.
        return
    indices = {xs: i for i, xs in enumerate(inputs)}
    for slot, kind in enumerate(sig):
        for lookup in unary.get(kind, ()):
            positions = []
            for xs in inputs:
                arg = lookup.get(xs[slot], _MISSING)
                if arg is _MISSING:
                    positions.append(_MISSING)
                elif arg is None or arg[0] != kind:
                    positions.append(None)
                else:
                    args = (*xs[:slot], arg, *xs[slot + 1 :])
                    positions.append(indices.get(args, _MISSING))
            for row in rows:
                yield tuple(row[j] if type(j) is int else j for j in positions)


def _tree(rows, alternatives):
    columns = range(len(next(iter(rows.values()))))
    diverse = sorted(columns, key=lambda j: -len({v[j] for v in rows.values()}))

    def split(names, unused, rivals):
        predicted = rows[names[0]]
        if all(rows[k] == predicted for k in names):
            tests = []
            for _ in range(min(2, len(unused))):
                # Prefer recorded disagreements. Break ties in panel order.
                counts = {
                    j: sum(
                        r[j] is not _MISSING and r[j] != predicted[j] for r in rivals
                    )
                    for j in unused
                }
                j = max(unused, key=counts.__getitem__)
                if not counts[j]:
                    j = next(k for k in diverse if k in unused)
                tests.append((j, predicted[j]))
                unused = [k for k in unused if k != j]
                rivals = [r for r in rivals if r[j] is _MISSING or r[j] == predicted[j]]
            return _Leaf(names, tests)

        def remaining(j):
            frequencies = Counter(rows[k][j] for k in names)
            return sum(n * n for n in frequencies.values())

        j = min(unused, key=remaining)
        branches = defaultdict(list)
        for k in names:
            branches[rows[k][j]].append(k)
        rest = [k for k in unused if k != j]
        # Predict a rival at a leaf only when its whole path was observed.
        surviving = defaultdict(list)
        for r in rivals:
            if r[j] in branches:
                surviving[r[j]].append(r)
        return j, {
            y: split(tuple(group), rest, surviving[y]) for y, group in branches.items()
        }

    return split(tuple(rows), list(columns), alternatives)


def build_plans(inputs, responses, *, strategy="diverse", kind=type):
    """Build a Plan per input signature.

    For each tuple of argument kinds, provide distinct operand tuples and a
    mapping from old operation names to responses in the same order. Inputs
    and responses must be hashable. Encode failure as None. Use kind(value)
    to map a value to its type label.

    'diverse' checks columns with many distinct responses. 'compose' also
    simulates changes by looking up intermediate values in the old tables.
    Neither strategy calls the old operations.
    """
    if strategy not in ("diverse", "compose"):
        raise ValueError("unknown challenge strategy")
    panels, tables, unary = {}, {}, {}
    for sig, observations in responses.items():
        panel = panels[sig] = tuple(tuple(xs) for xs in inputs[sig])
        if not panel or len(set(panel)) != len(panel) or not observations:
            raise ValueError("expected distinct inputs and a nonempty response table")
        for xs in panel:
            if any(x is None for x in xs) or tuple(map(kind, xs)) != tuple(sig):
                raise ValueError("operands do not match the signature")
        rows = tables[sig] = {
            k: tuple(_key(y, kind) for y in ys) for k, ys in observations.items()
        }
        if any(len(row) != len(panel) for row in rows.values()):
            raise ValueError("expected one response per input")
        if len(sig) == 1:
            keys = [_key(x, kind) for (x,) in panel]
            unary[sig[0]] = [
                dict(zip(keys, row, strict=True))
                for row in dict.fromkeys(rows.values())
            ]

    plans = {}
    for sig, rows in tables.items():
        alternatives = set()
        if strategy == "compose":
            args = [tuple(_key(x, kind) for x in xs) for xs in panels[sig]]
            alternatives.update(_compositions(sig, args, set(rows.values()), unary))
            alternatives.difference_update(rows.values())
        plans[sig] = Plan(panels[sig], _tree(rows, alternatives), kind)
    return plans
