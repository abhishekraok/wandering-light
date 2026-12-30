"""Infer shared functions from answers to whole call trees.

A call site can use any implementation still allowed for its name. For each
observed answer, retain all ways to produce it and pass restrictions to the
other callers. This is local consistency. Two uses of the same name can still
rely on different alternatives in a surviving proof. With a consistent teacher
a singleton is sound, but some globally impossible choices can remain.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod


class Call:
    """A named function applied to literal inputs or other calls."""

    def __init__(self, name, *args):
        self.name = name
        self.args = args


def _reachable(edges, root):
    # Edges are (result ID, site, implementation, argument IDs), children first.
    needed = {root}
    for edge in reversed(edges):
        head, _, _, children = edge
        if head in needed:
            needed.update(children)
            yield edge


@dataclass(eq=False)
class _Caller:
    """A packed set of alternatives. Each result ID belongs to just one site."""

    names: tuple
    edges: list

    def project(self, menus):
        counts = {0: 1}  # Literal arguments need no decisions.
        viable = []
        for edge in self.edges:
            head, site, fn, children = edge
            if fn not in menus[self.names[site]]:
                continue
            ways = prod(counts.get(c, 0) for c in children)
            if ways:
                counts[head] = counts.get(head, 0) + ways
                viable.append(edge)
        root = self.edges[-1][0]
        if root not in counts:
            raise ValueError("incompatible observations")
        options = [set() for _ in self.names]
        for _, site, fn, _ in _reachable(viable, root):
            options[site].add(fn)
        return options, counts[root]


class Choices:
    """Learn from deterministic, side-effect-free candidate functions.

    Provide {name: iterable of callables}. Names, functions and values must be
    hashable. Equal values must be interchangeable for every downstream call.
    A function can return NotImplemented to reject arguments. Each observation
    can only remove choices, so noisy or changing targets need a separate fit.
    """

    def __init__(self, candidates):
        self._menus = {name: frozenset(fs) for name, fs in candidates.items()}
        if not all(self._menus.values()):
            raise ValueError("a function needs at least one candidate")
        self._uses = defaultdict(set)

    def options(self, name):
        """Return the surviving implementations of this function."""
        return self._menus[name]

    def resolved(self):
        """Return the functions ready for direct use, omitting ambiguous names."""
        return {k: next(iter(fs)) for k, fs in self._menus.items() if len(fs) == 1}

    def observe(self, call: Call, answer, *, limit: int | None = None) -> int:
        """Narrow the choices and return the number of candidate executions.

        Raise ValueError on a detected contradiction and TimeoutError if the
        next execution would exceed the limit. On failure nothing is learned.
        """
        names = []
        edges = []
        attempts = last = 0

        def run(term):
            nonlocal last, attempts
            if not isinstance(term, Call):
                return {term: 0}
            inputs = [run(child) for child in term.args]
            site = len(names)
            names.append(term.name)
            results = {}
            for args in product(*inputs):
                children = tuple(
                    values[arg] for values, arg in zip(inputs, args, strict=True)
                )
                for fn in self.options(term.name):
                    if limit is not None and attempts >= limit:
                        raise TimeoutError("candidate execution limit reached")
                    attempts += 1
                    value = fn(*args)
                    if value is NotImplemented:
                        continue
                    if value not in results:
                        last += 1
                        results[value] = last
                    edges.append((results[value], site, fn, children))
            return results

        if not isinstance(call, Call):
            raise TypeError("expected a Call")
        results = run(call)
        if answer not in results:
            raise ValueError("no choices give this answer")
        live = list(_reachable(edges, results[answer]))
        live.reverse()
        self._learn(_Caller(tuple(names), live))
        return attempts

    def _learn(self, new):
        # Stage the changes so even a contradiction in an earlier caller is atomic.
        menus = self._menus.copy()
        pending = {new}
        forget = set()
        while pending:
            caller = pending.pop()
            if caller in forget:
                continue
            allowed, count = caller.project(menus)
            changed = False
            for name, choices in zip(caller.names, allowed, strict=True):
                smaller = menus[name].intersection(choices)
                if not smaller:
                    raise ValueError("incompatible uses of one function")
                if smaller != menus[name]:
                    menus[name] = smaller
                    changed = True
                    pending.update(self._uses.get(name, ()))
                    if name in new.names:
                        pending.add(new)
            # For a deterministic tree each assignment has at most one derivation.
            # If all combinations work, every future subset also works.
            if not changed and count == prod(len(menus[n]) for n in caller.names):
                forget.add(caller)

        self._menus = menus
        for name in new.names:
            self._uses[name].add(new)
        for caller in forget:
            for name in set(caller.names):
                self._uses[name].remove(caller)
