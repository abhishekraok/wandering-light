"""Infer shared functions from answers to whole call trees.

A call site can use any implementation still allowed for its name. For each
observed answer, retain all ways to produce it and pass restrictions to the
other callers. This is local consistency. Two uses of the same name can still
rely on different alternatives in a surviving proof. With a consistent teacher
a singleton is sound, but some globally impossible choices can remain.
"""

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, product
from math import factorial, prod


def _check_counts(counts):
    if not counts or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("expected positive integer call counts")


def lesson_order(profiles, options, *, input_counts=None, max_arity=2):
    """Yield profile indices, trying the fewest remaining combinations first.

    Supply {name: count} mappings and a function like Choices.options.
    Update the learner between iterations. Options may only shrink. Each
    profile is tried at most once. Skip it if all its names are now known.
    Assume consistent answers. Skipped profiles are never validated.

    A profile with n calls gets a score of n! times the product of the
    remaining menu sizes at the n sites. To allow for different input widths,
    supply the number of available inputs per profile and the maximum arity
    of a candidate function. Weight by possible input assignments for the
    largest number of leaves. Ignore types and repeated values. Input order
    breaks ties.
    """
    profiles = list(profiles)
    if type(max_arity) is not int or max_arity < 0:
        raise ValueError("expected a nonnegative maximum arity")
    if input_counts is None:
        input_counts = [1] * len(profiles)
    uses = defaultdict(set)
    weights = []
    for j, (counts, width) in enumerate(zip(profiles, input_counts, strict=True)):
        _check_counts(counts)
        if type(width) is not int or width < 0:
            raise ValueError("expected nonnegative input counts")
        n = sum(counts.values())
        # Each call after the root consumes a slot of its parent.
        leaves = max(0, n * max_arity - (n - 1))
        weights.append(factorial(n) * max(1, width) ** leaves)
        for name in counts:
            uses[name].add(j)

    sizes = {name: len(options(name)) for name in uses}
    queue = []
    pending = set(range(len(profiles)))

    def update(indices):
        for j in indices:
            counts = profiles[j]
            ways = prod(sizes[name] ** n for name, n in counts.items())
            if ways == 1:
                pending.remove(j)
            else:
                heappush(queue, (weights[j] * ways, j))

    update(pending.copy())
    while queue:
        # Scores only decrease. A refreshed entry will always come before
        # its stale predecessor. Entries for finished lessons can be ignored.
        _, j = heappop(queue)
        if j not in pending:
            continue
        pending.remove(j)
        yield j
        changed = set()
        for name, old in sizes.items():
            size = len(options(name))
            if size != old:
                sizes[name] = size
                changed.update(uses[name])
        update(changed & pending)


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
    """A packed set of alternatives. Each ID denotes one value on a fixed set of sites."""

    names: tuple
    edges: list
    wired: bool = True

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


class _Chart:
    """A result gets a shared ID for all ways to compute it on the same sites."""

    def __init__(self, choices, limit):
        self.choices = choices
        self.limit = limit
        self.attempts = self.last = 0
        self.edges = []

    def apply(self, site, functions, inputs, results):
        for args in product(*inputs):
            children = tuple(
                values[arg] for values, arg in zip(inputs, args, strict=True)
            )
            for fn in functions:
                if self.limit is not None and self.attempts >= self.limit:
                    raise TimeoutError("candidate execution limit reached")
                self.attempts += 1
                value = fn(*args)
                if value is NotImplemented:
                    continue
                if value not in results:
                    self.last += 1
                    results[value] = self.last
                self.edges.append((results[value], site, fn, children))

    def accept(self, names, results, answer, *, wired):
        if answer not in results:
            raise ValueError("no choices give this answer")
        live = list(_reachable(self.edges, results[answer]))
        live.reverse()
        self.choices._learn(_Caller(tuple(names), live, wired))
        return self.attempts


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
        chart = _Chart(self, limit)
        names = []

        def run(term):
            if not isinstance(term, Call):
                return {term: 0}
            inputs = [run(child) for child in term.args]
            site = len(names)
            names.append(term.name)
            results = {}
            chart.apply(site, self.options(term.name), inputs, results)
            return results

        if not isinstance(call, Call):
            raise TypeError("expected a Call")
        results = run(call)
        return chart.accept(names, results, answer, wired=True)

    def observe_profile(
        self, calls, inputs, answer, *, limit: int | None = None
    ) -> int:
        """Learn from unordered (name, arity) pairs and an external answer.

        A possible tree uses each listed call once. Any leaf can read any
        supplied input, repeatedly or not at all. Each candidate must accept
        its name's arity. Return NotImplemented for invalid argument values.
        As with observe(), return attempts and commit only on success.

        Use short profiles. Even with a limit on candidate executions, the
        number of possible partitions of the calls grows exponentially.
        """
        calls = tuple(calls)
        if not calls or any(type(n) is not int or n < 0 for _, n in calls):
            raise ValueError("expected calls with nonnegative integer arities")
        names = [name for name, _ in calls]
        menus = [{n: self.options(name)} for name, n in calls]
        return self._unordered(names, menus, inputs, answer, limit)

    def observe_counts(
        self, counts, inputs, answer, *, arities, limit: int | None = None
    ) -> int:
        """Learn from {name: positive call count}, without signatures or wiring.

        Supply the arity of each candidate function in the mapping arities.
        Candidates for the same name can take different numbers of arguments.
        As with observe_profile(), use short profiles and return the number of
        attempted applications. Exhausting the limit leaves all choices intact.
        """
        _check_counts(counts)
        names, menus = [], []
        for name, count in counts.items():
            by_arity = defaultdict(list)
            for fn in self.options(name):
                n = arities[fn]
                if type(n) is not int or n < 0:
                    raise ValueError("expected nonnegative integer arities")
                by_arity[n].append(fn)
            names.extend([name] * count)
            menus.extend([by_arity] * count)
        return self._unordered(names, menus, inputs, answer, limit)

    def _unordered(self, names, menus, inputs, answer, limit):
        chart = _Chart(self, limit)
        results = {(): dict.fromkeys(inputs, 0)}
        sites = tuple(range(len(names)))
        for size in range(1, len(sites) + 1):
            for subset in combinations(sites, size):
                here = results[subset] = {}
                for root in subset:
                    others = [s for s in subset if s != root]
                    for arity, functions in menus[root].items():
                        # Assign each other call to exactly one argument subtree.
                        for split in product(range(arity), repeat=len(others)):
                            parts = [[] for _ in range(arity)]
                            for s, side in zip(others, split, strict=True):
                                parts[side].append(s)
                            children = [results[tuple(part)] for part in parts]
                            chart.apply(root, functions, children, here)

        return chart.accept(names, results[sites], answer, wired=False)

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
            # On a fixed tree each assignment has at most one derivation.
            # A profile can have several wirings for the very same assignment.
            if not changed:
                combinations = prod(len(menus[n]) for n in caller.names)
                if combinations == 1 or (caller.wired and count == combinations):
                    forget.add(caller)

        self._menus = menus
        for name in new.names:
            self._uses[name].add(new)
        for caller in forget:
            for name in set(caller.names):
                self._uses[name].remove(caller)
