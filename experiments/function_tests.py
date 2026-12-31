"""Infer shared functions from noisy tests of ordinary deterministic code."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from heapq import heappop, heappush
from itertools import product
from math import fsum, isfinite
from random import Random


class _InvalidCallError(Exception):
    pass


@dataclass
class Inference:
    """A stable guess is a local optimum. Applications count uncached calls."""

    functions: dict
    applications: int
    passes: int
    stable: bool


def _trial(test, menus, current, partners=None):
    """Get every relevant replacement and every name that could affect its score."""
    base = set()
    dependencies = set()

    @cache
    def apply(fn, args):
        return fn(*args)

    def succeeds(used, replacement=None, other=None):
        def call(name, *args):
            used.add(name)
            fn = current[name]
            if replacement is not None and name == replacement[0]:
                fn = replacement[1]
            elif other is not None and name == other[0]:
                fn = other[1]
            value = apply(fn, args)
            if value is NotImplemented:
                raise _InvalidCallError
            return value

        try:
            return bool(test(call))
        except _InvalidCallError:
            return False

    accepted = succeeds(base)
    votes = Counter()
    dependencies.update(base)
    # A single change to an unread binding cannot change this execution.
    for name in base:
        for fn in menus[name]:
            if fn == current[name]:
                continue
            delta = succeeds(dependencies, (name, fn)) - accepted
            if delta:
                votes[name, fn] = delta
    if partners:
        # A pair can interact only if one member is reached originally
        # and a single substitution can reach the other. Keep the residual
        # after both single changes so unrelated tests remain additive.
        for left, right in {partners[k] for k in base if k in partners}:
            if left not in dependencies or right not in dependencies:
                continue
            for f, g in product(menus[left], menus[right]):
                if f == current[left] or g == current[right]:
                    continue
                joint = succeeds(dependencies, (left, f), (right, g))
                residual = joint - accepted - votes[left, f] - votes[right, g]
                if residual:
                    votes[left, right, f, g] = residual
                    votes[left, right, None] = 1
    return votes, dependencies, apply.cache_info().misses


def _menus(candidates):
    menus = {k: tuple(dict.fromkeys(v)) for k, v in candidates.items()}
    if not all(menus.values()):
        raise ValueError("expected a candidate for each name")
    return menus


def _pair_update(pair, menus, current, votes, penalty):
    left, right = pair
    a, b = menus[left], menus[right]

    def score(f, g):
        gain = votes[left, f] + votes[right, g] + votes[left, right, f, g]
        return gain - penalty * (f != g)

    if votes[left, right, None]:
        proposals = product(a, b)
    else:
        # Only the best common choice and independent maxima can win.
        common = set(b)
        proposals = [(f, f) for f in a if f in common]
        proposals.append(
            (
                max(a, key=lambda f: votes[left, f]),
                max(b, key=lambda f: votes[right, f]),
            )
        )
    best = max(proposals, key=lambda z: (score(*z), z[0] == z[1]))
    old = current[left], current[right]
    return best if score(*best) > score(*old) else old


def _fit(
    menus, tests, current, prior, passes, *, consolidate=False, pairs=(), penalty=0.5
):
    partners = {}
    for left, right in pairs:
        for k in (left, right):
            if k not in menus or k in partners:
                raise ValueError("expected disjoint pairs of known names")
            partners[k] = left, right
    if type(passes) is not int or passes < 1:
        raise ValueError("expected a positive pass limit")
    seen = {tuple(current.values())}
    previous = [(Counter(), None) for _ in tests]
    votes = prior.copy()

    def refresh(changed):
        applications = 0
        for i, test in enumerate(tests):
            old, dependencies = previous[i]
            # A name read only on a branch taken by a replacement matters too.
            if dependencies is not None and dependencies.isdisjoint(changed):
                continue
            row, read, attempts = _trial(test, menus, current, partners)
            # Counter subtraction with - would drop negative deltas.
            votes.subtract(old)
            votes.update(row)
            previous[i] = row, read
            applications += attempts
        return applications

    changed = set()
    applications = 0
    for step in range(1, passes + 1):
        applications += refresh(changed)
        changed = set()
        for pair in pairs:
            new = _pair_update(pair, menus, current, votes, penalty)
            for k, fn in zip(pair, new, strict=True):
                if current[k] != fn:
                    current[k] = fn
                    changed.add(k)
        for name, fs in menus.items():
            if name in partners:
                continue
            best = max(fs, key=lambda f: votes[name, f])
            if votes[name, best] > votes[name, current[name]]:
                current[name] = best
                changed.add(name)
        state = tuple(current.values())
        if state in seen or step == passes:
            break
        seen.add(state)
    if consolidate and changed:
        # After a cycle or the pass limit the last votes can be stale.
        applications += refresh(changed)
    return Inference(current, applications, step, not changed), votes, previous


def infer(candidates, tests, *, passes=8, pairs=(), split_cost=0.5):
    """Infer shared implementations by trying local replacements.

    Supply ordered candidate functions per name and tests of the form
    test(call) -> bool. Inside a test, call(name, *args) runs the current
    choice. It can be used in conditionals or loops. Returning NotImplemented
    from a candidate fails that execution. All executions must terminate.
    Use pure functions, hashable names, functions and arguments, and values
    that can be freely substituted for equal ones.

    Start with the first candidate for each name. In each pass, propose a
    change only if it improves the total with every other choice fixed.
    Prefer the first candidate on ties among improvements. Apply changes
    simultaneously. They can interfere. Stop on a repeated assignment or
    after the pass limit. The result includes guesses for untested names.

    Optionally give disjoint pairs of names. Update each pair as a unit,
    subtracting split_cost from the score if the implementations differ.
    With the default, a shared implementation wins on equal test counts.
    A test reading both names may need all pairs of candidates.
    """
    if not isfinite(split_cost) or split_cost < 0:
        raise ValueError("expected a finite nonnegative split cost")
    menus = _menus(candidates)
    current = {k: v[0] for k, v in menus.items()}
    return _fit(
        menus,
        list(tests),
        current,
        Counter(),
        passes,
        pairs=tuple((a, b) for a, b in pairs),
        penalty=split_cost,
    )[0]


def _leads(menus, current, votes):
    for name, fs in menus.items():
        chosen = current[name]
        if len(fs) > 1:
            rival = max(votes[name, f] for f in fs if f != chosen)
            yield name, max(0, votes[name, chosen] - rival)


class FunctionLearner:
    """Keep the current choices, their leads and at most `replay` tests.

    Use the candidates and test protocol of infer(). Each update relearns
    from the retained tests and one incoming batch. For discarded tests,
    remember how many more tests the incumbent passes than its best
    rival. This estimate can become stale when other functions change.

    Replay favors tests that consult several uncertain choices, counting
    branches visited only during substitutions too. Supply an RNG with a
    random() method to vary tie breaks. By default ties use a fixed seed.
    """

    def __init__(self, candidates, *, replay=0, rng=None):
        if type(replay) is not int or replay < 0:
            raise ValueError("expected a nonnegative replay limit")
        self._menus = _menus(candidates)
        self._current = {k: v[0] for k, v in self._menus.items()}
        self._prior = Counter()
        self._limit = replay
        self._rng = Random(0) if rng is None else rng
        self._kept = []

    @property
    def retained(self):
        """The tests still available for replay, in arrival order."""
        return tuple(test for test, _ in self._kept)

    def update(self, tests, *, passes=8):
        """Return a snapshot. Applications include the final lead calculation."""
        batch = self._kept + [
            (test, self._rng.random() if self._limit else 0) for test in tests
        ]
        result, votes, rows = _fit(
            self._menus,
            [test for test, _ in batch],
            self._current.copy(),
            self._prior,
            passes,
            consolidate=True,
        )
        current = result.functions
        if self._limit:
            weights = {k: 1 / (1 + v) for k, v in _leads(self._menus, current, votes)}

            def priority(i):
                _, deps = rows[i]
                return fsum(weights.get(k, 0) for k in deps), batch[i][1]

            keep = sorted(range(len(batch)), key=priority, reverse=True)[: self._limit]
            self._kept = [batch[i] for i in sorted(keep)]
            for i in keep:
                # A live test gets to vote again. Do not remember it twice.
                votes.subtract(rows[i][0])
        self._prior = Counter(
            {(k, current[k]): v for k, v in _leads(self._menus, current, votes) if v}
        )
        self._current = current.copy()
        return result


class _OutOfCallsError(Exception):
    pass


class DemandLearner:
    """Learn permanent bindings from tests with one unknown function left.

    Pass the candidate menus of infer() and pairs (names, test). List all
    names a test can call. Repeats count toward the estimated test cost.
    A singleton menu costs nothing to identify. Other names need a unique
    winner in cumulative tests passed. A wrong choice can affect later tests.

    With confirm=True, try the current leaders first, trying the rest only
    if all leaders fail. Require a winner to have passed at least two tests.
    """

    def __init__(self, candidates, tests, *, confirm=False):
        self._confirm = confirm
        self._leaders = {}
        self._menus = _menus(candidates)
        self._known = {k: v[0] for k, v in self._menus.items() if len(v) == 1}
        self._tests = []
        self._ready = {}
        self._waiting = {}
        self._votes = {}
        self._balance = 0
        for calls, test in tests:
            names = tuple(calls)
            deps = frozenset(names)
            if not deps <= self._menus.keys():
                raise ValueError("unknown name in test")
            index = len(self._tests)
            self._tests.append((len(names), deps, test))
            for k in deps - self._known.keys():
                self._waiting.setdefault(k, []).append(index)
            self._schedule(index)

    @property
    def functions(self):
        """A snapshot of known names, suitable for binding a partial plan."""
        return self._known.copy()

    @property
    def leaders(self):
        """Known functions and current leaders, including unconfirmed ties.

        Each tuple contains the candidates tied for the most tests passed.
        Names without votes are omitted unless they have only one option.
        Only permanent choices in functions can unlock further tests.
        """
        guesses = {k: tuple(v) for k, v in self._leaders.items()}
        return guesses | {k: (v,) for k, v in self._known.items()}

    @property
    def remaining(self):
        """Applications still available, including savings from earlier requests."""
        return self._balance

    def _schedule(self, index):
        length, deps, _ = self._tests[index]
        unknown = deps - self._known.keys()
        if len(unknown) == 1:
            (name,) = unknown
            heappush(self._ready.setdefault(name, []), (length, index))

    def _compare(self, name, index):
        _, deps, test = self._tests[index]

        @cache
        def apply(fn, args):
            if not self._balance:
                raise _OutOfCallsError
            self._balance -= 1
            return fn(*args)

        def call(k, *args):
            if k not in deps:
                raise ValueError("undeclared name in test")
            v = apply(candidate if k == name else self._known[k], args)
            if v is NotImplemented:
                raise _InvalidCallError
            return v

        leaders = self._leaders.get(name, ()) if self._confirm else ()
        others = (fn for fn in self._menus[name] if fn not in leaders)
        passed = []
        for group in (leaders, others):
            for candidate in group:
                try:
                    if test(call):
                        passed.append(candidate)
                except _InvalidCallError:
                    continue
            if passed:
                break
        return passed

    def update(self, demand, budget):
        """Add budget and return the number of actual applications this turn.

        Rank each name by predicted use divided by its shortest eligible
        test's length times the number of candidates to try first (the
        leaders when confirming, else all). Ties favor earlier tests. Missing
        demand is zero. Tests are used once, caching by function and arguments
        within each test. An interrupted test costs work but gives no votes.
        """
        if type(budget) is not int or budget < 0:
            raise ValueError("expected a nonnegative application budget")
        if any(not isfinite(p) or p < 0 for p in demand.values()):
            raise ValueError("expected finite nonnegative demand")
        self._balance += budget
        start = self._balance

        def priority(name):
            length, index = self._ready[name][0]
            choices = self._leaders.get(name) if self._confirm else None
            cost = length * len(choices or self._menus[name])
            return -demand.get(name, 0) / cost, index

        while self._balance and self._ready:
            name = min(self._ready, key=priority)
            queue = self._ready[name]
            _, index = heappop(queue)
            if not queue:
                del self._ready[name]
            try:
                passed = self._compare(name, index)
            except _OutOfCallsError:
                break
            votes = self._votes.setdefault(name, Counter())
            votes.update(passed)
            if not votes:
                continue
            peak = max(votes.values())
            top = tuple(fn for fn in self._menus[name] if votes[fn] == peak)
            if len(top) > 1 or (self._confirm and peak < 2):
                self._leaders[name] = dict.fromkeys(top)
                continue
            self._known[name] = top[0]
            self._leaders.pop(name, None)
            self._ready.pop(name, None)
            for i in self._waiting.pop(name):
                self._schedule(i)
        return start - self._balance
