"""Infer shared functions from noisy tests of ordinary deterministic code."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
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
