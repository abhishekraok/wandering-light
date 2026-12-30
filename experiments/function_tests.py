"""Infer shared functions from noisy tests of ordinary deterministic code."""

from collections import Counter
from dataclasses import dataclass
from functools import cache


class _InvalidCallError(Exception):
    pass


@dataclass
class Inference:
    """A stable guess is a local optimum. Applications count uncached calls."""

    functions: dict
    applications: int
    passes: int
    stable: bool


def _trial(test, menus, current):
    """Get every relevant replacement and every name that could affect its score."""
    base = set()
    dependencies = set()

    @cache
    def apply(fn, args):
        return fn(*args)

    def succeeds(used, replacement=None):
        def call(name, *args):
            used.add(name)
            fn = current[name]
            if replacement is not None and name == replacement[0]:
                fn = replacement[1]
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
    return votes, dependencies, apply.cache_info().misses


def infer(candidates, tests, *, passes=8):
    """Try to make more tests pass by changing one implementation at a time.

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
    """
    menus = {k: tuple(dict.fromkeys(v)) for k, v in candidates.items()}
    if not all(menus.values()):
        raise ValueError("expected a candidate for each name")
    if type(passes) is not int or passes < 1:
        raise ValueError("expected a positive pass limit")
    current = {k: v[0] for k, v in menus.items()}
    seen = {tuple(current.values())}
    tests = list(tests)
    previous = [(Counter(), set()) for _ in tests]
    changed = set()
    applications = 0
    votes = Counter()
    for step in range(1, passes + 1):
        for i, test in enumerate(tests):
            old, dependencies = previous[i]
            # A name read only on a branch taken by a replacement matters too.
            if step > 1 and dependencies.isdisjoint(changed):
                continue
            row, read, attempts = _trial(test, menus, current)
            # Keep negative deltas. Counter subtraction with - would drop them.
            votes.subtract(old)
            votes.update(row)
            previous[i] = row, read
            applications += attempts
        changed = set()
        for name, fs in menus.items():
            best = max(fs, key=lambda f: votes[name, f])
            if votes[name, best] > 0:
                current[name] = best
                changed.add(name)
        state = tuple(current.values())
        if state in seen:
            break
        seen.add(state)
    return Inference(current, applications, step, not changed)
