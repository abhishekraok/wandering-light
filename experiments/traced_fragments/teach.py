"""Learn callable mark-28 words from ordered, ungraded input/output examples."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from experiments.search_prices import prices
from wandering_light.stack_machine import Int, Lst, format_value

from .probe import Probe
from .search import Solver
from .words import Word

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_SHOWN = 12


@dataclass(frozen=True)
class Lesson:
    """A caller-supplied panel of valid examples. Argument types are deepest first."""

    name: str
    args: str
    examples: Sequence[tuple[tuple[Int | Lst, ...], Int | Lst]]


@dataclass(frozen=True)
class Outcome:
    """Indices in shown follow disclosure order. Actions name calls before expansion."""

    word: Word | None = None
    actions: tuple[str, ...] = ()
    attempts: int = 0
    shown: tuple[int, ...] = ()
    level: int | None = None
    reason: str = "open"


def _validate(lesson):
    kinds = {"i": Int, "l": Lst}
    if not 1 <= len(lesson.args) <= 2 or not set(lesson.args) <= kinds.keys():
        raise ValueError("expected one or two arguments of type i or l")
    for stack, target in lesson.examples:
        if len(stack) != len(lesson.args) or not all(
            isinstance(value, kinds[t])
            for value, t in zip(stack, lesson.args, strict=True)
        ):
            raise ValueError(
                f"{lesson.name}: example stack does not match {lesson.args!r}"
            )
        if not isinstance(target, (Int, Lst)):
            raise ValueError(f"{lesson.name}: expected one integer or list output")


def _start(lesson):
    _validate(lesson)
    if not lesson.examples:
        return Outcome(reason="insufficient")
    y = lesson.examples[0][1]
    for i, (_, target) in enumerate(lesson.examples):
        if target != y:
            return Outcome(shown=(0, i))
    return Outcome(shown=(0,))


def _study(solver, probe, lesson, state, level, cap, *, max_shown=MAX_SHOWN):
    stacks, labels = zip(*lesson.examples, strict=True)
    while state.attempts < cap:
        remaining = cap - state.attempts
        inputs = tuple(" ".join(map(format_value, stacks[i])) for i in state.shown)
        outputs = tuple(format_value(labels[i]) for i in state.shown)
        fit = solver.solve(inputs, outputs, attempts=remaining)
        term, spent = fit["termination"], fit["attempts"]
        if term not in {"found", "exhausted", "budget"} or not 0 <= spent <= remaining:
            raise RuntimeError(
                f"unexpected search result for {lesson.name}: {term}, {spent} attempts"
            )
        state = replace(state, attempts=state.attempts + spent)
        if fit["program"] is None:
            break
        program = tuple(fit["program"])
        got = probe(program, stacks)
        if any(got[i] != labels[i] for i in state.shown):
            return replace(state, reason="failed-replay")
        miss = next((i for i, y in enumerate(labels) if got[i] != y), None)
        if miss is None:
            word = Word(lesson.name, lesson.args, 11, program, False)
            return replace(
                state,
                word=word,
                actions=tuple(fit["actions"]),
                level=level,
                reason="ok",
            )
        if len(state.shown) == max_shown:
            return replace(state, reason="failed-tests")
        state = replace(state, shown=(*state.shown, miss))
    return state


def _price(menu, uses):
    prior = np.log([1 + uses[w.name] for w in menu])
    costs = np.rint(prices({"prior": prior})).clip(3, 24).astype(int).tolist()
    return [w._replace(cost=c) for w, c in zip(menu, costs, strict=True)]


def teach(words, lessons, *, limits=(2000, 7000, 25000), count=True, reuse=True):
    """Fit lessons in order under increasing cumulative attempt caps per lesson.

    Only accepted first fits enter the next round. Counting prices the action
    names as called, without charging reads to the distribution. Reuse exposes
    flattened words at cost 11 before repricing. Input prices apply initially
    and throughout when counting is disabled. An open outcome is still unsolved
    when the course ends. Success certifies only the supplied examples.
    """
    limits = tuple(limits)
    if not limits or any(
        type(b) is not int or not a < b < 2**64 for a, b in pairwise((0, *limits))
    ):
        raise ValueError("expected increasing positive cumulative limits")
    menu, lessons = list(words), list(lessons)
    names = [entry.name for entry in menu + lessons]
    if len(set(names)) != len(names):
        raise ValueError("word and lesson names must be distinct")
    if any(name.startswith("copy-") for name in names):
        raise ValueError("copy- names are reserved for input reads")
    outcomes = [_start(lesson) for lesson in lessons]
    uses = Counter()
    probe = Probe()
    for level, cap in enumerate(limits):
        if all(row.reason != "open" for row in outcomes):
            break
        current = _price(menu, uses) if count and level else menu.copy()
        solver = Solver(current, lazy=True, cache_calls=True)
        for j, lesson in enumerate(lessons):
            if outcomes[j].reason != "open":
                continue
            row = _study(solver, probe, lesson, outcomes[j], level, cap)
            outcomes[j] = row
            if row.word is not None:
                uses.update(a for a in row.actions if not a.startswith("copy-"))
                if reuse:
                    menu.append(row.word)
    return outcomes
