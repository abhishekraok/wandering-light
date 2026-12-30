"""Teach a smaller machine replacements and reuse verified programs that still work."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import cache

from wandering_light.stack_machine import Int, Lst, parse_stack
from wandering_light.stack_pbe import BASIS

from . import library
from .compare import fragment_tree
from .probe import Probe, _examples, _values
from .search import Solver
from .teach import Lesson, Outcome, _study, _validate
from .words import Word, expand_path


@dataclass(frozen=True)
class Demonstration(Lesson):
    """Only the interface, example panels and initial choices cross machines."""

    shown: tuple[int, ...]
    cost: int


@cache
def _panel(args):
    """Stable input order for teaching and decoding stored demonstrations."""
    seed = 894232
    initial = _examples(args, _values())
    seen = set(initial)
    extra = [x for x in _examples(args, _values(seed), seed) if x not in seen]
    return tuple(initial + extra), len(initial)


def _answers(word, probe):
    stacks, _ = _panel(word.args)
    outputs = probe(word.body, list(stacks))
    return [(i, y) for i, y in enumerate(outputs) if isinstance(y, (Int, Lst))]


def _lesson(name, args, cost, answers, rng):
    stacks, boundary = _panel(args)
    pairs = tuple((stacks[i], y) for i, y in answers)
    n = sum(i < boundary for i, _ in answers)
    shown = tuple(rng.sample(range(n), min(8, n)))
    return Demonstration(name, args, pairs, shown, cost)


def demonstrate(missing, *, seed=40477):
    """Ask for successful calls on two panels. Reserve the second for checking."""
    probe = Probe()
    rng = random.Random(seed)
    result = []
    for word in sorted(missing, key=lambda w: w.name):
        answers = _answers(word, probe)
        result.append(_lesson(word.name, word.args, word.cost, answers, rng))
    return result


def _expand(path, words, height):
    ids = {name: i for i, name in enumerate(words)}
    tokens = []
    for name in path:
        if name.startswith("copy-"):
            pos = int(name.removeprefix("copy-"))
            if not 0 <= pos < height:
                raise ValueError("input read outside the stack")
            tokens.append(len(words) + pos)
        else:
            tokens.append(ids[name])
    return expand_path(tokens, list(words.values()), height)[0]


def _constant(solver, probe, source, lesson, attempts):
    # The search takes at least one input. Replace any reads with an
    # available integer constant, then require a successful empty-stack call.
    if len(lesson.examples) != 1 or lesson.examples[0][0] != ():
        raise ValueError("a constant needs an empty input")
    value = lesson.examples[0][1]
    if not isinstance(value, (Int, Lst)):
        raise ValueError("expected a single constant integer or list")
    dummy = Lesson(lesson.name, "i", tuple(((Int(i),), value) for i in (0, -3, 5, 11)))
    state = Outcome(shown=tuple(range(len(dummy.examples))))
    trial = _study(solver, probe, dummy, state, 0, attempts)
    result = replace(trial, shown=(0,))
    if trial.word is None:
        return result
    actions = trial.actions
    if "copy-0" in actions:
        constant = next(
            (
                w.name
                for w in source.values()
                if not w.args and isinstance(probe(w.body, [()])[0], Int)
            ),
            None,
        )
        if constant is None:
            return Outcome(attempts=trial.attempts, shown=(0,), reason="needs-input")
        actions = tuple(constant if a == "copy-0" else a for a in actions)
    body = _expand(actions, source, 0)
    if probe(body, [()]) != [value]:
        return Outcome(attempts=trial.attempts, shown=(0,), reason="failed-replay")
    return replace(
        result, actions=actions, word=Word(lesson.name, "", lesson.cost, body, False)
    )


def recover(available, lessons, *, attempts=100_000):
    """Learn independent replacements using only surviving operations.

    Return an Outcome per missing name. A learned word passed the demonstration
    examples, which do not specify what it should do on other inputs.
    """
    if type(attempts) is not int or not 0 < attempts < 2**64:
        raise ValueError("expected a positive attempt limit")
    available, lessons = list(available), list(lessons)
    names = [v.name for v in available + lessons]
    if len(names) != len(set(names)) or any(n.startswith("copy-") for n in names):
        raise ValueError("duplicate or reserved action name")
    if not lessons:
        return {}
    if not available:
        raise ValueError("expected surviving operations")
    source = {word.name: word for word in available}
    solver = Solver(available, lazy=True, cache_calls=True, delay_by_type=True)
    probe = Probe()
    outcomes = {}
    for lesson in lessons:
        shown = lesson.shown
        if (
            len(shown) > 16
            or len(set(shown)) != len(shown)
            or any(
                type(i) is not int or not 0 <= i < len(lesson.examples) for i in shown
            )
        ):
            raise ValueError("invalid initial example indices")
        if not shown:
            row = Outcome(reason="insufficient")
        elif not lesson.args:
            row = _constant(solver, probe, source, lesson, attempts)
        else:
            _validate(lesson)
            row = _study(
                solver, probe, lesson, Outcome(shown=shown), 0, attempts, max_shown=16
            )
            if row.word:
                row = replace(row, word=row.word._replace(cost=lesson.cost))
        outcomes[lesson.name] = row
    return outcomes


def _pattern(row, source):
    def bind(node):
        if node[0] == "copy":
            return (len(row.word.args) - 1 - node[1],)
        return (node[0], *(bind(child) for child in node[1:]))

    return bind(fragment_tree(row.actions, source))


def transfer(available, outcomes, archive):
    """Return the restored vocabulary and usable (request, actions) pairs.

    Pass the same surviving words used for recover(). The archive contains
    verified solutions. Keep intact solutions and replay all affected ones
    on their shown examples with both callable and inlined replacements.
    Surviving operations must have unchanged meanings.
    """
    source = {w.name: w for w in available}
    learned = {name: r for name, r in outcomes.items() if r.word is not None}
    words = source | {name: r.word for name, r in learned.items()}
    rules = {name: _pattern(r, source) for name, r in learned.items()}
    probe = Probe()
    kept = []
    for task, path in archive:
        missing = {a for a in path if a not in source and not a.startswith("copy-")}
        if missing:
            if not missing <= rules.keys():
                continue
            stacks = [parse_stack(x, basis=BASIS) for x in task.inputs]
            answers = [parse_stack(y, basis=BASIS) for y in task.outputs]
            if not stacks or any(len(y) != 1 for y in answers):
                continue
            targets = [y[0] for y in answers]
            expanded = library._inline(path, words, rules)
            if any(
                probe(_expand(p, menu, len(stacks[0])), stacks) != targets
                for p, menu in [(path, words), (expanded, source)]
            ):
                continue
        kept.append((task, path))
    return list(words.values()), kept
