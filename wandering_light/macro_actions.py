"""The authoring macro library as actions the beam can apply (macro-action-space #162).

clear-world-v3 (#161) closed every search-side term of the budget law on world
data: a beam of width `W` tolerates about `ln W` nats of deficit over a whole
witness, so a witness of length `L` needs its per-step deficit under `ln W / L`,
and depth, width and policy size all leave that unchanged. Only `L` is left, and
`experiments/world_behaviours/macros.txt` is the library the corpus was authored
in -- world-v3's witnesses are a median 149.5 raw `mark-28` ops and 28.5 macro
tokens.

**A macro is an action, never a value.** 77.6% of the macro tokens the authors
wrote sit *inside* a quotation. A macro chosen while a quotation is open writes
its expansion into the body, one base op at a time, exactly as if the search had
chosen those ops itself; at top level it runs them. Either way the stack that
results is the stack the expanded program produces, so no state ever holds a
macro name, `run_body` never has to resolve one, and the machine is unchanged
(the ops table of [#149](../../issues/149) is not needed for this). What gets
shorter is the *choice sequence*: the median world-v3 eval witness is 28.5
actions instead of 149.5.

Cost is the expansion's cost. A macro applies its body one op at a time through
`step_raw` and charges every unit of fuel it spends, so a program that uses
macros is not cheaper on `docs/metrics.md`'s clock than the same program written
out -- only shorter to choose. Anything else would let a library hide work
inside itself and make cost to clear meaningless.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from wandering_light.stack_machine import (
    DEFAULT_FUEL_LIMIT,
    Op,
    parse_stack,
    quotation_open,
    step_raw,
)
from wandering_light.stack_pbe import BASIS, OP_BY_NAME, OPS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wandering_light.stack_pbe import Task
    from wandering_light.stack_policy import Row

LIBRARY = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "world_behaviours"
    / "macros.txt"
)
MACRO_GROUP = "macro"


def read_library(path: Path | None = None) -> dict[str, list[str]]:
    """``{name: body}`` as written, one name per line, bodies may name macros."""
    out: dict[str, list[str]] = {}
    for raw in (path or LIBRARY).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        name, body = line.split(":", 1)
        name, body = name.strip(), body.split()
        if name and body:
            out[name] = body
    return out


def expand(name: str, library: dict[str, list[str]], depth: int = 0) -> list[str]:
    """A macro's body in base ops. Raises rather than looping on a cycle."""
    if depth > 64:
        raise ValueError(f"macro expansion too deep at {name!r}; cycle?")
    out: list[str] = []
    for token in library[name]:
        if token in library:
            out.extend(expand(token, library, depth + 1))
        elif token in OP_BY_NAME:
            out.append(token)
        else:
            raise ValueError(f"macro {name!r} names {token!r}, which is not an op")
    return out


def _runner(expansion: tuple[str, ...]):
    def run(stack: tuple, budget: int, depth: int):
        # `step_raw` captures a base op under an open mark and applies it
        # otherwise, so the same loop writes the expansion into a quotation
        # body or runs it at top level.
        spent = 0
        for name in expansion:
            if spent >= budget:
                return "out of fuel"
            outcome = step_raw(OP_BY_NAME[name], stack, budget - spent, depth + 1)
            if isinstance(outcome, str):
                return f"{name}: {outcome}"
            stack, cost = outcome
            spent += cost
        return stack, spent

    return run


def macro_op(name: str, expansion: Sequence[str]) -> Op:
    """One macro as an `Op`, costed as its expansion.

    `_capture_under_mark` is False so the machine routes it to `_run` instead
    of capturing the macro's own name, which no body could resolve.
    """
    body = tuple(expansion)
    return Op(
        name=name,
        group=MACRO_GROUP,
        effect=f"( -- )  {' '.join(body[:8])}{' ...' if len(body) > 8 else ''}",
        _guard=lambda config: None,
        _apply=lambda config: (config.stack, 1),
        _run=_runner(body),
        _capture_under_mark=False,
    )


@lru_cache(maxsize=1)
def macro_ops() -> tuple[Op, ...]:
    """Every macro in the canonical library, in the file's own order."""
    library = read_library()
    return tuple(macro_op(name, expand(name, library)) for name in library)


@lru_cache(maxsize=1)
def actions() -> tuple[Op, ...]:
    """The base ops followed by the macros: the action space of a macro policy.

    The base ops keep their indices, so a `mark-28` checkpoint's head is a
    prefix of this one's and the two orderings cannot silently disagree.
    """
    return (*OPS, *macro_ops())


def action_names() -> tuple[str, ...]:
    return tuple(op.name for op in actions())


def capped(ops: Sequence[Op], fuel: int) -> tuple[Op, ...]:
    """``ops`` with each application that runs code held to ``fuel`` per stack.

    A search tries every action at every node, and a few macros loop: tried at
    the states of world-v3 train witnesses, `binomial`, `primes-below` and
    `factorial` spend up to 316,249 fuel in one attempt. Writing into an open
    quotation runs nothing and is not capped.
    """

    def clip(op: Op) -> Op:
        run = op._run
        if run is None:
            return op

        def clipped(stack: tuple, budget: int, depth: int):
            limit = budget if quotation_open(stack) else min(budget, fuel)
            return run(stack, limit, depth)

        return replace(op, _run=clipped)

    return tuple(clip(op) for op in ops)


@lru_cache(maxsize=1)
def _expansions() -> dict[str, tuple[str, ...]]:
    library = read_library()
    return {name: tuple(expand(name, library)) for name in library}


@lru_cache(maxsize=1)
def _by_first_op() -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Macros keyed by their expansion's first op, longest expansion first."""
    found: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for name, body in _expansions().items():
        found.setdefault(body[0], []).append((name, body))
    return {
        first: tuple(sorted(group, key=lambda item: -len(item[1])))
        for first, group in found.items()
    }


def expand_program(program: Sequence[str]) -> list[str]:
    """A macro-form program written out in base ops: what the grader runs."""
    expansions = _expansions()
    out: list[str] = []
    for token in program:
        out.extend(expansions.get(token, (token,)))
    return out


def to_macro_form(program: Sequence[str]) -> list[str]:
    """A base-op program re-tokenised left to right, longest expansion first.

    For witnesses written directly in the basis (`stack_pbe_v4`). 37.7% of
    v4's train ops sit inside a verbatim macro expansion (`pack3`, `inc`,
    `gt?`), so leaving them written out would label the same state with the
    macro in one corpus and its first op in the other.
    """
    table = _by_first_op()
    program = tuple(program)
    out: list[str] = []
    position = 0
    while position < len(program):
        for name, body in table.get(program[position], ()):
            if program[position : position + len(body)] == body:
                out.append(name)
                position += len(body)
                break
        else:
            out.append(program[position])
            position += 1
    return out


def macro_form(task: Task) -> list[str]:
    """The witness as actions: as authored if it has a macro form, else re-tokenised."""
    if task.macro_program:
        return task.macro_program.split()
    return to_macro_form(task.program)


def replay(program: Sequence[str], inputs: Sequence[str]) -> list[tuple[tuple, ...]]:
    """The product state before each action of ``program``, then the final one."""
    by_name = {op.name: op for op in actions()}
    states = tuple(parse_stack(text, basis=BASIS) for text in inputs)
    out = [states]
    for name in program:
        moved = []
        for stack in states:
            outcome = step_raw(by_name[name], stack, DEFAULT_FUEL_LIMIT, 0)
            if isinstance(outcome, str):
                raise ValueError(f"program refused at {name}: {outcome}")
            moved.append(outcome[0])
        states = tuple(moved)
        out.append(states)
    return out


def witness_rows(tasks: Sequence[Task], encoding: str = "machine") -> list[Row]:
    """`stack_policy.witness_rows` over each task's macro form."""
    from wandering_light.stack_policy import Row, node_encoder

    index_of = {name: index for index, name in enumerate(action_names())}
    rows = []
    for index, task in enumerate(tasks):
        encode = node_encoder(
            [parse_stack(text, basis=BASIS) for text in task.outputs], encoding
        )
        program = macro_form(task)
        states = replay(program, task.inputs)
        for step, name in enumerate(program):
            rows.append(
                Row(
                    encode(states[step]),
                    index_of[name],
                    index,
                    step,
                    len(program) - step,
                )
            )
    return rows
