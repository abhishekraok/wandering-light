"""ctypes adapter for the native beam over a caller-supplied word list.

Copied from experiments/traced_expert_train/beam.py at 9688538 (branch
codex/traced-policy-paired) with the policy costs removed and the 161 fixed
words replaced by any list of base-op (mark-28) token sequences.
"""

from __future__ import annotations

import ctypes
import math
import os
import shlex
import subprocess
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple

from wandering_light.stack_machine import (
    MARK_OPS,
    Bool,
    Int,
    Lst,
    MachineError,
    Mark,
    Sym,
    parse_stack,
)
from wandering_light.stack_pbe import BASIS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wandering_light.stack_machine import Value

MAX_DEPTH = 18
MAX_WORDS = 1024
MAX_PARTIALS = 16  # beam.cpp max_partials


@cache
def _engine():
    source = Path(__file__).with_suffix(".cpp")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    with TemporaryDirectory(prefix="learned-words-beam-") as directory:
        library_path = Path(directory) / "beam.so"
        subprocess.run(
            [
                *compiler,
                "-std=c++20",
                "-O3",
                "-DNDEBUG",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(library_path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))

    opcode = library.traced_beam_opcode
    opcode.argtypes = (ctypes.c_uint,)
    opcode.restype = ctypes.c_char_p
    opcodes = {opcode(i).decode("ascii"): i for i in range(len(MARK_OPS))}
    native_search = library.traced_beam
    native_search.argtypes = (
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    )
    native_search.restype = ctypes.c_int
    score = library.traced_beam_score
    score.argtypes = (ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_uint)
    score.restype = ctypes.c_long
    readable = library.traced_beam_readable
    readable.argtypes = (ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_uint)
    readable.restype = ctypes.c_int
    limits = (ctypes.c_uint * 4)()
    library.traced_beam_limits(limits)
    readable.limits = Limits(*limits)
    return native_search, opcodes, score, readable


def build() -> None:
    """Compile and load the beam once in the parent before starting fork workers."""
    _engine()


class Library:
    """Named words, each a non-empty sequence of base ops, packed for the engine."""

    def __init__(self, words: Sequence[tuple[str, Sequence[str]]]):
        if not 1 <= len(words) <= MAX_WORDS:
            raise ValueError(f"native beam takes 1-{MAX_WORDS} words")
        _, opcodes, _, _ = _engine()
        self.names = tuple(name for name, _ in words)
        self.bodies = tuple(tuple(body) for _, body in words)
        offsets = [0]
        tokens = []
        for body in self.bodies:
            if not body:
                raise ValueError("empty word")
            tokens.extend(opcodes[token] for token in body)
            offsets.append(len(tokens))
        self.offsets = (ctypes.c_uint32 * len(offsets))(*offsets)
        self.tokens = (ctypes.c_uint8 * len(tokens))(*tokens)


def _encode_value(value: Value, wire: list[int], opcodes: dict[str, int]) -> None:
    match value:
        case Int(number):
            if not -(1 << 63) <= number < (1 << 63):
                raise OverflowError("native beam requires signed 64-bit integers")
            wire.extend((0, number))
        case Bool(boolean):
            wire.extend((1, int(boolean)))
        case Lst(items):
            wire.extend((2, len(items)))
            for item in items:
                _encode_value(item, wire, opcodes)
        case Sym(name):
            wire.extend((3, opcodes[name]))
        case Mark():
            wire.append(4)


def _encode_pairs(pairs, opcodes: dict[str, int]) -> list[int]:
    wire = []
    for pair in pairs:
        for text in pair:
            stack = parse_stack(text, basis=BASIS)
            wire.append(len(stack))
            for value in stack:
                _encode_value(value, wire, opcodes)
    return wire


def score(states: Sequence[str], goals: Sequence[str]) -> int:
    """The beam's distance from the state stacks to the goal stacks (tests)."""
    _, opcodes, native_score, _ = _engine()
    wire = _encode_pairs(zip(states, goals, strict=True), opcodes)
    result = native_score((ctypes.c_int64 * len(wire))(*wire), len(wire), len(states))
    if result < 0:
        raise ValueError("native beam could not score these stacks")
    return result


class Limits(NamedTuple):
    """The engine's input limits (beam.cpp), read from the engine itself."""

    height: int
    length: int
    depth: int
    size: int


def limits() -> Limits:
    return _engine()[3].limits


def _measure(value: Value, level: int, bound: Limits) -> tuple[int, int] | None:
    """(nesting depth, size) as the engine counts them, or None at the first
    excess. Visits at most about ``bound.size`` values, however large the list."""
    if level > bound.depth:
        return None
    match value:
        case Lst(items):
            if len(items) > bound.length:
                return None
            depth, size = 1, 1
            for item in items:
                inner = _measure(item, level + 1, bound)
                if inner is None:
                    return None
                depth, size = max(depth, inner[0] + 1), size + inner[1]
                if depth > bound.depth or size > bound.size:
                    return None
            return depth, size
        case Int(number):
            return (0, 1) if -(1 << 63) <= number < (1 << 63) else None
        case _:
            return 0, 1


def within_limits(stacks: Sequence[Sequence[Value]]) -> bool:
    """Whether these stacks of values are inside the engine's input limits,
    checked without formatting or encoding them."""
    bound = limits()
    return all(
        len(stack) <= bound.height
        and all(_measure(value, 0, bound) is not None for value in stack)
        for stack in stacks
    )


def readable(stacks: Sequence[str]) -> bool:
    """Whether the search could read every one of these stacks as an example."""
    _, opcodes, _, native_readable = _engine()
    wire = []
    try:
        for text in stacks:
            stack = parse_stack(text, basis=BASIS)
            wire.append(len(stack))
            for value in stack:
                _encode_value(value, wire, opcodes)
    except (KeyError, MachineError, OverflowError, RecursionError):
        return False
    encoded = (ctypes.c_int64 * len(wire))(*wire)
    status = native_readable(encoded, len(wire), len(stacks))
    if status < 0:
        raise ValueError("native beam could not decode these stacks")
    return bool(status)


class Result(NamedTuple):
    program: tuple[str, ...] | None  # expanded to base ops; () is the identity
    actions: tuple[str, ...] | None  # the word names the search chose
    termination: str
    attempts: int = 0
    depth: int = 0


def search(*args, **kwargs) -> Result:
    """Search the shown stacks with the library's words as the only actions.

    ``attempts`` caps the actions tried, a budget that does not depend on load;
    ``seconds`` then only guards against a pathological task.
    """
    return _search(*args, **kwargs, want_partials=False)[0]


def search_partials(*args, **kwargs) -> tuple[Result, tuple[tuple[str, ...], ...]]:
    """``search``, plus the base ops of the best nodes the beam kept, best first
    by its own ranking (just the program when found): what an
    execute-and-search-again loop continues from."""
    return _search(*args, **kwargs, want_partials=True)


def _search(
    shown: Sequence[str],
    outputs: Sequence[str],
    library: Library,
    *,
    seed: int,
    width: int,
    seconds: float,
    attempts: int | None = None,
    want_partials: bool,
) -> tuple[Result, tuple[tuple[str, ...], ...]]:
    if seconds <= 0:
        return Result(None, None, "timeout"), ()
    if not math.isfinite(seconds) or seconds > ((1 << 32) - 1) / 1000:
        raise ValueError("native beam time budget is out of bounds")
    deadline = time.perf_counter() + seconds
    if not 1 <= len(shown) <= 16 or len(shown) != len(outputs):
        raise ValueError("native beam requires 1-16 matched shown examples")
    if attempts is not None and not 0 < attempts < (1 << 64) - 1:
        raise ValueError("attempts must be positive; None means no work budget")
    if not 1 <= width <= 16384 or not 0 <= seed < 1 << 64:
        raise ValueError("native beam width or seed is out of bounds")

    native_search, opcodes, _, _ = _engine()
    try:
        wire = _encode_pairs(zip(shown, outputs, strict=True), opcodes)
    except (KeyError, MachineError, OverflowError, RecursionError):
        return Result(None, None, "unsupported"), ()

    encoded = (ctypes.c_int64 * len(wire))(*wire)
    stats = (ctypes.c_uint64 * 2)()
    result = (ctypes.c_uint16 * MAX_DEPTH)()
    best = (ctypes.c_uint16 * (MAX_DEPTH * MAX_PARTIALS))()
    best_lengths = (ctypes.c_int * MAX_PARTIALS)()
    n_best = ctypes.c_int(0)
    remaining_ms = int((deadline - time.perf_counter()) * 1000)
    if remaining_ms <= 0:
        return Result(None, None, "timeout"), ()
    length = native_search(
        encoded,
        len(wire),
        len(shown),
        min(4, len(shown)),
        len(library.bodies),
        library.offsets,
        library.tokens,
        len(library.tokens),
        MAX_DEPTH,
        width,
        remaining_ms,
        seed,
        (1 << 64) - 1 if attempts is None else attempts,
        result,
        stats,
        best if want_partials else None,
        best_lengths if want_partials else None,
        ctypes.byref(n_best) if want_partials else None,
    )
    partials = tuple(
        tuple(
            token
            for i in best[k * MAX_DEPTH : k * MAX_DEPTH + best_lengths[k]]
            for token in library.bodies[i]
        )
        for k in range(n_best.value)
    )
    reason = {
        -1: "exhausted",
        -2: "error",
        -3: "timeout",
        -4: "unsupported",
        -5: "arena",
        -6: "budget",
    }.get(length)
    if reason:
        return Result(None, None, reason, *stats), partials
    if not 0 <= length <= MAX_DEPTH:
        return Result(None, None, f"status {length}", *stats), partials
    chosen = result[:length]
    program = tuple(token for i in chosen for token in library.bodies[i])
    names = tuple(library.names[i] for i in chosen)
    found = Result(program, names, "found", *stats)
    return found, (program,) if want_partials else ()
