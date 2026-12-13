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
MAX_FITS = 64
STOPS = {-1: "exhausted", -3: "timeout", -5: "arena", -6: "budget"}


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
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    )
    native_search.restype = ctypes.c_int
    return native_search, opcodes


def build() -> None:
    """Compile and load the beam once in the parent before starting fork workers."""
    _engine()


class Library:
    """Named words, each a non-empty sequence of base ops, packed for the engine."""

    def __init__(self, words: Sequence[tuple[str, Sequence[str]]]):
        if not 1 <= len(words) <= MAX_WORDS:
            raise ValueError(f"native beam takes 1-{MAX_WORDS} words")
        _, opcodes = _engine()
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


class Result(NamedTuple):
    program: tuple[str, ...] | None  # expanded to base ops; () is the identity
    actions: tuple[str, ...] | None  # the word names the search chose
    termination: str
    attempts: int = 0
    depth: int = 0
    # Every distinct fit collected, expanded, in the order found (the first is
    # ``program``), and why collecting stopped: "fits" when ``fits`` were
    # collected, else how the search ended.
    fits: tuple[tuple[str, ...], ...] = ()
    fit_stop: str | None = None


def search(
    shown: Sequence[str],
    outputs: Sequence[str],
    library: Library,
    *,
    seed: int,
    width: int,
    seconds: float,
    attempts: int | None = None,
    fits: int = 1,
) -> Result:
    """Search the shown stacks with the library's words as the only actions.

    ``attempts`` caps the actions tried, a budget that does not depend on load;
    ``seconds`` then only guards against a pathological task. With ``fits`` > 1
    the search keeps going after a fit until it has that many distinct fits or
    its budget is spent; ``fits=1`` stops at the first, as it always did.
    """
    if seconds <= 0:
        return Result(None, None, "timeout")
    if not math.isfinite(seconds) or seconds > ((1 << 32) - 1) / 1000:
        raise ValueError("native beam time budget is out of bounds")
    deadline = time.perf_counter() + seconds
    if not 1 <= len(shown) <= 16 or len(shown) != len(outputs):
        raise ValueError("native beam requires 1-16 matched shown examples")
    if attempts is not None and not 0 < attempts < (1 << 64) - 1:
        raise ValueError("attempts must be positive; None means no work budget")
    if not 1 <= fits <= MAX_FITS:
        raise ValueError(f"fits must be 1-{MAX_FITS}")
    if not 1 <= width <= 16384 or not 0 <= seed < 1 << 64:
        raise ValueError("native beam width or seed is out of bounds")

    native_search, opcodes = _engine()
    wire = []
    try:
        for pair in zip(shown, outputs, strict=True):
            for text in pair:
                stack = parse_stack(text, basis=BASIS)
                wire.append(len(stack))
                for value in stack:
                    _encode_value(value, wire, opcodes)
    except (KeyError, MachineError, OverflowError, RecursionError):
        return Result(None, None, "unsupported")

    encoded = (ctypes.c_int64 * len(wire))(*wire)
    stats = (ctypes.c_uint64 * 2)()
    result = (ctypes.c_uint16 * MAX_DEPTH)()
    found = (ctypes.c_uint16 * (MAX_DEPTH * fits))()
    lengths = (ctypes.c_int * fits)()
    n_found, stop = ctypes.c_int(0), ctypes.c_int(0)
    remaining_ms = int((deadline - time.perf_counter()) * 1000)
    if remaining_ms <= 0:
        return Result(None, None, "timeout")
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
        fits,
        found,
        lengths,
        ctypes.byref(n_found),
        ctypes.byref(stop),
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
        return Result(None, None, reason, *stats)
    if not 0 <= length <= MAX_DEPTH:
        return Result(None, None, f"status {length}", *stats)
    chosen = result[:length]
    program = tuple(token for i in chosen for token in library.bodies[i])
    collected = tuple(
        tuple(
            token
            for i in found[k * MAX_DEPTH : k * MAX_DEPTH + lengths[k]]
            for token in library.bodies[i]
        )
        for k in range(n_found.value)
    )
    names = tuple(library.names[i] for i in chosen)
    stopped = STOPS.get(stop.value, "fits")
    return Result(program, names, "found", *stats, collected, stopped)
