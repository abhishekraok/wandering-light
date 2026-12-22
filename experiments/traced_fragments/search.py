"""Search with a fixed word library. No task metadata or hidden pairs here."""

from __future__ import annotations

import ctypes as ct
import math
import time
from functools import cache
from pathlib import Path

import numpy as np

from experiments.learned_words.beam import compile_native, encode_examples
from wandering_light.stack_machine import MARK_OPS

from .words import expand_path, vocabulary

UINT = ct.c_uint
PTR = ct.POINTER(UINT)
PATH_LIMIT = 128
MAX_FITS = 64
N_EFFECTS = 24  # EffectIndex in effect.hpp
MAX_CONTRASTS = 128
Contrast = (ct.c_double * N_EFFECTS) * 2


class Fit(ct.Structure):
    _fields_ = (
        ("path", UINT * PATH_LIMIT),
        ("length", UINT),
        ("cost", UINT),
        ("attempts", ct.c_uint64),
    )


@cache
def engine():
    library = compile_native(Path(__file__).with_suffix(".cpp"))
    opcode = library.fragment_opcode
    opcode.argtypes = (UINT,)
    opcode.restype = ct.c_char_p
    opcodes = {opcode(i).decode("ascii"): i for i in range(len(MARK_OPS))}
    search = library.fragment_search_v4
    search.argtypes = (
        ct.POINTER(ct.c_int64),
        ct.c_size_t,
        UINT,
        UINT,
        PTR,
        ct.POINTER(ct.c_uint8),
        ct.c_size_t,
        PTR,
        ct.c_uint64,
        ct.c_uint64,
        ct.c_int64,
        PTR,
        ct.POINTER(ct.c_uint64),
        ct.POINTER(Fit),
        UINT,
        ct.POINTER(ct.c_double),
        ct.POINTER(Contrast),
        UINT,
        UINT,
        ct.c_int64,
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_uint64),
    )
    search.restype = ct.c_int
    return search, opcodes


class Solver:
    def __init__(
        self, words=None, *, lazy=False, blocked=None, profile=False, cache_calls=False
    ):
        self.lazy = lazy
        self.cache_calls = cache_calls
        self.search, self.opcodes = engine()
        self.words = vocabulary() if words is None else words
        shape = (len(self.words), 2, len(self.words))
        if profile and not lazy:
            raise ValueError("work profiles require lazy screening")
        self.work = np.zeros(shape, dtype=np.uint64) if profile else None
        self._work = (
            self.work.ctypes.data_as(ct.POINTER(ct.c_uint64)) if profile else None
        )
        self._blocked = None
        if blocked is not None:
            mask = np.array(blocked, dtype=np.uint8, order="C")
            if mask.shape != shape:
                raise ValueError("expected one pair of word masks per operation")
            self._blocked = mask.ctypes.data_as(ct.POINTER(ct.c_uint8))
        specs = []
        data = []
        for word in self.words:
            types = [" il".index(k) for k in word.args.ljust(2)]
            specs.extend((len(data), len(word.body), *types, word.commutes))
            data.extend(self.opcodes[k] for k in word.body)
        self.specs = (UINT * len(specs))(*specs)
        self.data = (ct.c_uint8 * len(data))(*data)

    def solve(
        self,
        inputs,
        outputs,
        *,
        attempts,
        costs=None,
        seconds=120,
        joins=0.0,
        forward_fraction=None,
        fits=1,
        trace=False,
        effect=None,
    ):
        """Find a fit, optionally deferring execution beyond the cheapest example."""
        start_ns = time.monotonic_ns()
        if not 1 <= len(inputs) <= 16 or len(inputs) != len(outputs):
            raise ValueError("expected 1-16 matched examples")
        if not 0 < attempts < 2**64 or not 0 < seconds < 2**32 / 1000:
            raise ValueError("bad budget")
        if not isinstance(fits, int) or not 1 <= fits <= MAX_FITS:
            raise ValueError(f"fits must be an integer in [1, {MAX_FITS}]")
        if trace and fits != 1:
            raise ValueError("effect traces require fits=1")
        if self.lazy and (fits != 1 or trace or effect is not None):
            raise ValueError(
                "lazy search requires first-fit search without effects or trace"
            )
        if self.lazy:
            order = sorted(
                range(len(inputs)), key=lambda i: len(inputs[i]) + len(outputs[i])
            )
            inputs = tuple(inputs[i] for i in order)
            outputs = tuple(outputs[i] for i in order)
        if effect is not None:
            effect = tuple(effect)
            if len(effect) != N_EFFECTS + 1 or not all(map(math.isfinite, effect)):
                raise ValueError(
                    f"effect requires {N_EFFECTS} finite weights and an intercept"
                )
            effect = (ct.c_double * (N_EFFECTS + 1))(*effect)
        if forward_fraction is not None and not 0 <= forward_fraction <= 1:
            raise ValueError("forward_fraction must be a fraction in [0, 1]")
        if not 0 <= joins <= 1:
            raise ValueError("joins must be a fraction in [0, 1]")
        reserved = min(attempts, int(attempts * joins))
        if reserved < 2:
            reserved = 0  # An inverse probe and its VM check need two attempts.
        if costs is None:
            costs = [w.cost for w in self.words]
        if len(costs) != len(self.words) or any(not 1 <= c <= 160 for c in costs):
            raise ValueError("one cost in [1,160] per word")
        wire = encode_examples(inputs, outputs, self.opcodes)
        path = (UINT * PATH_LIMIT)()
        stats = (ct.c_uint64 * 9)()
        slots = (Fit * fits)() if fits > 1 else None
        contrasts = (Contrast * MAX_CONTRASTS)() if trace else None
        prices = (UINT * len(costs))(*costs)
        # Charge validation and encoding before dividing the *same* remaining
        # clock between forward expansion and inverse lookups. Rounding just
        # one of two cutoffs to milliseconds distorted short solve windows.
        remaining_ns = int(seconds * 1_000_000_000) - (time.monotonic_ns() - start_ns)
        if wire is None:
            length = -4
        elif remaining_ns <= 0:
            length = -3
        else:
            length = self.search(
                wire,
                len(wire),
                len(inputs),
                len(costs),
                self.specs,
                self.data,
                len(self.data),
                prices,
                attempts,
                reserved,
                remaining_ns,
                path,
                stats,
                slots,
                fits if slots is not None else 0,
                effect,
                contrasts,
                self.lazy,
                self.cache_calls,
                -1
                if forward_fraction is None
                else int(remaining_ns * forward_fraction),
                self._blocked,
                self._work,
            )
        term = {
            -1: "exhausted",
            -2: "error",
            -3: "timeout",
            -4: "unsupported",
            -5: "arena",
            -6: "budget",
        }.get(length, "found")
        program = actions = None
        cost = stats[2]
        if length >= 0 and not stats[6]:
            program, actions = expand_path(path[:length], self.words, wire[0])
        result = {
            "program": program,
            "actions": actions,
            "termination": term,
            "attempts": stats[0],
            "retained": stats[1],
            "cost": cost,
            "executions": stats[3],
            "join_attempts": stats[4],
            "joined": bool(stats[5]),
            "skipped": stats[8],
        }
        if slots is not None:
            candidates = []
            for fit in slots[: stats[6]]:
                program, actions = expand_path(
                    fit.path[: fit.length], self.words, wire[0]
                )
                candidates.append(
                    {
                        "program": program,
                        "actions": actions,
                        "cost": fit.cost,
                        "attempts": fit.attempts,
                    }
                )
            if candidates:
                first = candidates[0]
                result.update(
                    program=first["program"],
                    actions=first["actions"],
                    cost=first["cost"],
                )
                if term != "found":
                    result["termination"] = f"found_{term}"
            elif length >= 0:
                candidates.append(
                    {
                        "program": program,
                        "actions": actions,
                        "cost": cost,
                        "attempts": stats[0],
                    }
                )
            result["candidates"] = candidates
        if contrasts is not None:
            result["contrasts"] = [[list(a), list(b)] for a, b in contrasts[: stats[7]]]
        return result
