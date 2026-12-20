"""Search with a fixed word library. No task metadata or hidden pairs here."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

from experiments.learned_words.beam import compile_native, encode_examples
from wandering_light.stack_machine import MARK_OPS

from .words import expand_path, vocabulary

UINT = ct.c_uint
PTR = ct.POINTER(UINT)


@cache
def engine():
    library = compile_native(Path(__file__).with_suffix(".cpp"))
    opcode = library.fragment_opcode
    opcode.argtypes = (UINT,)
    opcode.restype = ct.c_char_p
    opcodes = {opcode(i).decode("ascii"): i for i in range(len(MARK_OPS))}
    search = library.fragment_search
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
        UINT,
        PTR,
        ct.POINTER(ct.c_uint64),
    )
    search.restype = ct.c_int
    return search, opcodes


class Solver:
    def __init__(self, words=None):
        self.search, self.opcodes = engine()
        self.words = vocabulary() if words is None else words
        specs = []
        data = []
        for word in self.words:
            types = [" il".index(k) for k in word.args.ljust(2)]
            specs.extend((len(data), len(word.body), *types, word.commutes))
            data.extend(self.opcodes[k] for k in word.body)
        self.specs = (UINT * len(specs))(*specs)
        self.data = (ct.c_uint8 * len(data))(*data)

    def solve(self, inputs, outputs, *, attempts, costs=None, seconds=120, joins=0.0):
        """Reserve a fraction of attempts for inverse lookups after forward search."""
        if not 1 <= len(inputs) <= 16 or len(inputs) != len(outputs):
            raise ValueError("expected 1-16 matched examples")
        if not 0 < attempts < 2**64 or not 0 < seconds < 2**32 / 1000:
            raise ValueError("bad budget")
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
        path = (UINT * 128)()
        stats = (ct.c_uint64 * 6)()
        length = (
            -4
            if wire is None
            else self.search(
                wire,
                len(wire),
                len(inputs),
                len(costs),
                self.specs,
                self.data,
                len(self.data),
                (UINT * len(costs))(*costs),
                attempts,
                reserved,
                int(seconds * 1000),
                path,
                stats,
            )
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
        if length >= 0:
            program, actions = expand_path(path[:length], self.words, wire[0])
        return {
            "program": program,
            "actions": actions,
            "termination": term,
            "attempts": stats[0],
            "retained": stats[1],
            "cost": stats[2],
            "executions": stats[3],
            "join_attempts": stats[4],
            "joined": bool(stats[5]),
        }
