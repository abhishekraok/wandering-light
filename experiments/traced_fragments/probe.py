"""Evaluate one bounded mark-28 program across independent argument stacks."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

from experiments.learned_words.beam import _encode_value, compile_native
from wandering_light.stack_machine import MARK_OPS, Bool, Int, Lst, Mark, Sym

CHUNK = 16
MAX_TOKENS = 2048
VALUE_WIRE = 2048  # At most two cells for each of the VM's 1024 value nodes.
INVALID = 2**32 - 1
I64, U32, U8 = ct.c_int64, ct.c_uint32, ct.c_uint8


@cache
def _engine():
    lib = compile_native(Path(__file__).with_suffix(".cpp"))
    opcode = lib.probe_opcode
    opcode.argtypes, opcode.restype = (ct.c_uint,), ct.c_char_p
    names = tuple(opcode(i).decode("ascii") for i in range(len(MARK_OPS)))
    run = lib.traced_probe_v1
    run.argtypes = (
        ct.POINTER(U8),
        ct.c_size_t,
        ct.POINTER(I64),
        ct.c_size_t,
        ct.POINTER(U32),
        ct.c_uint,
        ct.POINTER(U32),
        ct.POINTER(I64),
        U32,
    )
    run.restype = None
    return run, names


def _decode(wire, position, names):
    def value():
        nonlocal position
        tag = wire[position]
        position += 1
        if tag == 4:
            return Mark()
        arg = wire[position]
        position += 1
        if tag == 0:
            return Int(arg)
        if tag == 1:
            return Bool(bool(arg))
        if tag == 2:
            return Lst(tuple(value() for _ in range(arg)))
        return Sym(names[arg])

    return value()


class Probe:
    def __init__(self):
        self.run, self.names = _engine()
        self.opcodes = {name: i for i, name in enumerate(self.names)}

    def __call__(
        self, body: tuple[str, ...], examples: list[tuple[Int | Lst, ...]]
    ) -> list[Int | Lst | None]:
        """Return singleton Int/Lst results using the VM's 2,048 fuel per pair."""
        if len(body) > MAX_TOKENS:
            return [None] * len(examples)
        try:
            tokens = (U8 * len(body))(*(self.opcodes[op] for op in body))
        except (KeyError, TypeError):
            return [None] * len(examples)
        result = []
        for start in range(0, len(examples), CHUNK):
            batch = examples[start : start + CHUNK]
            offsets, wire = [0], []
            for stack in batch:
                values = [len(stack)]
                try:
                    if len(stack) <= 32:
                        for item in stack:
                            _encode_value(item, values, self.opcodes)
                        if len(values) <= 8192:
                            wire.extend(values)
                except (KeyError, OverflowError, RecursionError):
                    pass
                offsets.append(len(wire))
            indices = (U32 * len(batch))()
            output = (I64 * (len(batch) * VALUE_WIRE))()
            self.run(
                tokens,
                len(tokens),
                (I64 * len(wire))(*wire),
                len(wire),
                (U32 * len(offsets))(*offsets),
                len(batch),
                indices,
                output,
                len(output),
            )
            result.extend(
                None if offset == INVALID else _decode(output, offset, self.names)
                for offset in indices
            )
        return result
