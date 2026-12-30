"""Evaluate one bounded mark-28 program across independent argument stacks."""

from __future__ import annotations

import ctypes as ct
import random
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


def _values(seed=0):
    # Nonzero seeds use different integers to challenge the initial guesses.
    rng = random.Random(seed)
    values = (
        (-2, -5, 4, 7, 9, 11, 12, 13, 14, 15)
        if seed
        else (0, 1, 2, -1, 3, -3, 5, 6, 8, 10)
    )
    integers = [Int(i) for i in values]

    def value(x):
        return Lst(tuple(map(value, x))) if isinstance(x, list) else Int(x)

    lists = (
        []
        if seed
        else [
            value(xs)
            for xs in (
                [],
                [0],
                [1],
                [3, -3],
                [0, 0],
                [3, 1, 2, 2],
                [-1, 2, 7, 0, 4, 1],
                [[]],
                [[1]],
                [[0, 1], [2, 3]],
                [[0], []],
                [[], 2],
                [1, [1]],
            )
        ]
    )

    def draw():
        return rng.choice(integers)

    for n in (1, 2, 3, 4, 5, 6, 7, 9):
        lists.append(Lst(tuple(draw() for _ in range(n))))
        lists.append(Lst(tuple(Lst((draw(), draw())) for _ in range(n))))
        lists.append(Lst(tuple(draw() if j % 2 else Lst((draw(),)) for j in range(n))))
    return {"i": integers, "l": lists}


def _examples(args, pool, seed=0):
    if not args:
        return [()]
    xs = pool[args[0]]
    if len(args) == 1:
        return [(x,) for x in xs]
    # Cover each argument in each slot without paying for their product.
    rng = random.Random(seed + 7)
    ys = pool[args[1]]
    pairs = [(x, rng.choice(ys)) for x in xs] + [(rng.choice(xs), y) for y in ys]
    if args[0] == args[1]:
        pairs.extend(zip(xs, ys, strict=True))
    else:
        for x in (Int(-2), Int(7)) if seed else (Int(0), Int(1), Int(4)):
            for y in pool["l"][2::5]:
                pairs.append((y, x) if args[0] == "l" else (x, y))
    return sorted(set(pairs), key=repr)


def predict_result_kinds(words):
    """Guess integer (1), list (2) or unknown (0) from synthetic calls.

    The prediction can miss exceptional inputs. Use it for speculative
    scheduling only. A successful program still needs full verification.
    """
    probe = Probe()
    pool = _values()
    panels = {args: _examples(args, pool) for args in {w.args for w in words}}
    kinds = []
    for w in words:
        results = probe(w.body, panels[w.args])
        valid = [v for v in results if v is not None]
        if len(valid) < (4 if w.args else 1):
            kinds.append(0)
        elif all(isinstance(v, Int) for v in valid):
            kinds.append(1)
        elif all(isinstance(v, Lst) for v in valid):
            kinds.append(2)
        else:
            kinds.append(0)
    return kinds
