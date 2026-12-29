"""Try one more operation using the answer to another visible question.

Only independent submissions made in fewer attempts supply an operand.
The program for a peer is inlined, so its value on a new input is computed
by that program. A peer's grade is never needed.
"""

from __future__ import annotations

import ctypes as ct
import time
from functools import cache
from typing import NamedTuple

from experiments.learned_words.beam import encode_examples

from .search import PTR, UINT, engine
from .words import copy_at


class Donor(NamedTuple):
    index: int
    outputs: tuple[str, ...]
    program: tuple[str, ...]
    attempts: int


@cache
def _matcher():
    match = engine()[0].library.fragment_shared_v1
    match.argtypes = (
        ct.POINTER(ct.c_uint8),
        ct.c_size_t,
        PTR,
        UINT,
        ct.POINTER(ct.c_int64),
        ct.c_size_t,
        UINT,
        UINT,
        ct.POINTER(UINT * 3),
        UINT,
        ct.POINTER(ct.c_uint64),
    )
    match.restype = ct.c_int
    return match


def _matches(solver, question, donors, row):
    # Append one column per submitted answer. The search produces singleton stacks.
    columns = [d.outputs for d in donors]
    xs = [" ".join(values) for values in zip(question.inputs, *columns, strict=True)]
    wire = encode_examples(xs, question.outputs, solver.opcodes)
    if wire is None:
        return
    capacity = 64
    while True:
        out = ((UINT * 3) * capacity)()
        stats = (ct.c_uint64 * 3)()
        count = _matcher()(
            solver.data,
            len(solver.data),
            solver.specs,
            len(solver.words),
            wire,
            len(wire),
            len(xs),
            len(donors),
            out,
            capacity,
            stats,
        )
        if count < 0:
            raise RuntimeError("invalid batch search menu or wire")
        row["shared_attempts"] = row.get("shared_attempts", 0) + stats[0]
        row["shared_executions"] = row.get("shared_executions", 0) + stats[1]
        if count <= capacity:
            break
        capacity = count
    height = stats[2]
    slots = [*range(height), *donors]
    for j, a, b in out[:count]:
        yield j, height, (slots[a], slots[b]) if b < len(slots) else (slots[a],)


def _inline(height, word, args):
    if len(args) == 1:
        return args[0].program + word.body
    code = []
    cleanup = ("swap", "drop") * height
    for depth, arg in enumerate(args):
        if isinstance(arg, int):
            code.extend(copy_at(depth + height - 1 - arg))
        elif depth == 0 and arg.program[-len(cleanup) :] == cleanup:
            # The first subprogram can simply leave the original inputs in place.
            code.extend(arg.program[: -len(cleanup)])
        else:
            # Recreate a whole input stack above any previous argument.
            code.extend(copy_at(depth + height - 1) * height)
            code.extend(arg.program)
    return tuple(code) + word.body + cleanup


def _revise(solver, policy, question, row, donors, agrees):
    offers = []
    costs = None
    for j, height, args in _matches(solver, question, donors, row):
        if costs is None:
            costs = policy(question.inputs, question.outputs)
        price = int(costs[j]) + 3 * len(args)  # Same read price as a raw input.
        if row["program"] is not None and price >= row["cost"]:
            continue
        word = solver.words[j]
        path = _inline(height, word, args)
        work = sum(a.attempts for a in set(args) if isinstance(a, Donor))
        offers.append(((price, work, len(path)), path, word.name, args))
    for (price, _, _), path, name, args in sorted(offers, key=lambda x: x[0]):
        if not agrees(path, question):
            continue
        row["independent"] = {
            k: row.get(k) for k in ("program", "actions", "termination", "cost")
        }
        row.update(
            program=path,
            actions=("shared", name),
            termination="found",
            cost=price,
            shared=[
                {"input": a} if isinstance(a, int) else {"answer": a.index}
                for a in args
            ],
        )
        break


def revise_group(solver, policy, group, rows, limit, agrees):
    """Update answers in place, with all donor programs frozen before any revision."""
    bank = [
        Donor(i, q.outputs, tuple(r["program"]), r["attempts"])
        for (i, q), r in zip(group, rows, strict=True)
        if r["termination"] == "found" and r["program"] is not None
    ]
    for (i, question), row in zip(group, rows, strict=True):
        if row["termination"] not in {
            "found",
            "budget",
            "exhausted",
            "unsupported",
            "arena",
        }:
            continue
        threshold = limit if row["program"] is None else row["attempts"]
        donors = [d for d in bank if d.index != i and d.attempts < threshold]
        if not donors:
            continue
        start = time.monotonic()
        cpu = time.process_time()
        _revise(solver, policy, question, row, donors, agrees)
        row["search_seconds"] += time.monotonic() - start
        row["search_cpu_seconds"] += time.process_time() - cpu
