"""Infer examples for a filter or synthesize a length and indexed item."""

import signal
import time

from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import (
    Int,
    Lst,
    MachineError,
    format_value,
    parse_stack,
)
from wandering_light.stack_pbe import BASIS, run_program

from .search import accumulate_early_joins
from .words import copy_at


def _eligible(row):
    return len(row) == 1 and isinstance(row[0], Lst) and len(row[0].items) <= 192


def list_output(outputs):
    """Reserve attempts only when all shown outputs can be decomposed."""
    try:
        return bool(outputs) and all(
            _eligible(parse_stack(s, basis=BASIS)) for s in outputs
        )
    except MachineError:
        return False


def _spread(pairs):
    if len(pairs) <= 16:
        return pairs
    return [pairs[i * (len(pairs) - 1) // 15] for i in range(16)]


def solve_indexed(
    solver,
    policy,
    inputs,
    outputs,
    *,
    attempts,
    joins,
    deadline=None,
    timed_joins=False,
):
    """Search only shown examples and charge both subproblems to one attempt cap."""
    result = {
        "program": None,
        "actions": None,
        "attempts": 0,
        "executions": 0,
        "join_attempts": 0,
        "retained": 0,
        "cost": 0,
        "joined": False,
        "termination": "unsupported",
    }
    if not 1 <= len(inputs) == len(outputs) <= 16:
        return result
    try:
        given = [parse_stack(s, basis=BASIS) for s in inputs]
        wanted = [parse_stack(s, basis=BASIS) for s in outputs]
    except MachineError:
        return result
    height = len(given[0])
    if not 1 <= height < 32 or any(
        len(row) != height or any(not isinstance(x, (Int, Lst)) for x in row)
        for row in given
    ):
        return result
    if not all(map(_eligible, wanted)):
        return result

    def search(xs, ys, budget):
        if budget <= 0:
            result["termination"] = "budget"
            return None
        if deadline is not None and time.monotonic() >= deadline:
            result["termination"] = "timeout"
            return None
        try:
            costs = policy(xs, ys) if policy is not None else None
            clock = {}
            if deadline is not None:
                # Only split the time left after constructing the subproblem
                # and predicting its prices.
                left = deadline - time.monotonic()
                if left <= 0:
                    result["termination"] = "timeout"
                    return None
                clock["seconds"] = left * (budget / (attempts - result["attempts"]))
                if timed_joins:
                    clock["forward_fraction"] = 1 - joins
            row = solver.solve(
                xs, ys, attempts=budget, costs=costs, joins=joins, **clock
            )
        except TimeoutError:
            result["termination"] = "indexed_safety_timeout"
            return None
        except (MachineError, ValueError) as exc:
            result.update(termination="error", error=str(exc))
            return None
        for key in ("attempts", "executions", "join_attempts", "retained", "cost"):
            result[key] += row[key]
        result["skipped"] = result.get("skipped", 0) + row.get("skipped", 0)
        accumulate_early_joins(result, row)
        result["joined"] |= row["joined"]
        result["termination"] = row["termination"]
        return row if row["program"] is not None else None

    def capture(body):
        quote = ["[", *body, "]"]
        for j in reversed(range(height)):
            quote.extend([*copy_at(height + 1 - j), "cons"])
        return quote

    cleanup = ("swap", "drop") * height

    def verify(program, parts, route):
        program = (*program, *cleanup)
        safety = None
        try:
            if deadline is not None:
                # The worker arms a separate safety alarm. During Python
                # replay, shorten it if a single input could overrun the
                # solve budget. Never extend an earlier safety deadline.
                guard, _ = signal.getitimer(signal.ITIMER_REAL)
                start = time.monotonic()
                if start >= deadline:
                    result["termination"] = "timeout"
                    return None
                if deadline - start < guard:
                    safety = start + guard
                    signal.setitimer(signal.ITIMER_REAL, deadline - start)
            for xs, ys in zip(given, wanted, strict=True):
                if deadline is not None and time.monotonic() >= deadline:
                    result["termination"] = "timeout"
                    return None
                replay = run_program(program, xs)
                if deadline is not None and time.monotonic() >= deadline:
                    result["termination"] = "timeout"
                    return None
                if isinstance(replay, str) or replay[0] != ys:
                    result["termination"] = "exhausted"
                    return None
        except TimeoutError:
            result["termination"] = (
                "timeout" if safety is not None else "indexed_safety_timeout"
            )
            return None
        finally:
            if safety is not None:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, safety - time.monotonic())
                )
        rules = {
            label: part["inverse_rule"]
            for label, part in parts.items()
            if part.get("inverse_rule") is not None
        }
        if rules:
            result["indexed_inverse_rules"] = rules
        return result | {
            "program": program,
            "actions": tuple(parts),
            "termination": "found",
            "route": route,
        }

    items = [row[0].items for row in wanted]
    selected = [set(row) for row in items]
    for j in range(height):
        if attempts < 2 or not all(
            isinstance(row[j], Lst)
            and len(row[j].items) <= 192
            and tuple(x for x in row[j].items if x in keep) == out
            for row, keep, out in zip(given, selected, items, strict=True)
        ):
            continue
        pairs = [
            (row, x, x in keep)
            for row, keep in zip(given, selected, strict=True)
            for x in row[j].items
        ]
        if not pairs or all(keep == pairs[0][2] for _, _, keep in pairs):
            continue
        xs, ys = zip(
            *(
                (" ".join(map(format_value, (*row, x))), str(int(keep)))
                for row, x, keep in _spread(pairs)
            ),
            strict=True,
        )
        predicate = search(xs, ys, attempts // 2)
        if predicate is not None:
            quotation = (
                *copy_at(height),
                *predicate["program"],
                "swap",
                "drop",
                "1",
                "eq?",
            )
            program = [*copy_at(height - 1 - j), *capture(quotation), "filter"]
            if (
                found := verify(
                    program, {"indexed-filter": predicate}, "indexed-filter"
                )
            ) is not None:
                return found
        if result["termination"] in {"error", "arena", "indexed_safety_timeout"} or (
            result["termination"] == "timeout" and deadline is None
        ):
            return result
        break

    lengths = tuple(str(len(row)) for row in items)
    remaining = attempts - result["attempts"]
    length = search(inputs, lengths, max(1, remaining // 3) if remaining > 0 else 0)
    if length is None:
        return result
    parts = {"indexed-length": length}
    length = length["program"]
    if tuple(length[-len(cleanup) :]) != cleanup:
        return result | {"termination": "error"}
    program = [*length[: -len(cleanup)], *expand_program(("range",))]

    pairs = [(row, i) for row, values in enumerate(items) for i in range(len(values))]
    if pairs:
        # Supply the same aligned arguments at synthesis and runtime. A list
        # whose shown length is too short for an output is still captured whole.
        aligned = [
            j
            for j in range(height)
            if all(
                isinstance(row[j], Lst) and len(row[j].items) >= len(out)
                for row, out in zip(given, items, strict=True)
            )
        ][: 31 - height]
        xs, ys = [], []
        for row, i in _spread(pairs):
            args = (*given[row], Int(i), *(given[row][j].items[i] for j in aligned))
            xs.append(" ".join(map(format_value, args)))
            ys.append(format_value(items[row][i]))
        body = search(tuple(xs), tuple(ys), attempts - result["attempts"])
        if body is None:
            return result
        # The quotation starts with the map index underneath captured inputs.
        # Copy it above the inputs, add any aligned items, then remove the
        # original index after the synthesized body has left its result.
        quote = copy_at(height)
        at = expand_program(("at",))
        for k, j in enumerate(aligned):
            if f"copy-{len(aligned) - 1 - k}" in body["actions"]:
                quote.extend([*copy_at(height - j + k), *copy_at(k + 1), *at])
            else:
                # Preserve the compiled stack depths without indexing an
                # irrelevant list that may be shorter on a fresh input.
                quote.append("0")
        program.extend([*capture((*quote, *body["program"], "swap", "drop")), "map"])
        parts["indexed-item"] = body

    # Check every shown stack, including items omitted from the subsample.
    return verify(program, parts, "indexed-map") or result
