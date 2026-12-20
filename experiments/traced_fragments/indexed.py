"""Infer examples for a filter or synthesize a length and indexed item."""

from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import (
    Int,
    Lst,
    MachineError,
    format_value,
    parse_stack,
)
from wandering_light.stack_pbe import BASIS, run_program

from .words import copy_at


def list_output(outputs):
    if not outputs:
        return False
    first = parse_stack(outputs[0], basis=BASIS)
    return len(first) == 1 and isinstance(first[0], Lst)


def _spread(pairs):
    if len(pairs) <= 16:
        return pairs
    return [pairs[i * (len(pairs) - 1) // 15] for i in range(16)]


def solve_indexed(solver, policy, inputs, outputs, *, attempts, joins):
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
    if any(
        len(row) != 1 or not isinstance(row[0], Lst) or len(row[0].items) > 192
        for row in wanted
    ):
        return result

    def search(xs, ys, budget):
        if budget <= 0:
            result["termination"] = "budget"
            return None
        try:
            costs = policy(xs, ys) if policy is not None else None
            row = solver.solve(xs, ys, attempts=budget, costs=costs, joins=joins)
        except TimeoutError:
            result["termination"] = "timeout"
            return None
        except (MachineError, ValueError) as exc:
            result.update(termination="error", error=str(exc))
            return None
        for key in ("attempts", "executions", "join_attempts", "retained", "cost"):
            result[key] += row[key]
        result["joined"] |= row["joined"]
        result["termination"] = row["termination"]
        return row["program"]

    def capture(body):
        quote = ["[", *body, "]"]
        for j in reversed(range(height)):
            quote.extend([*copy_at(height + 1 - j), "cons"])
        return quote

    cleanup = ("swap", "drop") * height

    def verify(program, labels, route):
        program = (*program, *cleanup)
        try:
            for xs, ys in zip(given, wanted, strict=True):
                replay = run_program(program, xs)
                if isinstance(replay, str) or replay[0] != ys:
                    result["termination"] = "exhausted"
                    return None
        except TimeoutError:
            result["termination"] = "timeout"
            return None
        return result | {
            "program": program,
            "actions": labels,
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
            quotation = (*copy_at(height), *predicate, "swap", "drop", "1", "eq?")
            program = [*copy_at(height - 1 - j), *capture(quotation), "filter"]
            if (
                found := verify(program, ("indexed-filter",), "indexed-filter")
            ) is not None:
                return found
        if result["termination"] in {"timeout", "error", "arena"}:
            return result
        break

    lengths = tuple(str(len(row)) for row in items)
    remaining = attempts - result["attempts"]
    length = search(inputs, lengths, max(1, remaining // 3) if remaining > 0 else 0)
    if length is None:
        return result
    if tuple(length[-len(cleanup) :]) != cleanup:
        return result | {"termination": "error"}
    program = [*length[: -len(cleanup)], *expand_program(("range",))]
    labels = ("indexed-length",)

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
            quote.extend([*copy_at(height - j + k), *copy_at(k + 1), *at])
        program.extend([*capture((*quote, *body, "swap", "drop")), "map"])
        labels += ("indexed-item",)

    # Check every shown stack, including items omitted from the subsample.
    return verify(program, labels, "indexed-map") or result
