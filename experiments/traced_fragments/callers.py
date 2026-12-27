"""Learn an operation by checking the programs that use it."""

from __future__ import annotations

import ctypes as ct
from collections import defaultdict
from dataclasses import dataclass

from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS

from .probe import MAX_TOKENS, Probe


@dataclass(frozen=True)
class CallSite:
    """The missing operation consumes args (deepest first) and returns one value.

    Only the final answer needs to be an integer or a list. Both sides
    are expanded mark-28 instructions. The prefix may leave other
    values underneath the arguments for the suffix to use.
    """

    args: str
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "before", tuple(self.before))
        object.__setattr__(self, "after", tuple(self.after))

    def fill(self, program):
        return (*self.before, *program, *self.after)


class _Site(ct.Structure):
    _fields_ = (
        ("before", ct.POINTER(ct.c_uint8)),
        ("before_length", ct.c_uint),
        ("after", ct.POINTER(ct.c_uint8)),
        ("after_length", ct.c_uint),
        ("left", ct.c_uint),
        ("right", ct.c_uint),
    )


def _encode(sites, count, opcodes):
    if len(sites) != count:
        raise ValueError("expected one call site per example")
    args = sites[0].args
    if args not in ("i", "l", "ii", "il", "li", "ll") or any(
        s.args != args for s in sites
    ):
        raise ValueError("expected one shared signature with one or two arguments")
    left, right = (" il".index(t) for t in args.ljust(2))

    def tokens(ops):
        if len(ops) > MAX_TOKENS:
            raise ValueError("caller exceeds program limit")
        try:
            return (ct.c_uint8 * len(ops))(*(opcodes[k] for k in ops))
        except (TypeError, KeyError) as exc:
            raise ValueError("expected mark-28 instructions") from exc

    # ctypes keeps the embedded arrays alive for this invocation.
    return (_Site * count)(
        *(
            _Site(
                tokens(s.before),
                len(s.before),
                tokens(s.after),
                len(s.after),
                left,
                right,
            )
            for s in sites
        )
    )


def _checker(inputs, outputs, sites, *, screen=False):
    probe = Probe()
    groups = defaultdict(list)
    checks = []
    # Reject a bad remembered body on a cheap example before running the batch.
    # Still require the full replay with the original fuel and stack limits.
    first = None
    if screen and len(inputs) > 1:
        first = min(range(len(inputs)), key=lambda i: len(inputs[i]) + len(outputs[i]))
    for i, (src, dst, site) in enumerate(zip(inputs, outputs, sites, strict=True)):
        pair = parse_stack(src, basis=BASIS), parse_stack(dst, basis=BASIS)
        if i == first:
            checks.append((site, [pair]))
        groups[site].append(pair)
    checks.extend(groups.items())

    def matches(body):
        for site, examples in checks:
            xs, ys = zip(*examples, strict=True)
            values = probe(site.fill(body), list(xs))
            if any(v is None or (v,) != y for v, y in zip(values, ys, strict=True)):
                return False
        return True

    return matches


def _check_fits(result, inputs, outputs, sites):
    """One fuel limit applies to the complete caller, including its prefix."""
    if result["program"] is None:
        return
    matches = _checker(inputs, outputs, sites)
    if "candidates" in result:
        fits = [f for f in result["candidates"] if matches(f["program"])]
        result["candidates"] = fits
        if fits:
            for key in ("program", "actions", "cost"):
                result[key] = fits[0][key]
            return
    elif matches(result["program"]):
        return
    result.update(program=None, actions=None, cost=None, termination="failed-replay")


@dataclass(frozen=True)
class Repair:
    """The full program, the learned component and the work of this request."""

    program: tuple[str, ...] | None
    component: tuple[str, ...] | None
    attempts: int
    reused: bool


class RepairMemory:
    """Try previously successful components for the same name, most recent first."""

    def __init__(self, solver):
        self.solver = solver
        self._answers = defaultdict(list)

    def repair(self, name, site: CallSite, inputs, outputs, *, attempts) -> Repair:
        """Use a stable name, or None to share by argument types alone.

        Check the supplied examples with a 2,048 fuel limit per whole program.
        """
        if not 1 <= len(inputs) <= 16 or len(outputs) != len(inputs):
            raise ValueError("expected 1-16 matched examples")
        if not 1 <= attempts < 2**64:
            raise ValueError("bad budget")
        cases = [site] * len(inputs)
        bank = self._answers[name, site.args]
        if bank:
            matches = _checker(inputs, outputs, cases, screen=len(bank) > 1)
            for k, p in enumerate(bank):
                if matches(p):
                    # A type-agnostic implementation (e.g. identity) could
                    # otherwise bypass the cold solver's argument checks.
                    check = self.solver.solve(
                        inputs, outputs, callers=cases, attempts=0
                    )
                    if check["termination"] != "budget":
                        return Repair(None, None, 0, False)
                    bank.insert(0, bank.pop(k))
                    return Repair(site.fill(p), p, 0, True)
        result = self.solver.solve(inputs, outputs, callers=cases, attempts=attempts)
        p = result["program"]
        if p is None:
            return Repair(None, None, result["attempts"], False)
        bank.insert(0, p)
        return Repair(site.fill(p), p, result["attempts"], False)
