"""Search with a fixed word library. No task metadata or hidden pairs here."""

from __future__ import annotations

import ctypes as ct
import math
import time
from collections.abc import Mapping
from functools import cache, lru_cache
from operator import index
from os import getpid
from pathlib import Path
from threading import get_ident
from weakref import finalize

import numpy as np

from experiments.learned_words.beam import compile_native, encode_examples
from wandering_light.stack_machine import MARK_OPS

from .callers import CallSite, _check_fits, _encode, _Site
from .words import expand_path, vocabulary

UINT = ct.c_uint
PTR = ct.POINTER(UINT)
_Accept = ct.CFUNCTYPE(ct.c_int, PTR, UINT)
PATH_LIMIT = 128
MAX_FITS = 64
N_EFFECTS = 24  # EffectIndex in effect.hpp
MAX_CONTRASTS = 128
Contrast = (ct.c_double * N_EFFECTS) * 2


class _Extension(ct.Structure):
    _fields_ = tuple(
        (name, ct.c_uint64) for name in ("forward", "reserved", "max_executions")
    )


def join_reserve(attempts, joins):
    """An inverse probe and its VM check need at least two attempts."""
    reserved = min(attempts, int(attempts * joins))
    return reserved if reserved >= 2 else 0


def extension_budget(attempts, joins, maximum, cutoff):
    """Split a larger total allowance without changing the available search moves."""
    maximum, cutoff = index(maximum), index(cutoff)
    if not (attempts < maximum < 2**64 and 0 <= cutoff < 2**64):
        raise ValueError(
            "expected a larger attempt limit and a nonnegative execution cutoff"
        )
    original = join_reserve(attempts, joins)
    larger = join_reserve(maximum, joins)
    if bool(larger) != bool(original) or maximum - larger <= attempts - original:
        raise ValueError("extension must add forward work with the same join mode")
    return _Extension(maximum - larger, larger, cutoff)


class Fit(ct.Structure):
    _fields_ = (
        ("path", UINT * PATH_LIMIT),
        ("length", UINT),
        ("cost", UINT),
        ("attempts", ct.c_uint64),
    )


class OutputFit(ct.Structure):
    """An optional proposal from the direct search, to be checked after other fallbacks."""

    SINGLE, PAIR, CONSTANT = 1, 2, 3
    _fields_ = (
        *(
            (name, UINT)
            for name in (
                "kind",
                "nx",
                "nz",
                "left",
                "right",
                "x_list",
                "z_list",
                "y_list",
            )
        ),
        *((name, ct.c_int64) for name in ("a", "b", "denominator", "offset")),
        ("price", ct.c_double),
        ("x", UINT * PATH_LIMIT),
        ("z", UINT * PATH_LIMIT),
    )


_CompleteEarly = ct.CFUNCTYPE(ct.c_int, ct.POINTER(OutputFit))


class InverseSpec(ct.Structure):
    _fields_ = tuple(
        (name, UINT)
        for name in ("word", "argument", "left", "right", "cost", "start", "count")
    )


@cache
def engine():
    library = compile_native(Path(__file__).with_suffix(".cpp"))
    opcode = library.fragment_opcode
    opcode.argtypes = (UINT,)
    opcode.restype = ct.c_char_p
    opcodes = {opcode(i).decode("ascii"): i for i in range(len(MARK_OPS))}
    search = library.fragment_search_v14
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
        UINT,
        ct.POINTER(InverseSpec),
        ct.c_size_t,
        ct.POINTER(ct.c_uint8),
        ct.c_size_t,
        ct.c_void_p,
        PTR,
        UINT,
        UINT,
        ct.POINTER(_Extension),
        ct.c_int64,
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_uint64),
        ct.POINTER(_Site),
        UINT,
        ct.c_uint64,
        ct.POINTER(OutputFit),
        ct.POINTER(ct.c_uint8),
        _Accept,
        _CompleteEarly,
    )
    search.restype = ct.c_int
    library.fragment_memory_new.argtypes = ()
    library.fragment_memory_new.restype = ct.c_void_p
    library.fragment_memory_delete.argtypes = (ct.c_void_p,)
    library.fragment_memory_delete.restype = None
    library.fragment_memory_info.argtypes = (ct.c_void_p, ct.POINTER(ct.c_uint64))
    library.fragment_memory_info.restype = None
    search.library = library
    return search, opcodes


def accumulate_early_joins(total, row):
    """Count every subcall, including hits superseded by replay or correction."""
    if "early_join_attempts" in row:
        total.setdefault("early_join_attempts", 0)
        total["early_join_attempts"] += row["early_join_attempts"]
        total["early_joined"] = total.get("early_joined", False) or row["early_joined"]


class _Menu:
    """Match exact operations, never a recycled learn-N name or mutable price."""

    def __init__(self, words):
        counts = {}
        self.keys = []
        for w in words:
            body = w.args, tuple(w.body)
            instance = counts.get(body, 0)
            self.keys.append((body, instance))
            counts[body] = instance + 1


@lru_cache(maxsize=4)
def _align(first, second):
    # Duplicate operations retain separate slots. Cache only menu translations,
    # never request data, native states or transitions.
    ids = {key: i for i, key in enumerate(first.keys)}
    slots = [ids.get(key, len(ids) + j) for j, key in enumerate(second.keys)]
    return (UINT * len(slots))(*slots)


class SearchMemory:
    """Retain native word evaluations for one retry on identical ordered examples.

    Use `with SearchMemory() as memo:` or call close() to discard a pending
    request. Pass memory=memo to at most two solves within one worker thread.
    Costs and menus may change. Each solve rebuilds its chart, inverse rules
    and nested-call cache. Attempts still count proposals, while executions
    and work profiles count actual misses. Timeouts, clock-based joins and
    arena limits can therefore give different results from a cold search.
    """

    def __init__(self):
        self._api = engine()[0].library
        self._owner = id(self), getpid(), get_ident()
        self._first = self._request = None
        self._entered = self._busy = False
        self._ptr = self._api.fragment_memory_new()
        if not self._ptr:
            raise MemoryError("could not allocate search memory")
        self._release = finalize(self, self._api.fragment_memory_delete, self._ptr)

    def _check(self):
        if not self._release.alive or self._owner != (id(self), getpid(), get_ident()):
            raise RuntimeError("search memory closed or used outside its owner")
        if self._busy:
            raise RuntimeError("search memory in use")

    def _bind(self, solver, request):
        self._check()
        if solver.search.library is not self._api:
            raise RuntimeError("different native engine")
        if self._first is None:
            self._first, self._request = solver._menu, request
            return None
        if self._request is None:
            raise RuntimeError("search memory allows at most two solves")
        if self._request != request:
            raise ValueError(
                "expected the same ordered inputs and outputs for both solves"
            )
        self._request = None
        return _align(self._first, solver._menu)

    def info(self):
        """Capacity of values and all retained indexes, excluding scratch and allocator overhead."""
        self._check()
        counters = (ct.c_uint64 * 3)()
        self._api.fragment_memory_info(self._ptr, counters)
        return dict(zip(("values", "entries", "bytes"), counters, strict=True))

    def close(self):
        """Release this pair, including a first pass that will never be retried."""
        if self._release.alive:
            self._check()
            self._release()
            self._first = self._request = None

    def __enter__(self):
        self._check()
        if self._entered:
            raise RuntimeError("search memory already entered")
        self._entered = True
        return self

    def __exit__(self, *unused):
        self.close()


class Solver:
    def __init__(
        self,
        words=None,
        *,
        lazy=False,
        blocked=None,
        profile=False,
        cache_calls=False,
        compile_loops=False,
        inverses=None,
        early_joins=False,
        refine_joins=False,
        delay_by_type=False,
        probe_types=False,
        extension: tuple[int, int] | None = None,
        repair: bool = False,
    ):
        """Use handwritten joins for None and the supplied inverse menu otherwise.

        extension=(maximum attempts, execution cutoff) raises the forward
        and backward budgets once if the forward prefix is cheap enough.

        repair sets aside one fifth of the attempts for replacing a subtree
        in a partial answer after ordinary search, including joins, fails.

        probe_types guesses result kinds before search. A wrong prediction
        can miss a solution. Costs and answers still use actual executions.

        compile_loops translates inner calls to register code within each
        search. It works with or without caching individual call results.

        Each inverse is (word index, unknown argument index, input types,
        mark-28 body, price). Indices refer to operands from deepest first.
        The inverse takes the goal alone or the goal below one known operand.
        A mapping from original IDs to rules preserves IDs after filtering.
        """
        if extension is not None and (not lazy or early_joins):
            raise ValueError(
                "budget extension requires lazy search without early joins"
            )
        self.extension = extension
        if repair and (not lazy or extension is not None):
            raise ValueError("repair requires lazy search without budget extension")
        self.repair = repair
        if early_joins and not lazy:
            raise ValueError("early joins require lazy search")
        if refine_joins and not lazy:
            raise ValueError("refining joins requires lazy search")
        if delay_by_type and not lazy:
            raise ValueError("type delays require lazy search")
        self.delay_by_type = delay_by_type
        self.refine_joins = refine_joins
        self.early_joins = early_joins
        self.lazy = lazy
        self.cache_calls = cache_calls
        self.compile_loops = compile_loops
        self.search, self.opcodes = engine()
        self.words = vocabulary() if words is None else words
        self._menu = _Menu(self.words)
        self.predictions = None
        if probe_types:
            if (
                not lazy
                or profile
                or blocked is not None
                or inverses is not None
                or extension is not None
                or repair
            ):
                raise ValueError(
                    "type probes require lazy search without profiling, masks, "
                    "custom joins, extension or repair"
                )
            from .probe import predict_result_kinds

            self.predictions = (ct.c_uint8 * len(self.words))(
                *predict_result_kinds(self.words)
            )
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
        self._inverses = self._inverse_data = None
        if inverses is not None:
            rules = inverses.values() if isinstance(inverses, Mapping) else inverses
            self._inverses, self._inverse_data = self._pack_inverses(rules)
            self._inverse_ids = (
                tuple(inverses)
                if isinstance(inverses, Mapping)
                else range(len(self._inverses))
            )

    def _pack_inverses(self, inverses):
        specs, data = [], []
        for word_id, argument_index, args, body, inverse_price in inverses:
            if len(specs) == 1024:
                raise ValueError("at most 1024 inverse programs")
            f, x, price = map(index, (word_id, argument_index, inverse_price))
            if not 0 <= f < len(self.words) or not 1 <= price <= 160:
                raise ValueError("bad original word index or inverse price")
            forward = self.words[f].args
            if args not in {"i", "l", "ii", "il", "li", "ll"} or not 0 <= x < len(
                forward
            ):
                raise ValueError("bad inverse argument signature")
            if len(args) == 1:
                valid = x == 0 and (len(forward) == 1 or forward[0] == forward[1])
            else:
                valid = len(forward) == 2 and forward[1 - x] == args[1]
            if not valid:
                raise ValueError("inverse operand type does not match forward word")
            try:
                tokens = tuple(self.opcodes[op] for op in body)
            except KeyError as exc:
                raise ValueError(f"unknown inverse opcode {exc.args[0]!r}") from exc
            if not 1 <= len(tokens) <= 1024:
                raise ValueError("inverse body must have 1-1024 mark-28 tokens")
            left, right = (" il".index(kind) for kind in args.ljust(2))
            specs.append(InverseSpec(f, x, left, right, price, len(data), len(tokens)))
            data.extend(tokens)
        return (InverseSpec * len(specs))(*specs), (ct.c_uint8 * len(data))(*data)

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
        memory: SearchMemory | None = None,
        callers: list[CallSite] | None = None,
        output_fit: OutputFit | None = None,
        accept_early=None,
        complete_early=None,
    ):
        """Find a fit, optionally using SearchMemory for a retry on the same examples.

        On a first-fit miss, output_fit can receive a proposal for affine.complete.
        With callers, inputs and outputs describe whole programs. The result
        implements the missing operation. Use site.fill(program) to insert it.
        The fits limit counts proposals before whole-program replay.
        With callers, attempts=0 validates the invocation without proposing a body.
        When early joins are enabled, accept_early(program, actions) can decline
        the early proposal. After a miss or decline, complete_early(output_fit)
        can stop the search with termination "stopped" or return false to resume.
        It receives a copy of the proposal without pair fitting. The caller
        owns the alternative answer and accounts for any subsearch separately.
        """
        start_ns = time.monotonic_ns()
        if not 1 <= len(inputs) <= 16 or len(inputs) != len(outputs):
            raise ValueError("expected 1-16 matched examples")
        if (
            not (1 if callers is None else 0) <= attempts < 2**64
            or not 0 < seconds < 2**32 / 1000
        ):
            raise ValueError("bad budget")
        if not isinstance(fits, int) or not 1 <= fits <= MAX_FITS:
            raise ValueError(f"fits must be an integer in [1, {MAX_FITS}]")
        if output_fit is not None:
            if callers is not None or fits != 1:
                raise ValueError(
                    "output fitting expects first-fit search on whole programs"
                )
            output_fit.kind = 0
        if trace and fits != 1:
            raise ValueError("effect traces require fits=1")
        if self.lazy and (fits != 1 or trace or effect is not None):
            raise ValueError(
                "lazy search requires first-fit search without effects or trace"
            )
        sites = None
        if callers is not None:
            if (
                self.lazy
                or joins
                or forward_fraction is not None
                or trace
                or effect is not None
                or memory is not None
            ):
                raise ValueError("callers require plain forward search")
            sites = _encode(callers, len(inputs), self.opcodes)
        if memory is not None:
            request = tuple(inputs), tuple(outputs)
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
        if self.early_joins and (not joins or forward_fraction is not None):
            raise ValueError("early joins need an attempt-based join reserve")
        if self.refine_joins and (not joins or forward_fraction is not None):
            raise ValueError("refining joins requires an attempt-based join reserve")
        if (
            self.delay_by_type or self.predictions is not None
        ) and forward_fraction is not None:
            raise ValueError("type delays are incompatible with timed joins")
        if (
            accept_early is not None or complete_early is not None
        ) and not self.early_joins:
            raise ValueError("early decisions require early joins")
        if self.repair and forward_fraction is not None:
            raise ValueError("repair requires an attempt-based join budget")
        repair_budget = attempts // 5 if self.repair else 0
        attempts -= repair_budget
        reserved = join_reserve(attempts, joins)
        extension = None
        if self.extension is not None:
            if forward_fraction is not None:
                raise ValueError("extension requires an attempt-based search")
            extension = extension_budget(attempts, joins, *self.extension)
        synthesized = bool(reserved and self._inverses is not None)
        inverse_specs = self._inverses if synthesized else None
        inverse_data = self._inverse_data if synthesized else None
        if costs is None:
            costs = [w.cost for w in self.words]
        if len(costs) != len(self.words) or any(not 1 <= c <= 160 for c in costs):
            raise ValueError("one cost in [1,160] per word")
        wire = encode_examples(inputs, outputs, self.opcodes)
        decide = _Accept()
        failure = None
        if accept_early is not None:
            # ctypes cannot propagate Python exceptions through the C++ call.
            # Return immediately, then raise once the native frame has unwound.
            @_Accept
            def decide(indices, n):
                nonlocal failure
                try:
                    program, actions = expand_path(indices[:n], self.words, wire[0])
                    return int(bool(accept_early(program, actions)))
                except BaseException as exc:
                    failure = exc
                    return 1

        check = _CompleteEarly()
        if complete_early is not None:

            @_CompleteEarly
            def check(proposal):
                nonlocal failure
                try:
                    return int(
                        bool(
                            complete_early(
                                OutputFit.from_buffer_copy(proposal.contents)
                            )
                        )
                    )
                except BaseException as exc:
                    failure = exc
                    return 1

        path = (UINT * PATH_LIMIT)()
        stats = (ct.c_uint64 * 18)()
        slots = (Fit * fits)() if fits > 1 else None
        contrasts = (Contrast * MAX_CONTRASTS)() if trace else None
        prices = (UINT * len(costs))(*costs)
        # Charge validation and encoding before dividing the *same* remaining
        # clock between forward expansion and inverse lookups. Rounding just
        # one of two cutoffs to milliseconds distorted short solve windows.
        remap = memory._bind(self, request) if memory is not None else None
        try:
            if memory is not None:
                memory._busy = True  # ctypes releases the GIL during search.
            remaining_ns = int(seconds * 1_000_000_000) - (
                time.monotonic_ns() - start_ns
            )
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
                    2 if self.delay_by_type else self.lazy,
                    bool(self.cache_calls) | (bool(self.compile_loops) << 1),
                    synthesized,
                    inverse_specs,
                    len(inverse_specs) if synthesized else 0,
                    inverse_data,
                    len(inverse_data) if synthesized else 0,
                    memory._ptr if memory is not None else None,
                    remap,
                    self.early_joins,
                    self.refine_joins,
                    extension,
                    -1
                    if forward_fraction is None
                    else int(remaining_ns * forward_fraction),
                    self._blocked,
                    self._work,
                    sites,
                    0 if sites is None else len(sites),
                    repair_budget,
                    output_fit,
                    self.predictions,
                    decide,
                    check,
                )
        finally:
            if memory is not None:
                memory._busy = False
        if failure is not None:
            raise failure
        term = {
            -1: "exhausted",
            -2: "error",
            -3: "timeout",
            -4: "unsupported",
            -5: "arena",
            -6: "budget",
            -7: "stopped",
        }.get(length, "found")
        program = actions = None
        cost = stats[2]
        height = (
            len(callers[0].args) if callers is not None else (wire[0] if wire else 0)
        )
        if length >= 0 and not stats[6]:
            program, actions = expand_path(path[:length], self.words, height)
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
        if self.repair:
            result.update(
                repair_scans=stats[15],
                repair_attempts=stats[16],
                repaired=bool(stats[17]),
            )
        if extension is not None:
            result.update(
                prefix_executions=stats[13] if stats[12] else None,
                extended=bool(stats[14]),
            )
        if self.early_joins:
            result.update(early_join_attempts=stats[10], early_joined=bool(stats[11]))
        if synthesized:
            result["inverse_rule"] = (
                self._inverse_ids[stats[9] - 1] if stats[9] else None
            )
        if slots is not None:
            candidates = []
            for fit in slots[: stats[6]]:
                program, actions = expand_path(
                    fit.path[: fit.length], self.words, height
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
        if callers is not None:
            _check_fits(result, inputs, outputs, callers)
        if memory is not None:
            result["memory"] = memory.info()
        return result
