"""Run one capped fragment search cell. Raw rows are usable as training labels."""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import platform
import signal
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import process_time

import numpy as np

from experiments.learned_words.run import (
    BANDS,
    GRADE_SECONDS,
    _alarm,
    band,
    companions,
    fresh,
    provenance,
    sha256,
    summarize,
    tuning,
)
from experiments.world_behaviours import dev_split
from wandering_light.macro_actions import LIBRARY
from wandering_light.stack_machine import run_body
from wandering_light.stack_pbe import load
from wandering_light.stack_pbe_eval import _matches, grade

from . import affine, inverses, stopping, stream, verification, work
from .indexed import list_output, solve_indexed
from .library import learned_words
from .policy import Policy, features
from .rank import pick
from .search import (
    OutputFit,
    Solver,
    accumulate_early_joins,
    extension_budget,
    join_reserve,
)
from .words import vocabulary

# Construct once before fork. Neither the engine nor the policy receives a Task.
SOLVER = None
POLICY = None
CONFIG = None
RANKER = None
EFFECT = None


def first_counterexample(program, pairs, seconds):
    run_body.cache_clear()
    signal.signal(signal.SIGALRM, _alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, min(GRADE_SECONDS, seconds))
        return next(
            (i for i, (x, y) in enumerate(pairs) if not _matches(program, x, y)),
            None,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        run_body.cache_clear()


def solve_with_counterexamples(
    solver, task, *, attempts, seconds, costs, joins, record_first=False
):
    """Use hidden training examples to challenge first fits under one work cap."""
    if task.split != "train" or tuning(task.behaviour):
        raise ValueError("counterexamples require a mining task outside tune")
    pairs = list(zip(task.held_out_inputs, task.held_out_outputs, strict=True))
    inputs, outputs = list(task.inputs), list(task.outputs)
    deadline = time.monotonic() + seconds
    work = dict.fromkeys(
        ("attempts", "executions", "retained", "join_attempts", "skipped"), 0
    )
    early = {}
    extra_pairs, failed_fits = [], []
    first, calls = None, 0
    while True:
        started = time.monotonic()
        remaining = deadline - started
        if remaining <= 0:
            result = {"program": None, "actions": None, "termination": "timeout"}
            break
        if record_first and not calls:
            cpu_start = process_time()
        result = solver.solve(
            tuple(inputs),
            tuple(outputs),
            attempts=attempts - work["attempts"],
            seconds=remaining,
            costs=costs,
            joins=joins,
        )
        result.setdefault("skipped", 0)
        accumulate_early_joins(early, result)
        if record_first:
            calls += 1
            if calls == 1:
                # The challenger can clear the fit in place. Save it before feedback.
                first = result | {
                    "solve_seconds": time.monotonic() - started,
                    "solve_cpu_seconds": process_time() - cpu_start,
                    "solved": None,
                }
        for key in work:
            work[key] += result[key]
        program = result["program"]
        if program is None or len(inputs) == 16 or work["attempts"] >= attempts:
            break
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                raise TimeoutError
            index = first_counterexample(program, pairs, remaining)
        except TimeoutError:
            result.update(
                program=None, actions=None, termination="counterexample_timeout"
            )
            break
        if index is None or index in extra_pairs:
            break
        failed_fits.append((index, result["actions"], result["attempts"]))
        extra_pairs.append(index)
        x, y = pairs[index]
        inputs.append(x)
        outputs.append(y)
    row = (
        result | work | early | {"extra_pairs": extra_pairs, "failed_fits": failed_fits}
    )
    if record_first:
        row.update(first=first, search_calls=calls, role="training_result")
    return row


def _grade_first(row, task):
    """Report the shown-only submission independently of what the learner sees."""
    first = row["first"]
    if first["program"] == row.get("program"):
        first.update(shown=row.get("shown"), solved=row["solved"])
        return
    # A rejected hidden pair establishes failure but doesn't certify the shown
    # grade. Replay only superseded submissions, outside the search budget.
    _grade_replay(first, task)


def _grade_replay(first, task):
    run_body.cache_clear()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(GRADE_SECONDS)
    try:
        score = grade(first["program"], task, empty_is_identity=True)
        first.update(shown=score.shown, solved=score.solved)
    except TimeoutError:
        first["termination"] = "grade_timeout"
    finally:
        signal.alarm(0)
        run_body.cache_clear()


def _metadata(task):
    traced = "traced" in task.tags
    return {
        "behaviour": task.behaviour,
        "band": band(task) if traced else dev_split.band(task.length),
        "family": task.tags[2] if traced else dev_split.source(task.behaviour),
        "solved": None,
    }


def _early_decision(task, row):
    if getattr(CONFIG, "verify_early", False):
        if CONFIG.slice != "mine" or task.split != "train" or tuning(task.behaviour):
            raise ValueError("early verification is for training requests only")
        row["checked_exit"] = None

        def check(program, actions):
            run_body.cache_clear()
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(GRADE_SECONDS)
            try:
                label = verification.label(program, task)
            finally:
                signal.alarm(0)
                run_body.cache_clear()
            row["checked_exit"] = {
                "program": program,
                "actions": actions,
                "shown": label.shown,
                "solved": label.solved,
            }
            return label.solved

        return check

    if getattr(CONFIG, "predict_early", False):
        inputs, outputs = task.inputs, task.outputs

        def predict(program, actions):
            score, commit = stopping.decide(
                POLICY.model, inputs, outputs, program, features
            )
            row["decision"] = {
                "program": program,
                "actions": actions,
                "score": score,
                "commit": bool(commit),
            }
            return commit

        return predict
    return None


def _indexed(task, attempts, deadline=None):
    run_body.cache_clear()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(GRADE_SECONDS)
    try:
        solver = SOLVER
        if getattr(CONFIG, "predict_early", False) or getattr(
            CONFIG, "early_completion", False
        ):
            # Only the original request uses the stopping rule and checkpoint.
            solver = copy.copy(SOLVER)
            solver.early_joins = False
        return solve_indexed(
            solver,
            POLICY,
            task.inputs,
            task.outputs,
            attempts=attempts,
            joins=CONFIG.joins,
            deadline=deadline,
            timed_joins=CONFIG.timed_joins,
        )
    finally:
        signal.alarm(0)
        run_body.cache_clear()


def _charge(total, part):
    for key in ("attempts", "executions", "join_attempts", "retained", "skipped"):
        total[key] = total.get(key, 0) + part.get(key, 0)
    accumulate_early_joins(total, part)


def solve_one(task, *, submit_only=False):
    ungraded = submit_only or getattr(CONFIG, "feedback", None) == "ungraded"
    if ungraded:
        if getattr(CONFIG, "verify_early", False):
            raise ValueError("ungraded search cannot verify early proposals")
        if getattr(CONFIG, "counterexamples", False):
            raise ValueError("ungraded search cannot request counterexamples")
        row = {
            "behaviour": task.behaviour,
            "graded": False,
            "shown": None,
            "solved": None,
            "submitted": False,
        }
    else:
        row = _metadata(task)
    try:
        cpu_start = process_time()
        start = time.monotonic()
        costs = None if POLICY is None else POLICY(task.inputs, task.outputs)
        # A deliberate solve deadline is an evaluation budget. The separate
        # safety timeout (including the grader alarm) stays unscored.
        allowance = CONFIG.solve_ms / 1000 if CONFIG.solve_ms else None
        decompose = CONFIG.indexed and list_output(task.outputs)
        remaining = allowance - (time.monotonic() - start) if allowance else 120
        if remaining <= 0:
            return row | {
                "termination": "time_budget",
                "solved": None if ungraded else False,
                "program": None,
                "search_seconds": time.monotonic() - start,
                "search_cpu_seconds": process_time() - cpu_start,
                "attempts": 0,
                "executions": 0,
            }
        proposal = OutputFit() if getattr(CONFIG, "affine", False) else None
        direct = CONFIG.attempts
        if decompose:
            reserve = getattr(CONFIG, "indexed_reserve", 50)
            direct = max(1, direct * (100 - reserve) // 100)
        reserved = CONFIG.attempts - direct
        early = {}

        def complete_early(fit):
            if reserved:
                early.update(_indexed(task, min(1000, reserved)))
            else:
                early.update(program=None, termination="budget")
            if fit.kind == OutputFit.SINGLE:
                affine.complete(early, fit, SOLVER.words, task.inputs, task.outputs)
            # An interrupted subsearch must remain unscored.
            return early["termination"] not in {"budget", "exhausted", "unsupported"}

        if getattr(CONFIG, "counterexamples", False):
            row.update(
                solve_with_counterexamples(
                    SOLVER,
                    task,
                    attempts=direct,
                    seconds=remaining,
                    costs=costs,
                    joins=CONFIG.joins,
                    record_first=bool(getattr(CONFIG, "stream", None)),
                )
            )
        else:
            row.update(
                SOLVER.solve(
                    task.inputs,
                    task.outputs,
                    attempts=direct,
                    seconds=remaining / 2 if decompose and allowance else remaining,
                    forward_fraction=1 - CONFIG.joins if CONFIG.timed_joins else None,
                    costs=costs,
                    joins=CONFIG.joins,
                    fits=CONFIG.fits,
                    trace=CONFIG.trace,
                    effect=EFFECT,
                    output_fit=proposal,
                    accept_early=_early_decision(task, row),
                    complete_early=complete_early
                    if getattr(CONFIG, "early_completion", False)
                    else None,
                )
            )
        if early:
            if decompose:
                paid = early["attempts"]
                row.update(early_indexed_attempts=paid, indexed_attempts=paid)
                reserved -= paid
            if row["termination"] == "stopped":
                _charge(early, row)
                row.update(early)
                row["early_completion"] = early.get("route", early.get("affine"))
            else:
                _charge(row, early)
        if decompose and (
            row["termination"] in {"budget", "exhausted"}
            or (allowance and row["termination"] == "timeout")
        ):
            fallback = _indexed(
                task, reserved, start + allowance if allowance else None
            )
            row["indexed_attempts"] = (
                row.get("indexed_attempts", 0) + fallback["attempts"]
            )
            _charge(fallback, row)
            row.update(fallback)
        if proposal is not None:
            affine.complete(row, proposal, SOLVER.words, task.inputs, task.outputs)
        candidates = row.get("candidates", [])
        if candidates:
            row["selected"] = pick(candidates, SOLVER.words, RANKER)
            choice = candidates[row["selected"]]
            for name in ("actions", "program", "cost"):
                row[name] = choice[name]
        row["search_seconds"] = time.monotonic() - start
        row["search_cpu_seconds"] = process_time() - cpu_start
        if ungraded:
            row["submitted"] = row["program"] is not None
            return row
        if allowance and (
            row["termination"] == "timeout"
            or (
                row["search_seconds"] > allowance
                and (
                    row["program"] is not None
                    or (
                        "indexed_attempts" in row
                        and row["termination"] in {"budget", "exhausted"}
                    )
                )
            )
        ):
            # Include serialization and expansion in time to return a solution.
            row.update(
                termination="time_budget", program=None, actions=None, solved=False
            )
        elif row["program"] is None:
            if row["termination"] in {"exhausted", "budget", "unsupported", "arena"}:
                row["solved"] = False
        else:
            print("grading", task.behaviour, file=sys.stderr, flush=True)
            run_body.cache_clear()
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(GRADE_SECONDS)
            try:
                checked = row.get("checked_exit")
                if checked and checked["program"] == row["program"]:
                    score = verification.PracticeLabel(
                        checked["shown"], checked["solved"]
                    )
                elif getattr(CONFIG, "selective_verification", False):
                    score = verification.label(row["program"], task)
                else:
                    score = grade(row["program"], task, empty_is_identity=True)
                if CONFIG.slice == "mine":
                    for i, c in enumerate(candidates):
                        label = (
                            score
                            if i == row["selected"]
                            else grade(c["program"], task, empty_is_identity=True)
                        )
                        c.update(shown=label.shown, solved=label.solved)
            finally:
                signal.alarm(0)
                # Never charge the next solve for disposing of grader state.
                run_body.cache_clear()
            row.update(shown=score.shown, solved=score.solved)
        if row.get("first") is not None:
            _grade_first(row, task)
            row["mining_seconds"] = time.monotonic() - start
            row["mining_cpu_seconds"] = process_time() - cpu_start
    except TimeoutError:
        row["termination"] = "timeout" if ungraded else "grade_timeout"
    except Exception as exc:
        row["termination"] = f"error: {exc!r}"
    return row


def _profile_chunk(tasks):
    # Each fork owns its counters. Return one table per chunk, not per problem.
    SOLVER.work.fill(0)
    rows = [solve_one(t) for t in tasks]
    return rows, SOLVER.work


def _agrees(program, question):
    pairs = zip(question.inputs, question.outputs, strict=True)
    return first_counterexample(program, pairs, GRADE_SECONDS) is None


def _solve_group(group):
    from .sharing import revise_group

    rows = [solve_one(q, submit_only=True) for _, q in group]
    if len(rows) > 1:
        revise_group(SOLVER, POLICY, group, rows, CONFIG.attempts, _agrees)
    return rows


def _grade_shared(pair):
    task, row = pair
    row.pop("graded")
    row.pop("submitted")
    row.update(_metadata(task))
    if row.get("program") is not None:
        _grade_replay(row, task)
    elif row["termination"] in {"exhausted", "budget", "unsupported", "arena"}:
        row["solved"] = False
    return row


def _shared_results(pool, tasks):
    groups = {}
    for i, t in enumerate(tasks):
        q = stream.Shown("", "", tuple(t.inputs), tuple(t.outputs))
        groups.setdefault(q.inputs, []).append((i, q))
    rows = [None] * len(tasks)
    # No grader receives a program until all visible-only decisions are frozen.
    for group, answers in zip(
        groups.values(), pool.map(_solve_group, groups.values()), strict=True
    ):
        for (i, _), row in zip(group, answers, strict=True):
            rows[i] = row
    return pool.map(_grade_shared, zip(tasks, rows, strict=True), chunksize=4)


def _batch_results(pool, tasks):
    if getattr(CONFIG, "share_answers", False):
        return _shared_results(pool, tasks)
    if getattr(SOLVER, "work", None) is None:
        return pool.map(solve_one, tasks)
    rows = [None] * len(tasks)
    chunks = [tasks[i::8] for i in range(8)]
    for i, (part, mass) in enumerate(pool.map(_profile_chunk, chunks)):
        rows[i::8] = part
        SOLVER.work += mass
    return rows


def _start_student(solver, policy, attempts):
    """Install the new vocabulary only in the forked practice workers."""
    global SOLVER, POLICY
    SOLVER, POLICY = solver, policy
    CONFIG.attempts = attempts


def _solve_student(tasks, words, model):
    # Type probes are for the first pass. The student uses learned prices directly.
    solver = Solver(
        words,
        lazy=CONFIG.lazy,
        cache_calls=CONFIG.cache_calls,
        compile_loops=getattr(CONFIG, "compile_loops", False),
        refine_joins=getattr(CONFIG, "refine_joins", False),
        delay_by_type=getattr(CONFIG, "delay_by_type", False),
    )
    prices = Policy(
        words,
        model,
        strength=CONFIG.strength,
        condition=CONFIG.condition,
        length=CONFIG.length,
    )
    with ProcessPoolExecutor(
        8,
        mp_context=mp.get_context("fork"),
        initializer=_start_student,
        initargs=(solver, prices, CONFIG.student_attempts),
    ) as pool:
        yield from pool.map(solve_one, tasks)


def solve_batches(batches, meta, *, moments=None, journal=None):
    """Each update learns only from first answers to earlier batches."""
    if hasattr(CONFIG, "student_attempts"):
        from .practice import finish

        ((_, tasks),) = batches
        yield from finish(
            tasks,
            _learn([(0, tasks)], meta, None),
            SOLVER.words,
            forward=CONFIG.attempts - join_reserve(CONFIG.attempts, CONFIG.joins),
            limit=CONFIG.student_attempts,
            meta=meta,
            solve=_solve_student,
        )
        return
    if not getattr(CONFIG, "retry_attempts", None):
        yield from _learn(batches, meta, moments)
        return

    from .deferred import DeferredSearch

    batches = list(batches)
    ids = [t.behaviour for _, batch in batches for t in batch]
    if len(ids) != len(set(ids)):
        raise ValueError("deferred requests need distinct IDs")
    early = getattr(CONFIG, "review_answers", None) == "early"
    eligible = frozenset(ids[: len(ids) // 2]) if early else None
    with DeferredSearch(
        CONFIG, meta.get("inverse_rules"), eligible=eligible
    ) as deferred:
        yield from _learn(batches, meta, moments, deferred, journal)


def _learn(batches, meta, moments, deferred=None, journal=None):
    pending = []
    global SOLVER, POLICY  # noqa: PLW0603 - inherited by the next forked pool
    config = CONFIG
    base = SOLVER.words
    online = config.stream or getattr(config, "stream_by_id", False)
    history = []
    doubling = getattr(config, "stream_doubling", False)
    final = getattr(config, "stream_final", False)
    relational = getattr(config, "stream_relations", False)
    if moments is None and getattr(config, "stream_ridge", False):
        moments = stream.Moments(
            base, relational=relational, grow=getattr(config, "stream_grow", None)
        )
    update_cpu = 0.0
    model = None
    fixed = {}
    if config.feedback == "fixed":
        # Keep the stage labels without charging extra forks to the control.
        fixed = {t.behaviour: i for i, tasks in batches for t in tasks}
        batches = [(0, [t for _, tasks in batches for t in tasks])]
    for stage, batch in batches:
        if stage and (history or (moments and moments.ready)):
            start = process_time()
            if moments:
                model, record = moments.estimate()
                words = base + learned_words(record["extra"])
            else:
                words, model, record = stream.refit(
                    history,
                    base,
                    library_size=config.stream_library if stage == 4 else 0,
                    conditional=bool(config.condition),
                    relational=relational,
                )
            previous = getattr(SOLVER, "work", None)
            options = {}
            if getattr(config, "early_joins", False):
                options["early_joins"] = True
            if getattr(config, "repair", False):
                options["repair"] = True
            if getattr(config, "delay_by_type", False):
                options["delay_by_type"] = True
            if getattr(config, "refine_joins", False):
                options["refine_joins"] = True
            if "inverse_rules" in meta:
                options["inverses"] = inverses.align(meta["inverse_rules"], words)
            SOLVER = Solver(
                words,
                lazy=config.lazy,
                profile=previous is not None,
                cache_calls=getattr(config, "cache_calls", False),
                compile_loops=getattr(config, "compile_loops", False),
                **options,
            )
            if previous is not None:
                SOLVER.work[: len(base), :, : len(base)] = previous
            POLICY = Policy(
                words, model, strength=config.strength, condition=config.condition
            )
            meta["updates"].append(
                dict(
                    stage=stage,
                    cpu_seconds=update_cpu + process_time() - start,
                    **record,
                )
            )
            update_cpu = 0.0
        if not batch:
            continue
        executor = (
            nullcontext()
            if deferred is not None
            else ProcessPoolExecutor(8, mp_context=mp.get_context("fork"))
        )
        with executor as pool:
            results = (
                deferred.practice(batch, SOLVER.words, POLICY)
                if deferred is not None
                else _batch_results(pool, batch)
            )
            for task, row in zip(batch, results, strict=True):
                if online:
                    row["stream_stage"] = fixed.get(task.behaviour, stage)
                if deferred is None:
                    yield row
                else:
                    pending.append(row)
                    if journal is not None:
                        print(json.dumps(row), file=journal, flush=True)
                if (
                    online
                    and config.feedback != "fixed"
                    and (final or doubling or stage < 4)
                ):
                    accept = (
                        row.get("program") is not None
                        if config.feedback in {"submitted", "ungraded"}
                        else row["solved"]
                    )
                    if accept:
                        if moments:
                            start = process_time()
                            moments.observe(task, row["actions"])
                            update_cpu += process_time() - start
                        else:
                            history.append((task, row["actions"]))
    if final and moments.ready:
        # Deferred decisions use this fit, but never supply new training data.
        start = process_time()
        model, record = moments.estimate()
        meta["final_update"] = dict(
            cpu_seconds=update_cpu + process_time() - start, **record
        )
        if state := getattr(config, "save_stream_state", None):
            moments.save_state(state, meta)
            meta["stream_state_sha256"] = sha256(state)
    if model is not None and config.save_stream:
        with config.save_stream.open("xb") as handle:
            np.savez(handle, **model, metadata=json.dumps(meta | record, default=str))
        meta["stream_model_sha256"] = sha256(config.save_stream)
    if deferred is not None:
        words = base if model is None else base + learned_words(record["extra"])
        policy = Policy(
            words, model, strength=config.strength, condition=config.condition
        )
        yield from deferred.finish(pending, words, policy, meta)


def practice_summary(rows):
    """A completed attempt can end without a submission. Failures remain incomplete."""
    complete = {"found", "budget", "exhausted", "unsupported", "arena"}
    return {
        "graded": False,
        "solved": None,
        "tasks": 0,
        "rows": len(rows),
        "submissions": sum(r["submitted"] for r in rows),
        "not_run": [r["behaviour"] for r in rows if r["termination"] not in complete],
        "terminations": Counter(r["termination"] for r in rows),
    }


def main():
    global SOLVER, CONFIG, POLICY, RANKER, EFFECT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--slice", choices=["mine", "tune", "all", "world-dev"], required=True
    )
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument(
        "--solve-ms",
        type=int,
        help="additional wall budget per first-fit call, including inference",
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--library-prefix",
        type=int,
        help="allow the first N learned functions while retaining all trained prices",
    )
    parser.add_argument(
        "--record-work",
        type=Path,
        help="save work by operation pair during lazy mining",
    )
    parser.add_argument("--condition", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--risk", type=float, default=0.0)
    parser.add_argument("--length", type=float, default=0.0)
    parser.add_argument("--joins", type=float, default=0.0)
    parser.add_argument(
        "--extend-to",
        type=int,
        default=argparse.SUPPRESS,
        help="raise the total attempt limit for inexpensive forward searches",
    )
    cutoffs = parser.add_mutually_exclusive_group()
    cutoffs.add_argument(
        "--extension-history",
        type=Path,
        default=argparse.SUPPRESS,
        help="estimate an execution cutoff from practice rows at the original budget",
    )
    cutoffs.add_argument(
        "--extension-cutoff",
        type=int,
        default=argparse.SUPPRESS,
        help="extend at or below this many executions before the backward pass",
    )
    parser.add_argument(
        "--student-attempts",
        type=int,
        default=argparse.SUPPRESS,
        help="fit on early practice solutions and restart unfinished requests at "
        "this limit. Zero saves only the first pass with its verified join labels.",
    )
    parser.add_argument(
        "--verify-early",
        action="store_true",
        default=argparse.SUPPRESS,
        help="during practice, resume search after a rejected early proposal",
    )
    parser.add_argument(
        "--predict-early",
        action="store_true",
        default=argparse.SUPPRESS,
        help="apply --fit-stopping predictions to the original request only",
    )
    parser.add_argument(
        "--early-joins",
        action="store_true",
        default=argparse.SUPPRESS,
        help="after a fifth of forward attempts, try joins with a fifth of their reserve",
    )
    parser.add_argument(
        "--early-completion",
        action="store_true",
        default=argparse.SUPPRESS,
        help="after an early join miss, try a small indexed search and a single-input formula",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        default=argparse.SUPPRESS,
        help="reserve 20%% of attempts to repair partial answers after lazy search",
    )
    parser.add_argument(
        "--delay-by-type",
        action="store_true",
        default=argparse.SUPPRESS,
        help="finish lazy proposals when their type can first be used",
    )
    parser.add_argument(
        "--probe-types",
        action="store_true",
        default=argparse.SUPPRESS,
        help="delay groups based on synthetic calls before lazy search (can miss answers)",
    )
    parser.add_argument(
        "--refine-joins",
        action="store_true",
        default=argparse.SUPPRESS,
        help="test deferred arguments only as far as a backward lookup requires",
    )
    parser.add_argument(
        "--inverses",
        type=Path,
        help="spend the join reserve on learned inverse programs",
    )
    parser.add_argument(
        "--timed-joins",
        action="store_true",
        help="reserve the join fraction of the remaining search clock too",
    )
    parser.add_argument(
        "--affine",
        action="store_true",
        default=argparse.SUPPRESS,
        help="after a miss, try an exact affine fit to one or two completed computations",
    )
    parser.add_argument(
        "--share-answers",
        action="store_true",
        default=argparse.SUPPRESS,
        help="after independent search, try one extra operation on earlier answers with identical inputs",
    )
    parser.add_argument(
        "--indexed",
        action="store_true",
        help="reserve attempts on list-valued goals for inferred loop bodies",
    )
    parser.add_argument(
        "--indexed-reserve",
        type=int,
        metavar="PERCENT",
        default=argparse.SUPPRESS,
        help="reserve 1-99%% of attempts with --indexed (default 50%%). "
        "The split of --solve-ms stays equal.",
    )
    parser.add_argument("--lift", action="store_true")
    parser.add_argument(
        "--lazy",
        action="store_true",
        help="screen on the shortest pair and complete fragments when needed",
    )
    parser.add_argument(
        "--cache-calls",
        action="store_true",
        help="reuse repeated inner map, filter and fold calls within a search",
    )
    parser.add_argument(
        "--compile-loops",
        action="store_true",
        default=argparse.SUPPRESS,
        help="translate repeated loop bodies to register code within each search",
    )
    parser.add_argument("--skip-solved", type=Path, nargs="+")
    parser.add_argument(
        "--counterexamples",
        action="store_true",
        help="challenge mining fits with held-out training pairs. Streams require --feedback verified",
    )
    parser.add_argument(
        "--selective-verification",
        action="store_true",
        default=argparse.SUPPRESS,
        help="label training answers with the search VM and use Python for unresolved pairs",
    )
    parser.add_argument("--fits", type=int, default=1)
    parser.add_argument("--ranker", type=Path)
    parser.add_argument(
        "--trace", action="store_true", help="record competing partial results on mine"
    )
    parser.add_argument(
        "--effect", type=Path, help="delay intermediates with a low learned value"
    )
    parser.add_argument("--delay", type=float, default=2.0)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument(
        "--stream",
        type=Path,
        metavar="SOURCES",
        help="schedule disjoint groups from sources.jsonl or, with --feedback ungraded, "
        "JSONL rows containing only source id and integer rank",
    )
    schedule.add_argument(
        "--stream-by-id",
        action="store_true",
        default=argparse.SUPPRESS,
        help="with --feedback ungraded, shuffle IDs from first-seen payload order. "
        "Supply disjoint source groups; equal solutions across IDs stay separate",
    )
    parser.add_argument(
        "--feedback",
        choices=["submitted", "ungraded", "verified", "fixed"],
        help="imitate graded submissions (default), learn ungraded from shown pairs "
        "with id/rank rows or --stream-by-id, keep verified fits or freeze prices",
    )
    parser.add_argument(
        "--stream-batches",
        type=int,
        metavar="N",
        default=argparse.SUPPRESS,
        help="stop after N nonempty batches and export the final estimate",
    )
    parser.add_argument(
        "--stream-library",
        type=int,
        default=0,
        help="induce up to this many words at the last stream update",
    )
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="start all non-read words at the same cost",
    )
    parser.add_argument(
        "--stream-ridge",
        action="store_true",
        help="estimate prices with fixed-size feature moments instead of replaying past answers",
    )
    parser.add_argument(
        "--stream-relations",
        action="store_true",
        help="predict prices from sizes, depth and repeated symbols only",
    )
    parser.add_argument(
        "--stream-grow",
        nargs=2,
        type=int,
        metavar=("LIMIT", "CAPACITY"),
        help="refresh up to LIMIT functions at each ridge update, retaining CAPACITY candidates",
    )
    parser.add_argument(
        "--stream-doubling",
        action="store_true",
        help="refresh ridge prices at doubling group counts without needing the horizon",
    )
    parser.add_argument("--stream-seed", type=int, default=0)
    parser.add_argument(
        "--save-stream",
        type=Path,
        help="save the last active policy, or the post-stream estimate with --stream-final",
    )
    parser.add_argument(
        "--save-stream-state",
        type=Path,
        default=argparse.SUPPRESS,
        help="export bounded ridge statistics after --stream-final, separately from prices",
    )
    parser.add_argument(
        "--resume-stream",
        type=Path,
        default=argparse.SUPPRESS,
        help="price a new disjoint stream immediately, refresh after the saved number of groups, then double",
    )
    parser.add_argument(
        "--stream-final",
        action="store_true",
        help="include the last batch in the saved ridge estimate after all submissions",
    )
    parser.add_argument(
        "--retry-attempts",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "keep evaluations for unanswered requests and retry once with the final "
            "ungraded policy at this limit, without learning from retries"
        ),
    )
    parser.add_argument(
        "--recompute-retries",
        action="store_true",
        default=argparse.SUPPRESS,
        help="save memory by recomputing evaluations during retries and reviews",
    )
    parser.add_argument(
        "--review-answers",
        choices=("none", "early", "all"),
        default=argparse.SUPPRESS,
        help=(
            "also revisit submissions from the first half or all arrivals at the "
            "original limit, accepting only answers found in fewer attempts"
        ),
    )
    args = parser.parse_args()
    ungraded = args.feedback == "ungraded"
    by_id = getattr(args, "stream_by_id", False)
    if by_id and not ungraded:
        parser.error("--stream-by-id requires --feedback ungraded")
    online = by_id or args.stream is not None
    retry = getattr(args, "retry_attempts", None)
    if retry is not None:
        if not 0 < retry < 2**64:
            parser.error("--retry-attempts requires a positive 64-bit attempt limit")
        if not (online and ungraded and args.stream_ridge) or args.record_work:
            parser.error(
                "--retry-attempts needs an ungraded ridge stream "
                "(--feedback ungraded --stream-ridge) without work profiling"
            )
        args.stream_final = True
    elif getattr(args, "recompute_retries", False):
        parser.error("--recompute-retries needs --retry-attempts")
    elif getattr(args, "review_answers", "none") != "none":
        parser.error("--review-answers needs --retry-attempts")
    limit = getattr(args, "stream_batches", None)
    if limit is not None and (limit < 1 or not args.stream_final):
        parser.error("--stream-batches requires a positive count and --stream-final")
    state = getattr(args, "save_stream_state", None)
    resume = getattr(args, "resume_stream", None)
    if (state or resume) and not (
        online and args.stream_ridge and args.stream_doubling
    ):
        parser.error(
            "stream state requires a stream with --stream-ridge --stream-doubling"
        )
    if state and not args.stream_final:
        parser.error("--save-stream-state requires --stream-final")
    if state and state in (args.save_stream, *companions(args.out).values()):
        parser.error("use a separate --save-stream-state path")
    if state and state.exists():
        raise FileExistsError(state)
    if online:
        if (
            args.slice != "mine"
            or args.model
            or args.skip_solved
            or args.indexed
            or args.fits != 1
            or args.trace
            or args.effect
            or args.length
            or args.stream_library < 0
        ):
            flag = "--stream-by-id" if by_id else "--stream"
            parser.error(f"{flag} requires --slice mine with a fresh first-fit solver")
        if args.counterexamples and args.feedback != "verified":
            parser.error("--stream requires --feedback verified with --counterexamples")
        if args.feedback == "fixed" and (args.stream_library or args.save_stream):
            parser.error("a fixed stream cannot learn or save a policy")
        if ungraded and args.solve_ms is not None:
            parser.error("ungraded practice uses an attempt budget only")
        args.feedback = args.feedback or "submitted"
        if args.stream_ridge and (args.stream_library or args.feedback == "fixed"):
            parser.error(
                "--stream-ridge learns from paths and cannot use --stream-library or fixed feedback"
            )
        if args.stream_grow:
            if not args.stream_ridge or min(args.stream_grow) < 1:
                parser.error("--stream-grow requires --stream-ridge and positive sizes")
            if args.record_work:
                parser.error("work counters require stable action IDs across updates")
        if args.stream_doubling and not args.stream_ridge:
            parser.error("--stream-doubling requires --stream-ridge")
        if args.stream_final and not (
            args.stream_ridge and (args.save_stream or state or retry)
        ):
            parser.error(
                "--stream-final requires --stream-ridge and a model, state or retry destination"
            )
    elif (
        args.feedback
        or args.stream_doubling
        or args.stream_final
        or args.stream_grow
        or args.stream_library
        or args.stream_seed
        or args.save_stream
        or args.stream_ridge
        or args.stream_relations
    ):
        parser.error("stream options require --stream or --stream-by-id")
    if args.solve_ms is not None and (
        not 1 <= args.solve_ms < 120000 or args.fits != 1
    ):
        parser.error("--solve-ms requires 1-119999 milliseconds and --fits 1")
    if args.lazy and (args.fits != 1 or args.trace or args.effect):
        parser.error("--lazy requires first-fit search without effects or trace")
    if getattr(args, "affine", False) and (
        args.slice == "mine"
        or args.fits != 1
        or args.solve_ms is not None
        or args.trace
    ):
        parser.error(
            "--affine needs first-fit evaluation with an attempt limit and no trace"
        )
    share = getattr(args, "share_answers", False)
    if share and (
        args.slice == "mine"
        or args.fits != 1
        or args.solve_ms is not None
        or getattr(args, "extend_to", None) is not None
    ):
        parser.error(
            "--share-answers needs first-fit evaluation with one fixed attempt limit"
        )
    if hasattr(args, "indexed_reserve") and (
        not args.indexed or not 1 <= args.indexed_reserve <= 99
    ):
        parser.error(
            "--indexed-reserve requires --indexed and a percentage from 1 to 99"
        )
    if args.indexed and (args.attempts < 2 or args.fits != 1 or args.trace):
        parser.error(
            "--indexed needs a first-fit attempt budget of at least two, without a trace"
        )
    if args.counterexamples and (
        args.slice != "mine"
        or args.indexed
        or args.solve_ms is not None
        or args.fits != 1
        or args.trace
        or args.effect
    ):
        parser.error(
            "--counterexamples requires --slice mine and first-fit search without "
            "--indexed, --solve-ms, --trace or --effect"
        )
    selective = getattr(args, "selective_verification", False)
    if selective and (args.slice != "mine" or args.fits != 1 or online):
        parser.error(
            "--selective-verification requires --slice mine and --fits 1 without a stream"
        )
    if hasattr(args, "student_attempts"):
        if not 0 <= args.student_attempts < 2**64:
            parser.error("--student-attempts needs a nonnegative 64-bit limit")
        if not selective or not args.lazy or not args.lift:
            parser.error(
                "--student-attempts needs --selective-verification, --lazy and --lift"
            )
        if (
            args.solve_ms is not None
            or args.model
            or args.indexed
            or args.counterexamples
            or args.record_work
            or args.inverses
            or getattr(args, "early_joins", False)
            or getattr(args, "repair", False)
            or hasattr(args, "extend_to")
        ):
            parser.error(
                "--student-attempts needs a single fixed-budget first pass "
                "without a model, retries, extra questions, learned inverses or profiling"
            )
    verify = getattr(args, "verify_early", False)
    predict = getattr(args, "predict_early", False)
    complete = getattr(args, "early_completion", False)
    if complete and not (args.indexed and getattr(args, "affine", False)):
        parser.error("--early-completion requires --indexed and --affine")
    if verify or predict or complete:
        if (
            not getattr(args, "early_joins", False)
            or online
            or args.counterexamples
            or share
        ):
            parser.error("early decisions require --early-joins on an offline search")
        if verify and (args.indexed or getattr(args, "affine", False)):
            parser.error(
                "--verify-early requires a single search without extra questions"
            )
        if verify and not selective:
            parser.error("--verify-early requires --selective-verification in practice")
        if predict and (not args.model or args.slice == "mine"):
            parser.error("--predict-early requires --model outside practice")
    if args.record_work and (args.slice != "mine" or not args.lazy):
        parser.error("--record-work needs --slice mine and --lazy")
    if getattr(args, "early_joins", False) and (
        not args.lazy or not args.joins or args.solve_ms is not None
    ):
        parser.error(
            "--early-joins requires --lazy and positive --joins without --solve-ms"
        )
    if getattr(args, "delay_by_type", False) and (not args.lazy or args.timed_joins):
        parser.error("--delay-by-type requires --lazy without --timed-joins")
    if getattr(args, "refine_joins", False) and (
        not args.lazy or not args.joins or args.timed_joins
    ):
        parser.error(
            "--refine-joins requires --lazy and positive --joins without --timed-joins"
        )
    if getattr(args, "repair", False) and (
        not args.lazy
        or args.timed_joins
        or args.counterexamples
        or args.indexed
        or getattr(args, "extend_to", None) is not None
        or retry
    ):
        parser.error(
            "--repair needs --lazy without timed joins, counterexamples, "
            "indexed fallback, budget extension or retries"
        )
    if args.inverses and not args.joins:
        parser.error("--inverses needs a positive --joins reserve")
    if args.timed_joins and not (args.solve_ms and args.joins):
        parser.error("--timed-joins needs --solve-ms and --joins")
    if args.trace and (args.slice != "mine" or args.fits != 1):
        parser.error("--trace requires --slice mine and --fits 1")
    if args.ranker and args.fits == 1:
        parser.error("--ranker needs --fits > 1")
    if args.skip_solved and args.slice != "mine":
        parser.error("--skip-solved only applies to mining")
    if not 0 <= args.joins <= 1:
        parser.error("--joins must be a fraction in [0, 1]")
    prefix = getattr(args, "library_prefix", None)
    if prefix is not None and (args.model is None or prefix < 0):
        parser.error("--library-prefix requires --model and a nonnegative limit")
    if args.risk and args.model is None:
        parser.error("--risk requires a fitted policy")
    if args.attempts < 1:
        parser.error("positive --attempts required")
    meta = provenance(sys.argv)
    start = time.monotonic()
    words = vocabulary(lift=args.lift)
    if args.uniform:
        cost = round(2 * math.log(len(words)))
        words = [w._replace(cost=cost) for w in words]
    model = None
    if args.model:
        with np.load(args.model) as f:
            model = dict(f)
        if predict and "stop_limit" not in model:
            parser.error("--predict-early needs a model trained with --fit-stopping")
        meta["model_sha256"] = sha256(args.model)
        meta["training"] = json.loads(str(model["metadata"]))
        # Policy still normalizes over the full model and aligns actions by name.
        words.extend(learned_words(meta["training"].get("extra", [])[:prefix]))
    options = {}
    maximum = getattr(args, "extend_to", None)
    history = getattr(args, "extension_history", None)
    cutoff = getattr(args, "extension_cutoff", None)
    if (maximum is not None) != (history is not None or cutoff is not None):
        parser.error("--extend-to needs --extension-history or --extension-cutoff")
    if maximum is not None:
        if (
            not args.lazy
            or online
            or args.indexed
            or args.counterexamples
            or args.solve_ms is not None
            or getattr(args, "early_joins", False)
        ):
            parser.error(
                "extension needs one lazy search without a deadline or early joins"
            )
        try:
            if history is not None:
                forward = args.attempts - join_reserve(args.attempts, args.joins)
                cutoff = work.extension_cutoff(history, forward)
                meta["extension_history_sha256"] = sha256(history)
                args.extension_cutoff = cutoff
            extension_budget(args.attempts, args.joins, maximum, cutoff)
        except ValueError as exc:
            parser.error(f"--extend-to: {exc}")
        options["extension"] = (maximum, cutoff)
    if model is not None and "blocked" in model:
        options["blocked"] = work.align(
            model["blocked"], meta["training"]["word_names"], words
        )
    if args.inverses:
        rules = json.loads(args.inverses.read_text())["rules"]
        meta["inverse_rules"] = rules
        options["inverses"] = inverses.align(rules, words)
        meta["inverses_sha256"] = sha256(args.inverses)
        meta["unavailable_inverses"] = len(rules) - len(options["inverses"])
    if args.cache_calls:
        options["cache_calls"] = True
    if getattr(args, "compile_loops", False):
        options["compile_loops"] = True
    if args.record_work:
        options["profile"] = True
    if getattr(args, "early_joins", False):
        options["early_joins"] = True
        meta["early_joins"] = (
            "early_join_attempts are included in join_attempts. early_joined means any accepted "
            "early hit, including subcalls superseded by indexed replay or correction."
        )
    if complete:
        meta["early_completion"] = (
            "early_indexed_attempts count toward indexed_attempts and total attempts. "
            "early_completion names a successful early fallback before grading."
        )
    if getattr(args, "refine_joins", False):
        options["refine_joins"] = True
    if getattr(args, "delay_by_type", False):
        options["delay_by_type"] = True
    if getattr(args, "repair", False):
        options["repair"] = True
        meta["repair"] = (
            "repair_attempts count eligible replacements within attempts. "
            "repair_scans include filtered candidates. repaired marks a returned repair."
        )
    if getattr(args, "probe_types", False):
        if online or args.timed_joins:
            parser.error("--probe-types needs offline search without timed joins")
        options["probe_types"] = True
    try:
        solver = Solver(words, lazy=args.lazy, **options)
    except ValueError as exc:
        parser.error(str(exc))
    if getattr(args, "probe_types", False):
        meta["predicted_kinds"] = list(solver.predictions)
    policy = Policy(
        solver.words,
        model,
        strength=args.strength,
        condition=args.condition,
        length=args.length,
        risk=args.risk,
    )
    ranker = None
    if args.ranker:
        with np.load(args.ranker) as f:
            training = json.loads(str(f["metadata"]))
            shared = f["weight"][: -len(training["word_names"])]
            specific = dict(
                zip(training["word_names"], f["weight"][len(shared) :], strict=True)
            )
            ranker = np.concatenate(
                (shared, [specific.get(w.name, 0.0) for w in solver.words])
            )
        meta.update(ranker_sha256=sha256(args.ranker), ranker_training=training)
    effect = None
    if args.effect:
        with np.load(args.effect) as f:
            effect = args.delay * f["weight"]
            meta.update(
                effect_sha256=sha256(args.effect),
                effect_training=json.loads(str(f["metadata"])),
            )
    SOLVER, CONFIG, POLICY, RANKER, EFFECT = solver, args, policy, ranker, effect
    tasks = stream.load_shown(args.payload) if ungraded else load(args.payload)
    bands = BANDS
    resume_options = {}
    if online:
        group_start, group_cpu = time.monotonic(), process_time()
        served = 0
        ends = {} if resume or state or (retry and args.stream_doubling) else None
        if resume:
            learner = stream.Moments(
                SOLVER.words, relational=args.stream_relations, grow=args.stream_grow
            )
            served, prefix = learner.restore(resume)
            resume_options["moments"] = learner
            meta.update(
                resume_groups=served,
                resume_training_sha256=prefix,
                resume_stream_sha256=sha256(resume),
            )
        batches = stream.batches(
            tasks,
            args.stream,
            seed=args.stream_seed,
            ranked=ungraded,
            vocabulary_size=len(SOLVER.words) if args.stream_doubling else None,
            served=served,
            group_ends=ends,
        )
        if limit is not None:
            batches = [(s, batch) for s, batch in batches if batch][:limit]
            if len(batches) != limit:
                parser.error("--stream-batches exceeds available nonempty batches")
        if ends is not None:
            meta["stream_groups"] = ends[batches[-1][0]] if batches else served
        meta.update(
            grouping_seconds=time.monotonic() - group_start,
            grouping_cpu_seconds=process_time() - group_cpu,
        )
        if by_id:
            meta["stream_order"] = (
                "first-seen source IDs before tuning, then seeded shuffle"
            )
        else:
            meta["stream_sha256"] = sha256(args.stream)
        meta["updates"] = []
        if args.counterexamples:
            excluded = dev_split.dev_ids()
            if any(t.behaviour in excluded for _, batch in batches for t in batch):
                parser.error("counterexamples exclude world development tasks")
            meta["correction"] = {
                "first": "shown-only submission, with its own grade and native work",
                "row": "last training proposal and grade, aggregate work over all calls",
                "summary": "final training grades. See first_summary for submissions",
                "prices": "one prediction from the original shown pairs",
                "extra_pairs": "zero-based held-out training indices in challenge order",
                "mining_seconds": "includes policy, search, challenges and both grades",
            }
    elif args.slice == "world-dev":
        ids = dev_split.dev_ids()
        tasks = [t for t in tasks if t.behaviour in ids]
        bands = [(dev_split.band(lo), lo, hi) for lo, hi in dev_split.BANDS]
        meta["world_dev_sha256"] = sha256(dev_split.MANIFEST)
    elif args.slice != "all":
        tasks = [t for t in tasks if tuning(t.behaviour) == (args.slice == "tune")]
    if share:
        meta["sharing"] = (
            "Batch of visible requests with identical ordered inputs. "
            "Only answers found in fewer independent attempts supply operands. "
            "shared_attempts and shared_executions are additional work. "
            "Operand references are zero-based batch positions or bottom-up inputs."
        )
    if selective:
        verification.checker()  # Compile once before forking the practice workers.
        meta["training_labels"] = "bounded probe with ordinary checks on unknown pairs"
    if args.counterexamples or args.record_work or selective:
        tasks = [t for t in tasks if t.split == "train"]
    if args.skip_solved:
        seen = set()
        for path in args.skip_solved:
            with path.open() as f:
                seen.update(
                    r["behaviour"] for r in map(json.loads, f) if r["solved"] is True
                )
        tasks = [t for t in tasks if t.behaviour not in seen]
        meta["skip_sha256"] = [sha256(p) for p in args.skip_solved]
    meta.update(
        seed=args.stream_seed,
        evaluation_host={
            "node": platform.node(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "python": platform.python_version(),
        },
        payload_sha256=sha256(args.payload),
        macros_sha256=sha256(LIBRARY),
        vm_sha256=sha256(Path(__file__).resolve().parents[1] / "learned_words/vm.hpp"),
        config=vars(args),
        library=SOLVER.words,
        source={
            p.name: sha256(p)
            for p in (
                *Path(__file__).parent.iterdir(),
                Path(__file__).parents[1] / "search_prices.py",
                Path(__file__).parents[1] / "relational_features.py",
            )
            if p.suffix in {".cpp", ".py", ".hpp"}
        },
    )
    files = companions(fresh(args.out))
    rows = []
    if not online:
        batches = [(0, tasks)]
    with files["partial"].open("x") as handle:
        if retry:
            resume_options["journal"] = handle
        for row in solve_batches(batches, meta, **resume_options):
            if retry and not rows:
                # The first pass stays recoverable until all retries have completed.
                handle.seek(0)
                handle.truncate()
            rows.append(row)
            print(json.dumps(row), file=handle, flush=True)
    summary = practice_summary(rows) if ungraded else summarize(rows, bands=bands)
    summary["total_wall_clock_seconds"] = (
        meta["deferred"]["total_work"]["search_seconds"]
        if "deferred" in meta
        else sum(r.get("search_seconds", 0) for r in rows)
    )
    if online and args.counterexamples:
        submissions = [
            (row.get("first") or {"termination": "no_submission", "solved": None})
            | {"behaviour": row["behaviour"], "band": row["band"]}
            for row in rows
        ]
        meta["first_summary"] = summarize(submissions, bands=bands)
    meta.update(summary=summary, wall_seconds=time.monotonic() - start)
    files["partial"].replace(files["rows"])
    if args.record_work and not summary["not_run"]:
        info = meta | {
            "library": SOLVER.words,
            "word_names": [w.name for w in SOLVER.words],
            "rows_sha256": sha256(files["rows"]),
        }
        with args.record_work.open("xb") as handle:
            np.savez_compressed(
                handle, work=SOLVER.work, metadata=json.dumps(info, default=str)
            )
        meta["work_sha256"] = sha256(args.record_work)
    files["tmp"].write_text(json.dumps(meta, default=str, indent=1) + "\n")
    files["tmp"].replace(files["summary"])
    if summary["not_run"] or meta.get("first_summary", {}).get("not_run"):
        if ungraded:
            raise SystemExit("incomplete practice, see summary")
        raise SystemExit("incomplete grades, see summary")
    if ungraded:
        print(files["summary"], "ungraded practice")
        return
    rate = (
        f"{summary['solved'] / summary['tasks']:.2%}"
        if summary["tasks"]
        else "no tasks"
    )
    if selective:
        print(files["summary"], "training labels", rate)
    elif "first_summary" in meta:
        first = meta["first_summary"]
        initial = (
            f"{first['solved'] / first['tasks']:.2%}" if first["tasks"] else "no tasks"
        )
        print(files["summary"], "first submissions", initial, "training results", rate)
    else:
        print(files["summary"], rate)


if __name__ == "__main__":
    main()
