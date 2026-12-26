"""Replay selected programs and optionally check reuse of verified mining programs."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from hashlib import file_digest
from pathlib import Path

from experiments.learned_words.run import (
    GRADE_SECONDS,
    _alarm,
    fresh,
    provenance,
    rows_of,
)
from wandering_light.stack_machine import run_body
from wandering_light.stack_pbe import load
from wandering_light.stack_pbe_eval import _matches, grade

from .compare import read_rows

WORKERS = 8
MINING = None
ROW_FIELDS = ("behaviour", "program", "shown", "solved")


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def init_worker(programs):
    global MINING  # noqa: PLW0603 - share the read-only library across jobs in a worker
    MINING = programs
    signal.signal(signal.SIGALRM, _alarm)


def replay(program, task, *, screen=False):
    signal.alarm(GRADE_SECONDS)
    try:
        if (
            screen
            and task.inputs
            and not _matches(program, task.inputs[0], task.outputs[0])
        ):
            return False, False, None
        score = grade(program, task, empty_is_identity=True)
        return score.shown, score.solved, None
    except Exception as exc:
        return None, None, type(exc).__name__
    finally:
        signal.alarm(0)


def retrieval(task, programs):
    run_body.cache_clear()
    error = None
    for program in programs:
        if run_body.cache_info().currsize >= 8192:
            run_body.cache_clear()
        _, solved, problem = replay(program, task, screen=True)
        if solved:
            return True, None
        if problem:
            run_body.cache_clear()
        error = error or problem
    return (None, error) if error else (False, None)


def audit_task(job):
    task, rows = job
    scores = []
    for index, row in rows:
        run_body.cache_clear()
        scores.append((index, row, replay(row["program"], task)))
    reused = retrieval(task, MINING) if MINING is not None else None
    run_body.cache_clear()
    return task.behaviour, scores, reused


def _cell_row(row, *, first):
    if first and "first" not in row:
        raise ValueError(
            "--first requires a counterexample stream with first submissions"
        )
    source = (row["first"] or {}) if first else row
    return {key: source.get(key) for key in ROW_FIELDS} | {
        "behaviour": row["behaviour"]
    }


def audit(tasks, cells, mining_paths=(), *, first=False):
    task_ids = Counter(task.behaviour for task in tasks)
    unique_tasks = {
        task.behaviour: task for task in tasks if task_ids[task.behaviour] == 1
    }
    cell_rows, summaries, attempted = [], [], set()
    for path in cells:
        rows_path = rows_of(path)
        saved = json.loads(path.read_text())
        rows = (
            [_cell_row(row, first=first) for row in read_rows(rows_path)]
            if rows_path.is_file()
            else []
        )
        ids = Counter(row["behaviour"] for row in rows)
        attempted.update(ids)
        cell_rows.append((rows, ids))
        summaries.append(
            {
                "summary": str(path),
                "summary_sha256": sha256(path),
                "rows": str(rows_path),
                "rows_sha256": sha256(rows_path) if rows_path.is_file() else None,
                "payload_sha256": saved.get("payload_sha256"),
                "declared_rows": saved.get("summary", {}).get("rows"),
                "observed_rows": len(rows),
                "duplicate_rows": {name: n for name, n in sorted(ids.items()) if n > 1},
                "recorded_solved_unknown": sorted(
                    {row["behaviour"] for row in rows if row.get("solved") is None}
                ),
                "recorded_shown_unknown": sorted(
                    {
                        row["behaviour"]
                        for row in rows
                        if row.get("program") is not None and row.get("shown") is None
                    }
                ),
                "regraded": 0,
                "regrade_unknown": [],
                "shown_mismatches": [],
                "solved_mismatches": [],
            }
        )

    pending = {name: [] for name in sorted(attempted & unique_tasks.keys())}
    for index, (rows, ids) in enumerate(cell_rows):
        summary = summaries[index]
        summary["missing_rows"] = sorted(attempted - ids.keys())
        summary["returned_programs"] = sum(
            row.get("program") is not None for row in rows
        )
        for row in rows:
            name = row["behaviour"]
            if row.get("program") is None:
                continue
            if name in pending:
                pending[name].append((index, row))
            else:
                summary["regrade_unknown"].append(
                    {"id": name, "reason": "missing_or_duplicate_payload_id"}
                )

    programs = None
    if mining_paths:
        programs = tuple(
            sorted(
                {
                    tuple(row["program"])
                    for path in mining_paths
                    for row in read_rows(path)
                    if row.get("solved") is True and row.get("program") is not None
                }
            )
        )
    retrieved, retrieval_errors, pool_error = {}, {}, None
    done = set()
    jobs = (
        (unique_tasks[name], rows)
        for name, rows in pending.items()
        if rows or programs is not None
    )
    with ProcessPoolExecutor(
        WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(programs,),
    ) as pool:
        try:
            for name, scores, reused in pool.map(audit_task, jobs):
                done.add(name)
                if reused is not None:
                    retrieved[name], error = reused
                    if error:
                        retrieval_errors[name] = error
                for index, row, (shown, solved, error) in scores:
                    summary = summaries[index]
                    if error:
                        summary["regrade_unknown"].append({"id": name, "reason": error})
                        continue
                    summary["regraded"] += 1
                    for key, score in (("shown", shown), ("solved", solved)):
                        if row.get(key) is not None and row[key] != score:
                            summary[f"{key}_mismatches"].append(name)
        except BrokenProcessPool as exc:
            pool_error = str(exc)

    for name in sorted(pending.keys() - done):
        for index, _ in pending[name]:
            summaries[index]["regrade_unknown"].append(
                {"id": name, "reason": "worker_stopped"}
            )
    for summary in summaries:
        for key in ("shown_mismatches", "solved_mismatches"):
            ids = summary[key]
            summary[key] = {"count": len(ids), "ids": sorted(set(ids))}
    result = {
        "cells": summaries,
        "attempted_tasks": len(attempted),
        "payload_not_attempted": sorted(task_ids.keys() - attempted),
        "attempted_not_in_payload": sorted(attempted - task_ids.keys()),
        "duplicate_payload_ids": sorted(name for name, n in task_ids.items() if n > 1),
        "worker_error": pool_error,
    }
    if programs is not None:
        result["retrieval"] = {
            "programs": len(programs),
            "mining_rows": [
                {"path": str(path), "sha256": sha256(path)} for path in mining_paths
            ],
            "retrievable": {name: retrieved.get(name) for name in sorted(attempted)},
            "errors": retrieval_errors,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cells", type=Path, nargs="+")
    parser.add_argument("--mine", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--first",
        action="store_true",
        help="replay shown-only submissions from correction streams",
    )
    args = parser.parse_args()
    if not args.payload.is_file():
        parser.error("pass a single payload file")
    result = provenance(sys.argv) | {
        "config": vars(args) | {"workers": WORKERS, "grade_seconds": GRADE_SECONDS},
        "seed": None,
        "grader_sha256": sha256(
            Path(__file__).resolve().parents[2] / "wandering_light/stack_pbe_eval.py"
        ),
        "payload_sha256": sha256(args.payload),
    }
    result.update(audit(load(args.payload), args.cells, args.mine, first=args.first))
    out = fresh(args.out)
    with out.open("x") as handle:
        handle.write(json.dumps(result, indent=2, default=str) + "\n")
    print(out)


if __name__ == "__main__":
    main()
