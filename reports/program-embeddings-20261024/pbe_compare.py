"""Time all arms serially, in separate processes, then grade the locked answers."""

import gc
import json
import multiprocessing as mp
import signal
import sys
from dataclasses import replace
from itertools import permutations
from time import perf_counter as clock

import torch
from freeze_pbe import CORR, OUT
from pbe import (
    ARMS,
    BEST,
    LOOKUP,
    POLICY,
    TOTAL,
    bank,
    pairs,
    passes,
    provenance,
    timeout,
)

from wandering_light.program_embedding import ProgramEmbedding, ProgramIndex
from wandering_light.program_embedding_artifacts import write_json
from wandering_light.stack_beam import beam_solve, replay_capped
from wandering_light.stack_machine import parse_stack, run_body
from wandering_light.stack_pbe import BASIS, load
from wandering_light.stack_pbe_eval import grade
from wandering_light.stack_policy import PolicyScorer, load_policy


def build_index():
    meta = provenance()
    start = clock()
    programs = bank()
    parsed = clock()
    model = ProgramEmbedding.load(CORR / "aligned-s0/best.pt").requires_grad_(False)
    loaded = clock()
    index = ProgramIndex(model).fit(programs)
    encoded = clock()
    model.metadata["utility"] = meta
    index.save(OUT / "fit.pt")
    meta.update(
        parse_s=parsed - start,
        load_s=loaded - parsed,
        encode_s=encoded - loaded,
        save_s=clock() - encoded,
    )
    write_json(OUT / "index.json", meta)


def lookup(task, programs, index, start, row):
    limit = start + LOOKUP
    order = range(len(programs))
    row.update(checked=0, lookup_cap=False, interrupted=False)
    if index is not None:
        with torch.inference_mode():
            query = index.model.encode_io(
                [list(zip(task.inputs, task.outputs, strict=True))]
            )
            scores = (query @ index.vectors.T)[0]
            order = scores.argsort(descending=True, stable=True).tolist()
        row["rank_s"] = clock() - start
        row["top10"] = order[:10]
    examples = list(pairs(task.inputs, task.outputs))
    for j in order:
        if clock() >= limit:
            break
        fit = passes(programs[j], examples)
        if clock() > limit:
            row["interrupted"] = True
            break
        row["checked"] += 1
        if fit:
            row["bank_id"] = j
            return programs[j]
    row["lookup_cap"] = clock() >= limit
    return None


def fallback(task, scorer, library, deadline, row):
    # solve.solve_tasks, flat BEST path. Grading is deferred across the entire cell.
    inputs = tuple(parse_stack(s, basis=BASIS) for s in task.inputs)
    outputs = tuple(parse_stack(s, basis=BASIS) for s in task.outputs)
    for p in library:
        fit, _, _, stop = replay_capped(p, inputs, outputs, deadline=deadline)
        if stop or fit:
            row.update(source="cache", termination=stop or "fit")
            return p if fit else None
    result = beam_solve(
        task,
        scorer,
        beam_width=BEST.beam_width,
        max_depth=BEST.max_depth,
        guard=BEST.guard,
        max_state_atoms=BEST.max_state_atoms,
        deadline=deadline,
    )
    row.update(
        source="beam",
        termination=result.termination,
        depth=result.depth,
        expansions=result.expansions,
    )
    return result.program


def timed(task, scorer, library, programs, index):
    row = {"id": task.behaviour, "lookup_s": 0.0}
    program = None
    start = clock()
    if programs:
        try:
            try:
                signal.setitimer(signal.ITIMER_REAL, LOOKUP)
                program = lookup(task, programs, index, start, row)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except TimeoutError:
            row.update(lookup_cap=True, interrupted=True)
            row.pop("bank_id", None)
            program = None
        row["lookup_s"] = clock() - start
    if program is None:
        # The beam checks its own deadline between operations. Backstop a
        # single long operation too, and never retain a late result.
        try:
            try:
                signal.setitimer(signal.ITIMER_REAL, max(1e-6, start + TOTAL - clock()))
                program = fallback(task, scorer, library, start + TOTAL, row)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except TimeoutError:
            row.update(source="fallback", termination="wall_clock_cap")
            program = None
    else:
        row.update(source="bank", termination="fit")
    previous = library
    if row["source"] == "beam" and program is not None and program not in library:
        library = sorted([*library, program], key=len)
    elapsed = clock() - start
    if elapsed > TOTAL:
        row.update(termination="wall_clock_cap", late_fit=program is not None)
        program, library = None, previous
    row.update(program=program, seconds=elapsed)
    return row, library


def worker(arm, pipe):
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, timeout)
    scorer = PolicyScorer(load_policy(POLICY, device="cpu"), "cpu")
    programs = bank() if arm != "best" else []
    index = ProgramIndex.load(OUT / "fit.pt") if arm == "io" else None
    library = []
    run_body.cache_clear()
    gc.freeze()
    pipe.send("ready")
    while (task := pipe.recv()) is not None:
        row, library = timed(task, scorer, library, programs, index)
        pipe.send(row)


def compare():
    tasks = load(OUT / "tasks.jsonl")
    orders = list(permutations(ARMS))
    write_json(OUT / "timing-meta.json", {**provenance(), "orders": orders})
    ctx = mp.get_context("spawn")
    workers = {}
    for arm in ARMS:
        parent, child = ctx.Pipe()
        process = ctx.Process(target=worker, args=(arm, child), daemon=True)
        process.start()
        child.close()
        workers[arm] = parent, process
    for pipe, _ in workers.values():
        ready = pipe.recv()
        assert ready == "ready"
    with (OUT / "timed.jsonl").open("x") as f:
        for i, task in enumerate(tasks):
            shown = replace(
                task,
                held_out_inputs=(),
                held_out_outputs=(),
                held_out=0,
                program=(),
                alternative_programs=(),
                macro_program="",
                length=0,
                summary="",
                tags=(),
                skeleton="",
                fuel=0,
            )
            for arm in orders[i % len(orders)]:
                pipe, _ = workers[arm]
                pipe.send(shown)
                row = pipe.recv()
                print(json.dumps({"arm": arm, **row}), file=f, flush=True)
            print(i + 1, "timed", flush=True)
    for pipe, process in workers.values():
        pipe.send(None)
        process.join()
        assert process.exitcode == 0
    signal.signal(signal.SIGALRM, timeout)
    lookup_tasks = {task.behaviour: task for task in tasks}
    with (OUT / "graded.jsonl").open("x") as f:
        for row in map(json.loads, (OUT / "timed.jsonl").read_text().splitlines()):
            if row["program"] is not None:
                try:
                    signal.setitimer(signal.ITIMER_REAL, 1)
                    score = grade(
                        row["program"], lookup_tasks[row["id"]], empty_is_identity=True
                    )
                    row.update(solved=score.solved, shown=score.shown)
                except TimeoutError:
                    row.update(solved=None, shown=None)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            else:
                row.update(solved=False, shown=False)
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    {"index": build_index, "compare": compare}[sys.argv[1]]()
