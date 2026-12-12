"""Frozen retrieval utility comparison. Run each phase in a separate capped scope."""

import gc
import json
import os
import signal
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as clock

import torch
from freeze_pbe import OUT, SEED, digest

from wandering_light.program_embedding_artifacts import git_metadata, write_json
from wandering_light.solve import BEST, host
from wandering_light.stack_machine import parse_stack, run_body, value_key
from wandering_light.stack_pbe import BASIS, load, run_program
from wandering_light.stack_policy_hub import checkpoint_dir

ARMS = ("best", "simple", "io")
TOTAL = 1.0
LOOKUP = 0.1
POLICY = checkpoint_dir(BEST.repo_id, BEST.revision)


def provenance():
    manifest = json.loads((OUT / "manifest.json").read_text())
    return {
        **git_metadata(Path.cwd()),
        "seed": SEED,
        "host": host("cpu"),
        "wandb_run.url": manifest["wandb_run.url"],
        "sha256": manifest["sha256"],
        "policy_sha256": digest((POLICY / "model.safetensors").read_bytes()),
        "config": {
            **manifest["config"],
            "system": asdict(BEST),
            "total_s": TOTAL,
            "lookup_s": LOOKUP,
            "offline_s": 1,
        },
        "load": os.getloadavg(),
    }


def bank():
    return [tuple(line.split()) for line in (OUT / "bank.txt").read_text().splitlines()]


def pairs(ins, outs):
    for given, wanted in zip(ins, outs, strict=True):
        yield (
            parse_stack(given, basis=BASIS),
            tuple(map(value_key, parse_stack(wanted, basis=BASIS))),
        )


def passes(program, examples):
    for given, wanted in examples:
        result = run_program(program, given)
        if isinstance(result, str) or tuple(map(value_key, result[0])) != wanted:
            return False
    return True


def timeout(_signum, _frame):
    raise TimeoutError


def audit():
    """Every program, with one timer over the shown and hidden checks together."""
    programs = bank()
    tasks = load(OUT / "tasks.jsonl")
    write_json(OUT / "audit-meta.json", provenance())
    signal.signal(signal.SIGALRM, timeout)
    gc.freeze()
    with (OUT / "audit.jsonl").open("x") as f:
        for i, task in enumerate(tasks):
            run_body.cache_clear()
            shown = list(pairs(task.inputs, task.outputs))
            hidden = list(pairs(task.held_out_inputs, task.held_out_outputs))
            row = {
                "id": task.behaviour,
                "shown": [],
                "verified": [],
                "unknown_shown": [],
                "unknown_hidden": [],
            }
            start = clock()
            for j, program in enumerate(programs):
                phase = "shown"
                try:
                    signal.setitimer(signal.ITIMER_REAL, 1)
                    fit = passes(program, shown)
                    if fit:
                        phase = "hidden"
                    solved = fit and passes(program, hidden)
                except TimeoutError:
                    row["unknown_" + phase].append(j)
                    fit, solved = phase == "hidden", False
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if fit:
                    row["shown"].append(j)
                if solved:
                    row["verified"].append(j)
            row["seconds"] = clock() - start
            print(json.dumps(row), file=f, flush=True)
            print(i + 1, "audited", round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
