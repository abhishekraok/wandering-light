"""`BEST`'s beam over a policy's own action space on any payload, time-capped per task.

The control for the Codex native stack search on traced dev (see
hypotheses/policy-beam-with-library-words.md): the same 133 authoring words,
chosen by a policy-guided beam instead of an enumerative portfolio. It is
`experiments/macro_arm.py`'s search cell with a payload argument, a deadline
and a hard stop, because one macro action can outlive any deadline
(stack-machine-quotation-growth #172).

    systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- taskset -c 8-15 \
        uv run python experiments/traced_values/macro_beam_control.py PAYLOAD POLICY OUT.json
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from experiments.macro_arm import MACRO_FUEL, action_space  # noqa: E402
from wandering_light import macro_actions as ma  # noqa: E402
from wandering_light.solve import BEST, commit, dirty, host, tasks_digest  # noqa: E402
from wandering_light.stack_beam import beam_solve  # noqa: E402
from wandering_light.stack_machine import run_body  # noqa: E402
from wandering_light.stack_pbe import load  # noqa: E402
from wandering_light.stack_pbe_eval import grade  # noqa: E402
from wandering_light.stack_policy import PolicyScorer, load_policy  # noqa: E402


def worker(policy: str, payload: str, seconds: float, me: int, inbox, outbox) -> None:
    """One search process: its own policy, one thread, a cleared memo per task."""
    torch.set_num_threads(1)
    model = load_policy(Path(policy))
    ops, scorer, tasks = (
        action_space(model),
        PolicyScorer(model, "cpu"),
        load(Path(payload)),
    )
    gc.freeze()
    for index in iter(inbox.get, None):
        run_body.cache_clear()
        outbox.put(("start", me, index, None))
        started = time.perf_counter()
        found = beam_solve(
            tasks[index],
            scorer,
            beam_width=BEST.beam_width,
            max_depth=BEST.max_depth,
            guard=BEST.guard,
            max_state_atoms=BEST.max_state_atoms,
            deadline=started + seconds,
            ops=ops,
        )
        row = {
            "index": index,
            "program": found.program,
            "termination": found.termination,
            "depth": found.depth,
            "seconds": time.perf_counter() - started,
            "executions": found.executions,
        }
        outbox.put(("done", me, index, row))


def search(
    policy: Path, payload: Path, workers: int, seconds: float, log
) -> list[dict]:
    """Every task's row, in payload order; a task killed past its cap is ``not_run``."""
    ctx, total = mp.get_context("spawn"), len(load(payload))
    outbox, todo, rows = ctx.Queue(), list(range(total))[::-1], {}
    pool: dict[int, tuple] = {}  # worker -> (process, inbox, task index, started)

    def spawn(me: int) -> None:
        inbox = ctx.Queue()
        args = (str(policy), str(payload), seconds, me, inbox, outbox)
        process = ctx.Process(target=worker, args=args, daemon=True)
        process.start()
        pool[me] = (process, inbox, None, None)

    for me in range(workers):
        spawn(me)
    while len(rows) < total:
        for me, (process, inbox, busy, _) in list(pool.items()):
            if busy is None and todo:
                pool[me] = (process, inbox, todo[-1], None)
                inbox.put(todo.pop())
        try:
            kind, me, index, row = outbox.get(timeout=1.0)
        except queue.Empty:
            kind = None
        if kind == "start":
            pool[me] = (*pool[me][:2], index, time.perf_counter())
        elif kind == "done":
            rows[index] = row
            pool[me] = (*pool[me][:2], None, None)
            log(
                f"{len(rows)}/{total} #{index} {row['termination']} {row['seconds']:.1f}s"
            )
        for me, (process, _, index, started) in list(pool.items()):
            # The deadline is read between actions only; three caps over is a stuck action.
            if started is not None and time.perf_counter() - started > 3 * seconds + 10:
                process.kill()
                rows[index] = {
                    "index": index,
                    "program": None,
                    "termination": "not_run",
                }
                log(f"{len(rows)}/{total} #{index} killed past the cap: not_run")
                spawn(me)
    for _, inbox, _, _ in pool.values():
        inbox.put(None)
    return [rows[i] for i in range(total)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("payload", type=Path)
    parser.add_argument("policy", type=Path, help="a saved policy directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=20.0, help="cap per task")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {line}", file=sys.stderr, flush=True)

    load_before, started = os.getloadavg(), time.perf_counter()
    rows = search(args.policy, args.payload, args.workers, args.seconds, log)
    searched = time.perf_counter() - started
    for row, task in zip(rows, load(args.payload), strict=True):
        written = None if row["program"] is None else ma.expand_program(row["program"])
        run_body.cache_clear()
        score = written is not None and grade(written, task, empty_is_identity=True)
        row.update(
            behaviour=task.behaviour,
            tags=sorted(task.tags),
            solved=bool(score and score.solved),
            shown_fit=bool(score and score.shown),
            illegal_when_graded=bool(score and not score.legal),
            ops_written_out=written and len(written),
        )
    ran = [r for r in rows if r["termination"] != "not_run"]
    actions = len(load_policy(args.policy).actions)
    report = {
        "policy": str(args.policy),
        "actions": actions,
        "macro_fuel_cap": MACRO_FUEL if actions > 28 else None,
        "beam_width": BEST.beam_width,
        "max_depth": BEST.max_depth,
        "workers": args.workers,
        "seconds_cap": args.seconds,
        "summary": {
            "tasks": len(rows),
            "solved": sum(r["solved"] for r in rows),
            "shown_fit": sum(r["shown_fit"] for r in rows),
            "not_run": len(rows) - len(ran),
            "terminations": dict(Counter(r["termination"] for r in rows)),
            "search_wall_seconds": searched,
            "wall_seconds": time.perf_counter() - started,
            "worker_seconds": sum(r["seconds"] for r in ran),
        },
        "tasks_file": str(args.payload),
        "tasks_sha256": tasks_digest(args.payload),
        "commit": commit(),
        "dirty": dirty(),
        "host": host("cpu")
        | {"loadavg_before": load_before, "loadavg_after": os.getloadavg()},
        "rows": rows,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
