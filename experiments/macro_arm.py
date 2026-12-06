"""A policy whose actions include the authoring macros, on world data (macro-action-space #162).

clear-world-v3 (#161) left one term of the budget law untouched: witness length.
World-v3's eval witnesses are a median 149.5 `mark-28` ops and 28.5 actions in
the macro form they were authored in. This trains `experiments/world_arm.py`'s
arm again -- same corpora, same drops, same 1m recipe -- with every witness in
macro form (`wandering_light/macro_actions.py`): world-v3 as authored,
`stack_pbe_v4` re-tokenised. The head widens from 28 to 161 actions; states,
tokens and the machine are unchanged.

    uv run python experiments/macro_arm.py rows
    uv run python experiments/macro_arm.py train   --run-dir checkpoints/macro-arm-<date>
    uv run python experiments/macro_arm.py deficit --run-dir ...
    systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
        uv run python experiments/macro_arm.py solve --run-dir ... --seed 0 --epoch 5

`solve` executes generated programs, so it runs under the memory cap
(stack-machine-quotation-growth #172); one action there is bounded by neither
fuel nor the state cap. `solve --policies checkpoints/world-arm-20260922`
searches a 28-action checkpoint through the same loop, which is the baseline
cell.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import experiments.compute_optimal_mark28 as co  # noqa: E402
import experiments.hindsight_subtargets as hs  # noqa: E402
import experiments.world_arm as wa  # noqa: E402
from experiments.witness_deficit import summarise  # noqa: E402
from wandering_light import macro_actions as ma  # noqa: E402
from wandering_light.solve import BEST  # noqa: E402
from wandering_light.stack_beam import (  # noqa: E402
    beam_solve,
    block_encoder,
    step_all_quiet,
)
from wandering_light.stack_pbe import OPS  # noqa: E402
from wandering_light.stack_pbe_eval import grade  # noqa: E402
from wandering_light.stack_policy import (  # noqa: E402
    PolicyScorer,
    load_policy,
    save_policy,
    train_policy,
    witness_rows,
)

ARM, EPOCHS = wa.ARM, wa.EPOCHS
TOLERANCE = math.log(wa.TOLERANCE_WIDTH)
# What one top-level macro application may spend per stack during search. A
# 161-action node costs 110-320 ms against about 1 ms for the 28 ops, and the
# tail is a few looping macros (`binomial`, `factorial`, `primes-below`: over
# 100,000 fuel in one attempt). The smallest of 500 / 1,000 / 2,000 / 5,000 /
# 20,000 under which at least 98% of world-v3 TRAIN witnesses still replay:
# 518 of 522. Base ops are not capped.
MACRO_FUEL = 5_000
WORLD_V3 = wa.DATA / "stack_pbe_world_v3" / "manifest.json"


def updates(rows: int) -> int:
    return math.ceil(rows / wa.BATCH)


def rows_report(log) -> tuple[list, list]:
    """Macro-form rows, and how their training budget compares with the baseline's."""
    tasks = wa.configure()
    fit, held = co.training_rows(tasks, rows=ma.witness_rows)
    base = len(co.training_rows(tasks, rows=witness_rows)[0])
    per_epoch, base_per_epoch = updates(len(fit)), updates(base)
    matched = min(
        range(1, EPOCHS + 1), key=lambda e: abs(e * per_epoch - 3 * base_per_epoch)
    )
    log(
        f"RESULT rows: macro fit {len(fit)} validation {len(held)}; raw fit {base}; "
        f"updates per epoch {per_epoch} against {base_per_epoch}; macro epoch "
        f"{matched} ({matched * per_epoch} updates) is nearest the baseline's "
        f"epoch 3 ({3 * base_per_epoch})"
    )
    return fit, held


def train(run_dir: Path, device: str, seeds, use_wandb: bool, log) -> None:
    fit, held = rows_report(log)
    for seed in seeds:
        note = co.snapshot_note(run_dir, ARM, seed)
        if hs.policy_dir(run_dir, ARM, seed, EPOCHS).exists():
            log(f"skip train s{seed} (snapshots exist{note})")
            continue
        if note:
            log(f"train s{seed}: earlier snapshots are kept, not rewritten{note}")
        manifest = {
            "arm": ARM,
            "actions": "mark-28 + macros.txt",
            "corpora": ["stack_pbe_v4", "stack_pbe_world_v3"],
            "epochs": EPOCHS,
            "learning_rate": wa.LEARNING_RATE,
            "seed": seed,
            "dropped_behaviours": sorted(wa.CONTAMINATED),
            "provenance": co.provenance(),
        }
        run = co.wandb_run(
            f"macro-arm-{run_dir.name}-s{seed}",
            {**manifest, "train_rows": len(fit), "validation_rows": len(held)},
            ["macro-action-space", "stack_pbe_world_v3"],
            use_wandb,
        )
        url = run.url if run else None

        def save(epoch, model, row, seed=seed, manifest=manifest, url=url) -> None:
            path = hs.policy_dir(run_dir, ARM, seed, epoch)
            if not path.exists():
                state = {
                    **row,
                    "snapshot_epoch": epoch,
                    "parameters": model.parameter_count,
                }
                save_policy(
                    path, model, trainer_state=state, manifest=manifest, wandb_url=url
                )

        try:
            _model, state = train_policy(
                fit,
                held,
                co.architecture(ARM),
                epochs=EPOCHS,
                learning_rate=wa.LEARNING_RATE,
                batch_size=wa.BATCH,
                validation_batch_size=wa.VAL_BATCH,
                seed=seed,
                device=device,
                epoch_end=save,
                epoch_callback=(lambda row, run=run: run.log(row, step=row["epoch"]))
                if run
                else None,
                actions=ma.action_names(),
            )
        finally:
            if run:
                run.finish()
        co.write_json(
            run_dir / "training" / f"s{seed}.json", {**state, "wandb_url": url}
        )
        curve = " ".join(
            f"e{r['epoch']}:{r['validation_cross_entropy']:.3f}"
            for r in state["history"]
        )
        log(f"RESULT train s{seed}: [{curve}] {state['training_seconds']:.0f}s {url}")


def eval_provenance() -> dict:
    """`co.provenance()` for what `deficit` and `solve` measure on: world-v3 only.

    The world arm's own eval corpus is v4, and neither stage here loads it.
    """
    co.CORPUS_MANIFESTS, co.EVAL_CORPUS = [WORLD_V3], "stack_pbe_world_v3"
    return co.provenance()


def action_space(model) -> tuple:
    """What the search may choose, in the order the checkpoint's head scores it.

    The basis for a 28-action checkpoint; otherwise each saved action name
    resolved to its op, macros fuel-capped.
    """
    if tuple(model.actions) == tuple(op.name for op in OPS):
        return OPS
    by_name = {op.name: op for op in (*OPS, *ma.capped(ma.macro_ops(), MACRO_FUEL))}
    return tuple(by_name[name] for name in model.actions)


def score(program, task, scorer: PolicyScorer, ops) -> dict | None:
    """`staged_transfer.score` along ``program`` over any action space.

    None when ``ops`` refuses one of the program's own actions (the fuel cap).
    """
    index = {op.name: i for i, op in enumerate(ops)}
    states = ma.replay(program, task.inputs)
    encode = block_encoder(scorer, states[-1])
    deficits, top = [], 0
    for step, name in enumerate(program):
        legal = np.array(
            [[step_all_quiet(states[step], op)[0] is not None for op in ops]]
        )
        if not legal[0, index[name]]:
            return None
        row = scorer.log_probs([encode(states[step])], legal)[0]
        deficits.append(float(row[legal[0]].max() - row[index[name]]))
        top += deficits[-1] == 0.0
    running = np.cumsum(deficits)
    over = np.nonzero(running > TOLERANCE)[0]
    return {
        "length": len(program),
        "mean_deficit": float(np.mean(deficits)),
        "accumulated": float(running[-1]),
        "top1": top / len(program),
        "survival_depth": int(over[0]) if len(over) else len(program),
    }


def deficit(run_dir: Path, policies: Path, seeds, epochs, log) -> None:
    """Per-step deficit along world-v3 eval witnesses, in the policy's own action space."""
    out = run_dir / f"deficit-{policies.name}.json"
    known = json.loads(out.read_text()) if out.exists() else {}
    tasks = wa.world_eval()
    for seed in seeds:
        for epoch in epochs:
            key, path = f"s{seed}-e{epoch}", hs.policy_dir(policies, ARM, seed, epoch)
            if key in known or not path.exists():
                continue
            model = load_policy(path)
            ops, scorer = action_space(model), PolicyScorer(model, "cpu")
            macro = len(ops) > len(OPS)
            scored = [
                (t, score(ma.macro_form(t) if macro else t.program, t, scorer, ops))
                for t in tasks
            ]
            rows = [{"behaviour": t.behaviour, **got} for t, got in scored if got]
            cell = known[key] = {
                **summarise(rows, TOLERANCE),
                "actions": len(ops),
                "refused_by_fuel_cap": sorted(
                    t.behaviour for t, got in scored if not got
                ),
                "policy": str(path),
                "provenance": eval_provenance(),
            }
            out.write_text(json.dumps(known, indent=2, sort_keys=True) + "\n")
            log(
                f"RESULT deficit {policies.name} {key}: length {cell['length']['median']}, "
                f"{cell['per_step_deficit']['median']} nats/step, accumulated "
                f"{cell['accumulated_deficit']['median']}, within budget "
                f"{cell['within_budget']}/{cell['witnesses']}, top-1 {cell['top1_share']}"
            )


_WORKER: dict = {}


def _load(path: str, threads: int) -> None:
    """One search process: its own policy, tasks and (empty) `run_body` memo."""
    torch.set_num_threads(threads)
    model = load_policy(Path(path))
    _WORKER.update(
        ops=action_space(model),
        scorer=PolicyScorer(model, "cpu"),
        tasks=wa.world_eval(),
    )
    gc.freeze()


def _search(index: int) -> dict:
    task = _WORKER["tasks"][index]
    found = beam_solve(
        task,
        _WORKER["scorer"],
        beam_width=BEST.beam_width,
        max_depth=BEST.max_depth,
        guard=BEST.guard,
        max_state_atoms=BEST.max_state_atoms,
        ops=_WORKER["ops"],
    )
    written_out = None if found.program is None else ma.expand_program(found.program)
    graded = written_out and grade(written_out, task, empty_is_identity=True)
    return {
        "behaviour": task.behaviour,
        "solved": bool(graded and graded.solved),
        "memorised": bool(graded and graded.memorised),
        "illegal_when_graded": bool(graded and not graded.legal),
        "termination": found.termination,
        "depth": found.depth,
        "seconds": found.seconds,
        "executions": found.executions,
        "fuel": found.fuel,
        "program": found.program,
        "ops_written_out": written_out and len(written_out),
    }


def solve(
    run_dir: Path, policies: Path, seed: int, epoch: int, workers: int, skip, log
) -> None:
    """The acceptance test: `BEST`'s beam over the policy's action space, graded held out.

    ``workers`` processes share the 44 tasks. Coverage does not depend on it;
    the clock does (each process starts with a cold `run_body` memo and
    competes for cores), so a cell records how many it ran with.

    ``skip`` names behaviours whose search was seen not to terminate (one
    action that fuel does not bound, stack-machine-quotation-growth #172). They
    are recorded as ``not_run`` and counted neither solved nor unsolved.
    """
    out = run_dir / f"solve-{policies.name}-s{seed}-e{epoch}.json"
    if out.exists():
        log(f"skip {out.name}")
        return
    path = hs.policy_dir(policies, ARM, seed, epoch)
    threads = co.CPU_THREADS if workers == 1 else 1
    started = time.perf_counter()
    rows = []
    todo = [i for i, t in enumerate(wa.world_eval()) if t.behaviour not in skip]
    with ProcessPoolExecutor(
        workers, get_context("spawn"), initializer=_load, initargs=(str(path), threads)
    ) as pool:
        for row in pool.map(_search, todo):
            rows.append(row)
            log(
                f"  {out.stem} {row['behaviour']}: {row['termination']} "
                f"{'solved' if row['solved'] else ''} {row['seconds']:.0f}s"
            )
    summary = {
        "tasks": len(rows),
        "solved": sum(r["solved"] for r in rows),
        "memorised": sum(r["memorised"] for r in rows),
        "seconds": sum(r["seconds"] for r in rows),
        "wall_seconds": time.perf_counter() - started,
        "executions": sum(r["executions"] for r in rows),
        "terminations": dict(Counter(r["termination"] for r in rows)),
    }
    actions = len(load_policy(path).actions)
    co.write_json(
        out,
        {
            "policy": str(path),
            "actions": actions,
            "macro_fuel_cap": MACRO_FUEL if actions > len(OPS) else None,
            "beam_width": BEST.beam_width,
            "max_depth": BEST.max_depth,
            "workers": workers,
            "not_run": sorted(skip),
            "summary": summary,
            "rows": rows,
            "host": co.host(),
            "provenance": eval_provenance(),
        },
    )
    log(f"RESULT solve {policies.name} s{seed} e{epoch}: {summary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("rows", "train", "deficit", "solve"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--policies", type=Path, help="run directory holding the policies"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--epochs", default=",".join(str(e) for e in range(1, EPOCHS + 1))
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1, help="solve processes")
    parser.add_argument(
        "--skip", default="", help="behaviours whose search does not terminate"
    )
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        stamped = f"{time.strftime('%H:%M:%S')} {line}"
        print(stamped, flush=True)
        if args.run_dir:
            with (args.run_dir / "log.txt").open("a") as handle:
                handle.write(stamped + "\n")

    if args.stage == "rows":
        rows_report(log)
        return 0
    args.run_dir.mkdir(parents=True, exist_ok=True)
    policies = args.policies or args.run_dir
    seeds = [int(s) for s in args.seeds.split(",") if s]
    epochs = [int(e) for e in args.epochs.split(",") if e]
    if args.stage == "train":
        train(args.run_dir, args.device, seeds, not args.no_wandb, log)
    elif args.stage == "deficit":
        deficit(args.run_dir, policies, seeds, epochs, log)
    else:
        skip = {name for name in args.skip.split(",") if name}
        solve(args.run_dir, policies, args.seed, args.epoch, args.workers, skip, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
