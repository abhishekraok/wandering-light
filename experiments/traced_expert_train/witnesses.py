"""Check the traced-stack-dsl expert witnesses and turn them into training tasks.

    uv run python experiments/traced_expert_train/witnesses.py \
        TRAIN.jsonl.gz WITNESSES.jsonl.gz OUT [--dev DEV.jsonl.gz] [--union TASKS.jsonl]

Each witness row names a traced training task by ``behaviour`` and carries a
base-op (mark-28) program. A witness is kept when its task is in TRAIN, its
examples are TRAIN's, and `stack_pbe_eval.grade` passes it on the shown and the
held-out examples of TRAIN's copy of the task. Writes to OUT:

- ``tasks-all.jsonl``: every kept witness, as TRAIN's task with the witness as
  its program, one `stack_pbe.Task` per line (`staged_arms.py --new-tasks`).
- ``tasks-depth48.jsonl``: the same, only witnesses of at most 48 base ops
  (BEST's beam depth).
- ``witnesses.json``: counts, failures, lengths by step band, overlap with
  ``--union`` (another arm's task file) and provenance.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "traced_search_train"))
from harvest import NAMES, band, steps  # noqa: E402

from wandering_light.stack_pbe import load  # noqa: E402
from wandering_light.stack_pbe_eval import grade  # noqa: E402

DEPTH = 48  # solve.BEST's beam depth, in base ops
SAME = ("inputs", "outputs", "held_out_inputs", "held_out_outputs")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def lengths(values: list[int]) -> dict:
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": median(values),
        "p90": values[min(len(values) - 1, int(0.9 * len(values)))],
        "max": values[-1],
        "over_depth": sum(v > DEPTH for v in values),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("train", type=Path)
    parser.add_argument("witnesses", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--union", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    train = {t.behaviour: t for t in load(args.train)}
    dev = {t.behaviour for t in load(args.dev)} if args.dev else set()
    with gzip.open(args.witnesses, "rt") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    failures: dict[str, list[str]] = defaultdict(list)
    kept = []
    seen = set()
    for row in rows:
        name = row["behaviour"]
        if name in seen:
            failures["duplicate"].append(name)
            continue
        seen.add(name)
        if name in dev:
            failures["in_dev"].append(name)
            continue
        task = train.get(name)
        if task is None:
            failures["not_in_train"].append(name)
            continue
        if any(tuple(row[key]) != getattr(task, key) for key in SAME):
            failures["examples_differ"].append(name)
            continue
        program = tuple(row["program"])
        if len(program) != row["length"]:
            failures["length_field_wrong"].append(name)
        score = grade(program, task)
        if not score.solved:
            why = (
                "unparsed"
                if not score.parsed
                else "illegal"
                if not score.legal
                else "fails_shown"
                if not score.shown
                else "fails_held_out"
            )
            failures[why].append(name)
            continue
        kept.append(dataclasses.replace(task, program=program, length=len(program)))

    by_band: dict[str, list[int]] = defaultdict(list)
    for task in kept:
        by_band[band(steps(task))].append(task.length)
    train_by_band = Counter(band(steps(t)) for t in train.values())
    table = {
        name: {"train_tasks": train_by_band[name], **lengths(by_band[name])}
        for name in NAMES
    }
    table["all"] = {
        "train_tasks": len(train),
        **lengths([t.length for t in kept]),
    }

    for name, keep in (
        ("tasks-all.jsonl", lambda t: True),
        ("tasks-depth48.jsonl", lambda t: t.length <= DEPTH),
    ):
        with (args.out / name).open("w") as handle:
            for task in kept:
                if keep(task):
                    handle.write(
                        json.dumps(dataclasses.asdict(task), sort_keys=True) + "\n"
                    )

    overlap = None
    if args.union:
        union = {
            json.loads(line)["behaviour"]: len(json.loads(line)["program"])
            for line in args.union.read_text().splitlines()
        }
        mine = {t.behaviour: t.length for t in kept}
        both = set(union) & set(mine)
        overlap = {
            "union_tasks": len(union),
            "union_with_a_witness": len(both),
            "witness_tasks_not_in_union": len(set(mine) - set(union)),
            "witness_tasks_not_in_union_within_depth": sum(
                mine[b] <= DEPTH for b in set(mine) - set(union)
            ),
            "on_shared_tasks_witness_longer": sum(mine[b] > union[b] for b in both),
            "on_shared_tasks_witness_shorter": sum(mine[b] < union[b] for b in both),
            "on_shared_tasks_median_length_union_witness": [
                median(union[b] for b in both) if both else None,
                median(mine[b] for b in both) if both else None,
            ],
        }

    summary = {
        "witness_rows": len(rows),
        "kept": len(kept),
        "kept_within_depth": sum(t.length <= DEPTH for t in kept),
        "depth": DEPTH,
        "failures": {
            k: {"count": len(v), "behaviours": v} for k, v in failures.items()
        },
        "length_by_band": table,
        "overlap_with_union": overlap,
        "provenance": {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
            "train": str(args.train),
            "train_sha256": sha256(args.train),
            "witnesses": str(args.witnesses),
            "witnesses_sha256": sha256(args.witnesses),
            "dev_sha256": sha256(args.dev) if args.dev else None,
            "union_sha256": sha256(args.union) if args.union else None,
            "grader_sha256": sha256(ROOT / "wandering_light" / "stack_pbe_eval.py"),
            "stack_pbe_sha256": sha256(ROOT / "wandering_light" / "stack_pbe.py"),
            "stack_machine_sha256": sha256(
                ROOT / "wandering_light" / "stack_machine.py"
            ),
        },
    }
    (args.out / "witnesses.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1))
    print("failures:", {k: len(v) for k, v in failures.items()})


if __name__ == "__main__":
    main()
