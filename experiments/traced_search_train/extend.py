"""Extend instead of restart: search a chain's larger task from the program found for its smaller one.

    systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
        uv run python experiments/traced_search_train/extend.py PAYLOAD OUT.json \
        --solve SOLVE.json [MORE.json ...] [--checkpoint DIR]
    uv run python experiments/traced_search_train/extend.py --replot OUT.json

Pairs are two tasks from one reference solution (``behaviour`` is
``<solution id>@<node>``) where the smaller's expression is a strict AST
subtree of the larger's, and the solve JSONs hold a held-out-passing program
``p`` for the smaller. For each pair:

- ``restart``: the solve JSON's own row for the larger task, searched from
  its arguments;
- ``extend``: BEST's beam, library off, from the stacks ``p`` leaves on the
  larger task's shown inputs (the smaller's value alone);
- ``extend_args``: the same from the arguments with the smaller's value on
  top, by running ``dup p`` (one argument) or ``over over p`` (two); tasks
  with three arguments are skipped.

An extended program is the prefix followed by what the beam found, graded on
the larger task's held-out examples. The prefix does not count against the
beam's depth. Rows join the payload by ``behaviour``, as in harvest.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest import (  # noqa: E402
    INK,
    MUTED,
    NAMES,
    SERIES,
    band,
    nested,
    plt,
    solution,
    steps,
    style,
)

from wandering_light.solve import BEST, commit, dirty, tasks_digest  # noqa: E402
from wandering_light.stack_beam import beam_solve, step_all_quiet  # noqa: E402
from wandering_light.stack_machine import (  # noqa: E402
    Config,
    format_stack,
    parse_stack,
)
from wandering_light.stack_pbe import BASIS, OP_BY_NAME, load  # noqa: E402
from wandering_light.stack_pbe_eval import grade  # noqa: E402
from wandering_light.stack_policy import PolicyScorer, load_policy  # noqa: E402
from wandering_light.stack_policy_hub import fetch_stack_policy  # noqa: E402

PREFIX = {1: ("dup",), 2: ("over", "over")}


def run_prefix(program, inputs):
    """The shown inputs after ``program``, as stack texts, or None if refused."""
    product = tuple(parse_stack(text, basis=BASIS) for text in inputs)
    for name in program:
        product, _fuel, _stepped = step_all_quiet(product, OP_BY_NAME[name])
        if product is None:
            return None
    texts = tuple(format_stack(Config(stack)) for stack in product)
    if tuple(parse_stack(t, basis=BASIS) for t in texts) != product:
        return None  # a state the text form cannot carry
    return texts


def extended(task, prefix, scorer):
    inputs = run_prefix(prefix, task.inputs)
    if inputs is None:
        return {"ran": False, "reason": "prefix refused or not representable"}
    started = time.perf_counter()
    result = beam_solve(
        dataclasses.replace(task, inputs=inputs),
        scorer,
        beam_width=BEST.beam_width,
        max_depth=BEST.max_depth,
        guard=BEST.guard,
        max_state_atoms=BEST.max_state_atoms,
    )
    seconds = time.perf_counter() - started
    program = None if result.program is None else (*prefix, *result.program)
    score = None if program is None else grade(program, task, empty_is_identity=True)
    return {
        "ran": True,
        "solved": bool(score and score.solved),
        "shown_fit": bool(score and score.shown),
        "program": None if program is None else list(program),
        "suffix_depth": result.depth,
        "termination": result.termination,
        "seconds": seconds,
    }


def pairs_of(tasks, rows):
    by_solution = defaultdict(list)
    for task in tasks:
        if task.behaviour in rows:
            by_solution[solution(task)].append(task)
    for members in by_solution.values():
        for a, b in combinations(members, 2):
            for small, large in ((a, b), (b, a)):
                if rows[small.behaviour]["solved"] and nested(
                    small.summary, large.summary
                ):
                    yield small, large


def figure(summary, out):
    """Pairs solved by restart and by either extension, by the larger task's band."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = range(len(NAMES))
    cells = [summary["by_large_band"][n] for n in NAMES]
    for offset, key, label, colour in (
        (-0.17, "restart", "search from the arguments", SERIES["hand-written"]),
        (0.17, "either_extend", "extend the smaller task's program", SERIES["codeio"]),
    ):
        heights = [c.get(key, 0) for c in cells]
        ax.bar(
            [i + offset for i in x], heights, 0.32, color=colour, label=label, zorder=2
        )
        for i, h in zip(x, heights, strict=True):
            if h:
                ax.text(
                    i + offset,
                    h,
                    str(h),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK,
                )
    ax.set_xticks(
        list(x),
        [f"{n}\n{c.get('pairs', 0)} pairs" for n, c in zip(NAMES, cells, strict=True)],
    )
    a = summary["all"]
    style(
        ax,
        f"Extending solves {a['extend_only']} larger tasks a fresh search misses, "
        f"and misses {a['restart_only']}",
    )
    ax.set_xlabel("larger task's Python steps", fontsize=9, color=MUTED)
    ax.set_ylabel("pairs whose larger task is solved", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160)


def main(argv=None):
    if argv is None and sys.argv[1:2] == ["--replot"]:
        path = Path(sys.argv[2])
        figure(json.loads(path.read_text())["summary"], path.with_suffix(".png"))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--solve", nargs="+", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args(argv)
    tasks = load(args.tasks)
    rows = {}
    for path in args.solve:
        for row in json.loads(path.read_text())["rows"]:
            rows.setdefault(row["behaviour"], row)
    policy = args.checkpoint or fetch_stack_policy(BEST.repo_id, BEST.revision)
    scorer = PolicyScorer(load_policy(policy, device="cpu"), "cpu")
    out = []
    for small, large in pairs_of(tasks, rows):
        p = tuple(rows[small.behaviour]["program"])
        arity = len(parse_stack(large.inputs[0], basis=BASIS))
        record = {
            "small": small.behaviour,
            "large": large.behaviour,
            "small_summary": small.summary,
            "large_summary": large.summary,
            "small_steps": steps(small),
            "large_steps": steps(large),
            "large_band": band(steps(large)),
            "arity": arity,
            "prefix": list(p),
            "restart": {
                k: rows[large.behaviour][k]
                for k in ("solved", "shown_fit", "program", "source", "termination")
            },
            "extend": extended(large, p, scorer),
            "extend_args": extended(large, PREFIX[arity] + p, scorer)
            if arity in PREFIX
            else {"ran": False, "reason": "three arguments"},
        }
        out.append(record)
        print(
            f"{len(out)} {large.behaviour} restart={record['restart']['solved']} "
            f"extend={record['extend'].get('solved')} "
            f"extend_args={record['extend_args'].get('solved')}",
            flush=True,
        )

    def tally(selected):
        count = Counter()
        for r in selected:
            r_s = r["restart"]["solved"]
            e_s = r["extend"].get("solved", False) or r["extend_args"].get(
                "solved", False
            )
            count["pairs"] += 1
            count["restart"] += r_s
            count["extend"] += r["extend"].get("solved", False)
            count["extend_args"] += r["extend_args"].get("solved", False)
            count["either_extend"] += e_s
            count["extend_only"] += e_s and not r_s
            count["restart_only"] += r_s and not e_s
        return dict(count)

    gaps = Counter(r["large_steps"] - r["small_steps"] for r in out)
    summary = {
        "all": tally(out),
        "one_step_apart": tally(
            [r for r in out if r["large_steps"] - r["small_steps"] == 1]
        ),
        "by_large_band": {
            n: tally([r for r in out if r["large_band"] == n]) for n in NAMES
        },
        "pairs_by_step_gap": dict(sorted(gaps.items())),
        "distinct_large_tasks": len({r["large"] for r in out}),
        "distinct_large_gained": len(
            {
                r["large"]
                for r in out
                if not r["restart"]["solved"]
                and (r["extend"].get("solved") or r["extend_args"].get("solved"))
            }
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "tasks_file": str(args.tasks),
                "tasks_sha256": tasks_digest(args.tasks),
                "solves": [str(p) for p in args.solve],
                "checkpoint": str(policy),
                "commit": commit(),
                "dirty": dirty(),
                "search": {
                    "beam_width": BEST.beam_width,
                    "max_depth": BEST.max_depth,
                    "guard": BEST.guard,
                    "max_state_atoms": BEST.max_state_atoms,
                    "library": False,
                },
                "summary": summary,
                "pairs": out,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    figure(summary, args.out.with_suffix(".png"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
