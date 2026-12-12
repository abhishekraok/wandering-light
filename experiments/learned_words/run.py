"""Search traced tasks with a word list, mine words from found programs, report.

Run from the repo root as ``python -m experiments.learned_words.run``:

    solve PAYLOAD OUT --words none|authored|WORDS.json [--n N] --slice tune|mine|all
    mine ROWS_OR_WITNESSES... OUT --train PAYLOAD
    report OUT_PREFIX ARM=RESULT.json...

See hypotheses/learned-library-words.md for the protocol.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wandering_light.macro_actions import LIBRARY as MACROS
from wandering_light.macro_actions import action_names, expand_program
from wandering_light.program_embedding_artifacts import git_metadata
from wandering_light.stack_machine import run_body
from wandering_light.stack_pbe import load
from wandering_light.stack_pbe_eval import grade

from . import beam

BASE = action_names()[:28]
BANDS = [("0-1", 0, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-8", 6, 8)]
BANDS.append(("9+", 9, 10**9))
GRADE_SECONDS = 20
MAX_NGRAM, MAX_BODY = 6, 24  # tokens per mined n-gram, base ops per word


def parent(behaviour: str) -> str:
    name = behaviour.rsplit("@", 1)[0]
    return name[:-2] if name.endswith(("_I", "_C")) else name


def tuning(behaviour: str) -> bool:
    """The 291-task slice of hypotheses/traced-paired-policy.md (branch 9688538)."""
    return hashlib.sha256(parent(behaviour).encode()).digest()[0] < 32


def band(task) -> str:
    steps = int(task.tags[3].removeprefix("steps-"))
    return next(name for name, lo, hi in BANDS if lo <= steps <= hi)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(argv) -> dict:
    return {
        **git_metadata(Path(__file__).resolve().parents[2]),
        "argv": argv,
        "wandb_run.url": None,
        "loadavg": os.getloadavg(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def words(spec: str, n: int | None) -> list[tuple[str, list[str]]]:
    extra = []
    if spec == "authored":
        extra = [(name, expand_program([name])) for name in action_names()[28:]]
    elif spec != "none":
        extra = [
            (w["name"], w["body"]) for w in json.loads(Path(spec).read_text())["words"]
        ]
    return [(op, [op]) for op in BASE] + extra[:n]


# Fork workers read these globals, set in the parent before the pool starts.
TASKS, LIBRARY, ARGS = [], None, None


def _alarm(*_):
    raise TimeoutError


def solve_one(index: int) -> dict:
    task = TASKS[index]
    row = {"behaviour": task.behaviour, "band": band(task)}
    try:
        start = time.monotonic()
        result = beam.search(
            task.inputs,
            task.outputs,
            LIBRARY,
            seed=ARGS.seed,
            width=ARGS.width,
            seconds=ARGS.seconds,
        )
        row |= result._asdict() | {"search_seconds": time.monotonic() - start}
        row["solved"] = False
        if result.program is not None:
            # A held-out input can make a found program run for hours.
            print("grading", task.behaviour, file=sys.stderr, flush=True)
            run_body.cache_clear()
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(GRADE_SECONDS)
            try:
                score = grade(result.program, task, empty_is_identity=True)
            finally:
                signal.alarm(0)
            row |= {"shown": score.shown, "solved": score.solved}
    except TimeoutError:
        row |= {"termination": "grade_timeout", "solved": None}
    except Exception as error:  # one task must not lose the run
        row |= {"termination": f"error: {error!r}", "solved": None}
    return row


def summarize(rows: list[dict]) -> dict:
    cells = {name: {"tasks": 0, "solved": 0} for name, _, _ in BANDS}
    for row in rows:
        cells[row["band"]]["tasks"] += 1
        cells[row["band"]]["solved"] += bool(row["solved"])
    return {
        "tasks": len(rows),
        "solved": sum(bool(r["solved"]) for r in rows),
        "not_run": [r["behaviour"] for r in rows if r["solved"] is None],
        "by_band": cells,
        "terminations": Counter(r["termination"] for r in rows),
        "word_uses": Counter(a for r in rows if r["solved"] for a in r["actions"]),
    }


def solve(args) -> None:
    global TASKS, LIBRARY, ARGS
    meta = provenance(sys.argv)
    tasks = load(args.payload)
    if args.slice != "all":
        tasks = [t for t in tasks if tuning(t.behaviour) == (args.slice == "tune")]
    beam.build()
    library = words(args.words, args.n)
    TASKS, LIBRARY, ARGS = tasks, beam.Library(library), args
    meta |= {
        "payload": str(args.payload),
        "payload_sha256": sha256(args.payload),
        "words_spec": args.words,
        "words_sha256": None
        if args.words in ("none", "authored")
        else sha256(Path(args.words)),
        "macros_sha256": sha256(MACROS),
        "library": library,
        "config": {k: str(v) for k, v in vars(args).items() if k != "func"},
    }
    out = Path(args.out)
    start = time.monotonic()
    rows = []
    with (
        out.with_suffix(".rows.jsonl").open("w") as handle,
        ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as pool,
    ):
        for row in pool.map(solve_one, range(len(tasks))):
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    meta |= {"wall_seconds": time.monotonic() - start, "loadavg_end": os.getloadavg()}
    summary = summarize(rows)
    out.write_text(json.dumps({**meta, "summary": summary}, indent=1) + "\n")
    print(
        f"{args.out}: {summary['solved']}/{len(rows)} solved in {meta['wall_seconds']:.0f} s"
    )


def corpus(paths: list[Path], train: Path) -> dict[str, tuple[str, ...]]:
    """The shortest graded program per non-tuning train task across the inputs."""
    known = {t.behaviour for t in load(train)}
    best: dict[str, tuple[str, ...]] = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                name, program = row["behaviour"], row.get("program")
                if (
                    name in known
                    and not tuning(name)
                    and program is not None
                    and row.get("solved", True)
                    and (name not in best or len(program) < len(best[name]))
                ):
                    best[name] = tuple(program)
    return best


def mine(programs: dict[str, tuple[str, ...]], limit: int = 128) -> list[dict]:
    """Greedy compression: repeatedly name the fragment saving the most ops.

    A fragment's gain is (number of task families it occurs in) x (tokens - 1).
    Each chosen fragment replaces its occurrences, so later words may contain it.
    """
    families = [(parent(name), list(p)) for name, p in sorted(programs.items())]
    body: dict[str, tuple[str, ...]] = {op: (op,) for op in BASE}
    chosen = []
    while len(chosen) < limit:
        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for family, tokens in families:
            for i in range(len(tokens)):
                for n in range(2, min(MAX_NGRAM, len(tokens) - i) + 1):
                    gram = tuple(tokens[i : i + n])
                    if sum(len(body[t]) for t in gram) <= MAX_BODY:
                        support[gram].add(family)
        existing = {body[w["name"]] for w in chosen}
        ranked = sorted(
            (
                (-len(fams) * (len(gram) - 1), len(gram), gram)
                for gram, fams in support.items()
                if len(fams) >= 2
                and tuple(t for g in gram for t in body[g]) not in existing
            ),
        )
        if not ranked:
            break
        gram = ranked[0][2]
        name = f"w{len(chosen)}"
        body[name] = tuple(t for g in gram for t in body[g])
        chosen.append(
            {
                "name": name,
                "body": list(body[name]),
                "as_words": list(gram),
                "families": len(support[gram]),
                "gain": -ranked[0][0],
            }
        )
        for _, tokens in families:
            i = 0
            while i <= len(tokens) - len(gram):
                if tuple(tokens[i : i + len(gram)]) == gram:
                    tokens[i : i + len(gram)] = [name]
                i += 1
    return chosen


def mine_command(args) -> None:
    programs = corpus(args.sources, args.train)
    chosen = mine(programs)
    meta = provenance(sys.argv) | {
        "sources": {str(p): sha256(p) for p in args.sources},
        "train_sha256": sha256(args.train),
        "corpus_tasks": len(programs),
        "corpus_families": len({parent(n) for n in programs}),
        "corpus_ops": sum(map(len, programs.values())),
    }
    Path(args.out).write_text(json.dumps({**meta, "words": chosen}, indent=1) + "\n")
    print(f"{len(programs)} programs -> {len(chosen)} words")


def report(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = {}
    for spec in args.arms:
        label, path = spec.split("=", 1)
        arms[label] = json.loads(Path(path).read_text())
    names = [name for name, _, _ in BANDS] + ["all"]
    table = {}
    for label, result in arms.items():
        cells = result["summary"]["by_band"]
        rates = [100 * c["solved"] / c["tasks"] for c in cells.values()]
        rates.append(100 * result["summary"]["solved"] / result["summary"]["tasks"])
        table[label] = rates
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    colors = ["#8c8c8c", "#257de0", "#f47230", "#00b894", "#9b59b6"]
    step = 0.8 / len(table)
    for k, (label, rates) in enumerate(table.items()):
        xs = [i + (k - (len(table) - 1) / 2) * step for i in range(len(names))]
        ax.bar(xs, rates, step * 0.95, label=label, color=colors[k % len(colors)])
    tasks = [
        c["tasks"] for c in next(iter(arms.values()))["summary"]["by_band"].values()
    ]
    tasks.append(sum(tasks))
    ax.set_xticks(
        range(len(names)), [f"{n}\n({t})" for n, t in zip(names, tasks, strict=True)]
    )
    ax.set_xlabel("trace steps (dev tasks)")
    ax.set_ylabel("dev solved on held-out examples (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(args.title, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{args.out}.png")
    Path(f"{args.out}.json").write_text(
        json.dumps({"bands": names, "percent": table, **provenance(sys.argv)}, indent=1)
    )
    for label, rates in table.items():
        print(f"{label:>24}", " ".join(f"{r:5.1f}" for r in rates))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(required=True)
    run = modes.add_parser("solve")
    run.add_argument("payload", type=Path)
    run.add_argument("out")
    run.add_argument("--words", required=True)
    run.add_argument("--n", type=int)
    run.add_argument("--slice", choices=("tune", "mine", "all"), required=True)
    run.add_argument("--width", type=int, required=True)
    run.add_argument("--seconds", type=float, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.set_defaults(func=solve)
    mined = modes.add_parser("mine")
    mined.add_argument("sources", type=Path, nargs="+")
    mined.add_argument("out")
    mined.add_argument("--train", type=Path, required=True)
    mined.set_defaults(func=mine_command)
    out = modes.add_parser("report")
    out.add_argument("out")
    out.add_argument("arms", nargs="+")
    out.add_argument("--title", default="")
    out.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
