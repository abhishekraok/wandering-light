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
import math
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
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
            attempts=ARGS.attempts,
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
    """Counts over graded rows; ungraded ones (solved=None) are listed apart."""
    graded = [r for r in rows if r["solved"] is not None]
    cells = {name: {"tasks": 0, "solved": 0} for name, _, _ in BANDS}
    for row in graded:
        cells[row["band"]]["tasks"] += 1
        cells[row["band"]]["solved"] += bool(row["solved"])
    return {
        "tasks": len(graded),
        "rows": len(rows),
        "solved": sum(bool(r["solved"]) for r in graded),
        "not_run": [r["behaviour"] for r in rows if r["solved"] is None],
        "by_band": cells,
        "terminations": Counter(r["termination"] for r in rows),
        "word_uses": Counter(a for r in rows if r["solved"] for a in r["actions"]),
    }


def solve(args) -> None:
    global TASKS, LIBRARY, ARGS
    if args.attempts is not None and args.attempts <= 0:
        raise SystemExit("--attempts must be positive; omit it for no work budget")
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
        "reuse_key": solve_key(args),
    }
    out = Path(args.out)
    # Rows go to a partial file; an interrupted rerun leaves the old pair intact.
    partial = out.with_suffix(".rows.jsonl.partial")
    start = time.monotonic()
    rows = []
    with (
        partial.open("w") as handle,
        ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as pool,
    ):
        for row in pool.map(solve_one, range(len(tasks))):
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    meta |= {"wall_seconds": time.monotonic() - start, "loadavg_end": os.getloadavg()}
    summary = summarize(rows)
    # Write the summary aside first; drop the old one before swapping the rows in,
    # so no reader pairs an old summary with new rows or sees a truncated one.
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**meta, "summary": summary}, indent=1) + "\n")
    out.unlink(missing_ok=True)
    partial.replace(out.with_suffix(".rows.jsonl"))
    tmp.replace(out)
    print(
        f"{args.out}: {summary['solved']}/{summary['tasks']} solved"
        f" ({len(summary['not_run'])} ungraded) in {meta['wall_seconds']:.0f} s"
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
        "reuse_key": mine_key(args.sources, args.train),
        "sources": {str(p): sha256(p) for p in args.sources},
        "train_sha256": sha256(args.train),
        "corpus_tasks": len(programs),
        "corpus_families": len({parent(n) for n in programs}),
        "corpus_ops": sum(map(len, programs.values())),
    }
    tmp = Path(args.out).with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**meta, "words": chosen}, indent=1) + "\n")
    tmp.replace(args.out)
    print(f"{len(programs)} programs -> {len(chosen)} words")


GRID = (8, 16, 32, 64, 128)
WIDTHS = (256, 1024, 4096)


def rate(path: Path) -> float | None:
    """Percent of graded tasks solved; None when no task was graded."""
    summary = json.loads(path.read_text())["summary"]
    return 100 * summary["solved"] / summary["tasks"] if summary["tasks"] else None


def solve_key(args) -> dict | None:
    """Everything that determines a solve result; None if an input is unreadable."""
    try:
        file = args.words not in ("none", "authored")
        return {
            "library": "file" if file else args.words,
            "words_sha256": sha256(Path(args.words)) if file else None,
            "n": args.n,
            "width": args.width,
            "slice": args.slice,
            "seed": args.seed,
            "attempts": args.attempts,
            "seconds": args.seconds,
            "payload_sha256": sha256(Path(args.payload)),
        }
    except OSError:
        return None


def mine_key(sources: list[Path], train: Path) -> dict | None:
    """Everything that determines a mined word list; None if an input is unreadable."""
    try:
        return {
            "sources": {str(p): sha256(Path(p)) for p in sources},
            "train_sha256": sha256(Path(train)),
        }
    except OSError:
        return None


def cached(out: Path, key: dict | None) -> bool:
    """Reuse ``out`` only if it records exactly ``key``; else set it aside, kept."""
    if not out.exists():
        return False
    old = json.loads(out.read_text()).get("reuse_key")
    if key is not None and old == key:
        return True
    if key is None:
        why = "an input is unreadable"
    elif old is None:
        why = "no recorded reuse key"
    else:
        why = "different " + ", ".join(
            sorted(k for k in key.keys() | old.keys() if key.get(k) != old.get(k))
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")  # never reuse a name
    kept = []
    for suffix in (".json", ".rows.jsonl"):
        path = out.with_suffix(suffix)
        if path.exists():
            aside = path.with_name(f"{out.stem}.superseded-{stamp}{suffix}")
            path.rename(aside)
            kept.append(aside.name)
    print(f"recomputing {out}: {why}; kept {', '.join(kept)}", flush=True)
    return False


def run_cell(
    out: Path, words_spec: str, n, width: int, slice_: str, args
) -> float | None:
    """One solve, reused only when its recorded reuse key matches."""
    cell = argparse.Namespace(**{**vars(args), "out": str(out)})
    cell.words, cell.n, cell.width, cell.slice = words_spec, n, width, slice_
    if not cached(out, solve_key(cell)):
        solve(cell)
    return rate(out)


def choose(words_path: Path, prefix: str, args) -> dict:
    """Word count N and width with the best tuning-slice rate, ties to smaller."""
    mined = len(json.loads(words_path.read_text())["words"])
    if not mined:
        print(f"{prefix}: no fragment is shared by two families", flush=True)
        return None
    cells = sorted({(min(n, mined), w) for n in GRID for w in WIDTHS})
    found = {
        (n, w): run_cell(
            args.dir / f"{prefix}-tune-n{n}-w{w}.json",
            str(words_path),
            n,
            w,
            "tune",
            args,
        )
        for n, w in cells
    }
    rates = {c: r for c, r in found.items() if r is not None}
    if not rates:
        print(f"{prefix}: no cell graded any task; nothing to compare", flush=True)
        return None
    n, w = max(rates, key=lambda c: (rates[c], -c[0], -c[1]))
    print(f"{prefix}: tuning rates {rates}; chose N={n} width={w}", flush=True)
    return {"words": str(words_path), "n": n, "width": w, "tune_rate": rates[n, w]}


def mine_to(sources: list[Path], out: Path, args) -> Path:
    if not cached(out, mine_key(sources, args.payload)):
        mine_command(
            argparse.Namespace(sources=sources, out=str(out), train=args.payload)
        )
    return out


def rounds(args) -> None:
    """Arm 2 (or, with --witnesses, the one-round arm 4) on train only."""
    if args.witnesses:
        words_path = mine_to([args.witnesses], args.dir / "arm4-words.json", args)
        final = choose(words_path, "arm4", args) or {"words": None, "n": 0}
        (args.dir / "arm4-final.json").write_text(json.dumps(final, indent=1) + "\n")
        return
    w0 = args.base_width
    history = [{"round": 0, "words": None, "n": None, "width": w0}]
    baseline = args.dir / f"tune-none-w{w0}.json"
    history[0]["tune_rate"] = run_cell(baseline, "none", None, w0, "tune", args)
    found, final = [], None
    if history[0]["tune_rate"] is None:  # no baseline, no decision
        print("round 0 graded no tuning task: comparison inconclusive", flush=True)
    else:
        found.append(
            run_cell(args.dir / "arm2-r0-mine.json", "none", None, w0, "mine", args)
        )
    sources = [args.dir / "arm2-r0-mine.rows.jsonl"]
    for k in range(1, 5 if found else 1):
        words_path = mine_to(sources, args.dir / f"arm2-r{k}-words.json", args)
        chosen = choose(words_path, f"arm2-r{k}", args)
        if chosen is None:  # nothing to mine: no improvement, keep earlier rounds
            break
        history.append({"round": k, **chosen})
        if history[-1]["tune_rate"] < max(h["tune_rate"] for h in history[:-1]) + 1:
            break
        out = args.dir / f"arm2-r{k}-mine.json"
        found.append(
            run_cell(
                out,
                str(words_path),
                history[-1]["n"],
                history[-1]["width"],
                "mine",
                args,
            )
        )
        sources.append(out.with_suffix(".rows.jsonl"))
    if found:
        final = max(history, key=lambda h: (h["tune_rate"], -h["round"]))
    (args.dir / "arm2-final.json").write_text(
        json.dumps(
            {
                "history": history,
                "mine_rates": found,
                "final": final,  # None: inconclusive, round 0 graded nothing
            },
            indent=1,
        )
        + "\n"
    )
    print(json.dumps(history), flush=True)


def report(args) -> None:
    """Bars by step band. An arm label ``panel|label`` puts it in that panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels: dict[str, dict[str, dict]] = {}
    inputs = {}
    for spec in args.arms:
        label, path = spec.split("=", 1)
        inputs[label] = {"path": path, "sha256": sha256(Path(path))}
        panel, _, label = label.rpartition("|")
        panels.setdefault(panel, {})[label] = json.loads(Path(path).read_text())

    def pct(solved: int, tasks: int) -> float:
        return 100 * solved / tasks if tasks else math.nan  # an empty band is missing

    names = [name for name, _, _ in BANDS] + ["all"]
    tables = {}
    for panel, arms in panels.items():
        tables[panel] = {}
        for label, result in arms.items():
            summary = result["summary"]
            rates = [pct(c["solved"], c["tasks"]) for c in summary["by_band"].values()]
            rates.append(pct(summary["solved"], summary["tasks"]))
            tables[panel][label] = rates
    # Gray baseline, then the reference palette's first categorical slots, by label.
    labels = list(dict.fromkeys(label for t in tables.values() for label in t))
    palette = ["#8c8c8c", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    palette += ["#008a17"]  # past seven labels the colours repeat
    colors = {label: palette[i % len(palette)] for i, label in enumerate(labels)}
    fig, axes = plt.subplots(
        1, len(tables), figsize=(9 * len(tables) ** 0.8, 4.2), dpi=150, sharey=True
    )
    axes = [axes] if len(tables) == 1 else list(axes)
    denominators, mismatched = {}, {}
    for ax, (panel, table) in zip(axes, tables.items(), strict=True):
        counts = {}
        task_sets = set()
        for label, r in panels[panel].items():
            bands = [c["tasks"] for c in r["summary"]["by_band"].values()]
            counts[label] = [*bands, r["summary"]["tasks"]]
            # Graded task set: payload, slice and the ungraded tasks left out.
            slice_ = r.get("config", {}).get("slice")
            not_run = tuple(sorted(r["summary"]["not_run"]))
            task_sets.add((r.get("payload_sha256"), slice_, not_run))
        denominators[panel] = counts
        mismatched[panel] = {
            "task_sets": len(task_sets) > 1,
            "denominators": len({tuple(c) for c in counts.values()}) > 1,
        }
        for what, bad in mismatched[panel].items():
            if bad:
                print(f"caveat: panel {panel!r} arms differ in {what}", file=sys.stderr)
        # One count per band when the arms agree, else each arm's, in label order.
        tasks = [
            str(c[0]) if len(set(c)) == 1 else "/".join(map(str, c))
            for c in zip(*counts.values(), strict=True)
        ]
        step = 0.8 / len(table)
        for k, (label, rates) in enumerate(table.items()):
            xs = [i + (k - (len(table) - 1) / 2) * step for i in range(len(names))]
            ax.bar(
                xs,
                rates,
                step,
                label=label,
                color=colors[label],
                edgecolor="white",
                lw=1,
            )
            ax.annotate(
                "" if math.isnan(rates[-1]) else f"{rates[-1]:.1f}",
                (xs[-1], rates[-1]),
                ha="center",
                va="bottom",
                fontsize=7,
                color="#191919",
                xytext=(0, 2),
                textcoords="offset points",
            )
        ax.set_xticks(
            range(len(names)),
            [f"{n}\n({t})" for n, t in zip(names, tasks, strict=True)],
        )
        ax.set_xlabel("trace steps (dev tasks)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        if panel:
            ax.set_title(panel, loc="left", fontsize=9, color="#666666")
    axes[0].set_ylabel("dev solved on held-out examples (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(args.title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{args.out}.png")
    # Share of the gap from the first arm to the third that each arm closes.
    gap = {}
    for panel, table in tables.items():
        rows = list(table.values())
        if len(rows) < 3:
            continue
        floor, ceiling = rows[0], rows[2]
        gap[panel] = {
            label: [
                (r - f) / (c - f) if c > f and not math.isnan(r) else None
                for r, f, c in zip(rates, floor, ceiling, strict=True)
            ]
            for label, rates in table.items()
        }
    Path(f"{args.out}.json").write_text(
        json.dumps(
            {
                "bands": names,
                "percent": {
                    p: {
                        k: [None if math.isnan(r) else r for r in v]
                        for k, v in t.items()
                    }
                    for p, t in tables.items()
                },
                "gap_closed": gap,
                "inputs": inputs,
                "denominators": denominators,
                "arms_differ": mismatched,
                **provenance(sys.argv),
            },
            indent=1,
        )
    )
    for panel, table in tables.items():
        for label, rates in table.items():
            cells = ("    -" if math.isnan(r) else f"{r:5.1f}" for r in rates)
            print(f"{panel + ' ' + label:>48}", " ".join(cells))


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
    run.add_argument("--attempts", type=int, help="work budget; seconds is then a cap")
    run.set_defaults(func=solve)
    mined = modes.add_parser("mine")
    mined.add_argument("sources", type=Path, nargs="+")
    mined.add_argument("out")
    mined.add_argument("--train", type=Path, required=True)
    mined.set_defaults(func=mine_command)
    loop = modes.add_parser("rounds")
    loop.add_argument("payload", type=Path, help="the train payload")
    loop.add_argument("dir", type=Path)
    loop.add_argument("--base-width", type=int, help="arm 1's chosen width")
    loop.add_argument("--witnesses", type=Path, help="run arm 4 instead")
    loop.add_argument("--seconds", type=float, required=True)
    loop.add_argument("--seed", type=int, default=0)
    loop.add_argument("--attempts", type=int)
    loop.set_defaults(func=rounds)
    out = modes.add_parser("report")
    out.add_argument("out")
    out.add_argument("arms", nargs="+")
    out.add_argument("--title", default="")
    out.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
