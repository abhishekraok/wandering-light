"""Search traced tasks with a word list, mine words from found programs, report.

Run from the repo root as ``python -m experiments.learned_words.run``:

    solve PAYLOAD OUT --words none|authored|WORDS.json [--n N] --slice tune|mine|all
    mine ROWS_OR_WITNESSES... OUT --train PAYLOAD
    report OUT_PREFIX ARM=RESULT.json...
    fits-read FITS.json...    (the registered shortest-fit rules, mechanically)

Nothing existing is overwritten, renamed or reused: ``solve`` and ``mine`` write
beside an existing output under a timestamped name, and ``rounds`` computes
every cell afresh, naming its files with ``--tag`` (default: its start time).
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
import re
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
            fits=getattr(ARGS, "fits", 1),
        )
        row |= result._asdict() | {"search_seconds": time.monotonic() - start}
        # A native engine error (bad library, setup failure) is not a failed solve.
        row["solved"] = None if result.termination == "error" else False
        if result.program is not None and getattr(ARGS, "fits", 1) > 1:
            # Each fit is graded under its own alarm; the first fit is the row's.
            row |= choose_fits(task, result.fits)
            first = row["fit_scores"][0]
            row |= {"shown": first["shown"], "solved": first["solved"]}
            if first["solved"] is None:
                row["termination"] = first["ungraded"]
        elif result.program is not None:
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


def grade_fit(program, task) -> dict:
    """One collected fit. A grade that times out or raises is ungraded (None),
    with the reason; it does not stop the other fits being graded."""
    print("grading fit", task.behaviour, file=sys.stderr, flush=True)
    run_body.cache_clear()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(GRADE_SECONDS)
    try:
        score = grade(program, task, empty_is_identity=True)
    except TimeoutError:
        return {"ops": len(program), "shown": None, "solved": None,
                "ungraded": "grade_timeout"}  # fmt: skip
    except Exception as error:  # e.g. RecursionError from a deeply nested value
        return {"ops": len(program), "shown": None, "solved": None,
                "ungraded": f"error: {error!r}"}  # fmt: skip
    finally:
        signal.alarm(0)
    return {"ops": len(program), "shown": score.shown, "solved": score.solved}


def choose_fits(task, fits) -> dict:
    """Grade every fit; the readings of the first, the shortest and any fit."""
    scores = [grade_fit(program, task) for program in fits]
    shortest = min(range(len(scores)), key=lambda i: (scores[i]["ops"], i))
    solved = [s["solved"] for s in scores]
    oracle = True if True in solved else None if None in solved else False
    return {
        "fit_scores": scores,
        "shortest_index": shortest,
        "solved_first": scores[0]["solved"],
        "solved_shortest": scores[shortest]["solved"],
        "solved_oracle": oracle,
    }


CHOOSERS = ("first", "shortest", "oracle")


def summarize_fits(rows: list[dict]) -> dict:
    """Per chooser: solves, wrong fits (a chosen fit that fails held-out) and
    rows it could not grade; tasks with several fits; shortest against first."""
    out = {}
    fitted = [r for r in rows if r.get("fit_scores")]
    for name in CHOOSERS:
        key = f"solved_{name}"
        graded = [r for r in fitted if r[key] is not None]
        out[name] = {
            "solved": sum(r[key] for r in graded),
            "wrong_fits": sum(not r[key] for r in graded),
            "ungraded": len(fitted) - len(graded),
        }
    # Paired over the fitted tasks where both choosers were graded.
    for a, b in (("shortest", "first"), ("oracle", "shortest")):
        x, y = f"solved_{a}", f"solved_{b}"
        both = [r for r in fitted if r[x] is not None and r[y] is not None]
        out[f"{a}_vs_{b}"] = {
            "gains": sum(r[x] and not r[y] for r in both),
            "losses": sum(r[y] and not r[x] for r in both),
            "unpaired": len(fitted) - len(both),
        }
    out["tasks_with_fits"] = sum(bool(r.get("fits")) for r in rows)
    out["tasks_with_several_fits"] = sum(len(r.get("fits") or ()) > 1 for r in rows)
    out["fit_stops"] = Counter(r.get("fit_stop") for r in rows if r.get("fits"))
    return out


# The frozen first-fit tuning cells (hypotheses/learned-library-words.md).
FROZEN_FIRST = {("learned", 250000): 85, ("learned", 1000000): 95,
                ("authored", 250000): 90, ("authored", 1000000): 104}  # fmt: skip


def threshold(net: int, unpaired: int, label) -> str:
    """``label(net)``, or inconclusive if the unpaired tasks could change it."""
    low, high = label(net - unpaired), label(net + unpaired)
    return low if low == high else "inconclusive"


def paired(pair: dict) -> tuple[int, int]:
    return pair["gains"] - pair["losses"], pair["unpaired"]


# Settings of the registered cells; the config records every value as text.
REGISTERED = {"fits": "8", "slice": "tune", "seed": "0"}
REGISTERED_WIDTH = {"learned": "4096", "authored": "1024"}
# Digests and word counts of the frozen tuning cells' inputs: the traced train
# payload, arm2-r3-words.json and the authored macro library.
REGISTERED_PAYLOAD = "f605bfc097642ef92f9ea827964fd2a6a9716bb6ed51f62e84f6e7268384f00c"
REGISTERED_WORDS = {
    "learned": ("words_sha256", 64,
                "ffbfeef158b91f7723f9f3fcc40b0f18c4bcb0f71df2e5aab75eeec773fd0d84"),
    "authored": ("macros_sha256", 133,
                 "808776d4b149f9186ed7d09b464e1f5b0fcb537c8ba8a7d8b8d7e11dcc6020da"),
}  # fmt: skip


def fits_read(args) -> None:
    """Apply the registered rules 0-3 to the shortest-fit summaries.

    Settings that differ from the registered cells are reported as caveats; a
    library and budget given twice is not read, the other cells still are.
    """
    found = defaultdict(list)
    for path in args.files:
        meta = json.loads(path.read_text())
        lib = "authored" if meta["words_spec"] == "authored" else "learned"
        config = meta["config"]
        digest, count, words_sha = REGISTERED_WORDS[lib]
        named = re.search(r"-b(\d+)(?:-|$)", path.stem)  # the budget in the file name
        checks = {k: (config.get(k), v) for k, v in REGISTERED.items()} | {
            "width": (config.get("width"), REGISTERED_WIDTH[lib]),
            "words": (len(meta.get("library", BASE)) - len(BASE), count),
            digest: (meta.get(digest), words_sha),
            "payload_sha256": (meta.get("payload_sha256"), REGISTERED_PAYLOAD),
            "name's budget": (named and named[1], named and config["attempts"]),
        }
        differ = [f"{k} {str(a)[:12]} not {str(b)[:12]}"
                  for k, (a, b) in checks.items() if a != b]  # fmt: skip
        if differ:
            print(f"CAVEAT: {path}: {', '.join(differ)}")
        found[lib, int(config["attempts"])].append((path, meta["summary"]["fits"]))
    cells = {}
    for (lib, budget), given in found.items():
        if (lib, budget) not in FROZEN_FIRST:
            print(f"CAVEAT: {lib} at {budget} is not a registered cell; not read")
        elif len(given) > 1:
            names = ", ".join(str(p) for p, _ in given)
            print(f"CAVEAT: {lib} at {budget} given {len(given)} times ({names});"
                  " that cell is not read")  # fmt: skip
        else:
            cells[lib, budget] = given[0]
    for lib in ("learned", "authored"):
        low, high = (lib, 250000), (lib, 1000000)

        def at(b):
            return f"{b[1] // 1000}k [{cells[b][0]}]"

        passed = []
        checks = []
        for b in (low, high):
            if b not in cells:
                checks.append(f"{b[1] // 1000}k missing")
                continue
            first = cells[b][1]["first"]["solved"]
            ok = first == FROZEN_FIRST[b]
            passed += [b] if ok else []
            verdict = "reproduced" if ok else "differs, not read"
            checks.append(f"{at(b)} {first} against {FROZEN_FIRST[b]}: {verdict}")
        print(f"READING: rule 0, {lib}: {'; '.join(checks)}")
        if len(passed) < 2:
            for rule in (1, 2):
                print(f"READING: rule {rule}, {lib}: not read, needs both cells")
        else:
            nets = [paired(cells[b][1]["shortest_vs_first"]) for b in passed]
            ends = {
                "helps" if min(v) >= 6 else "hurts" if min(v) <= -3 else "no effect"
                for v in ([n - u for n, u in nets], [n + u for n, u in nets])
            }
            reading = ends.pop() if len(ends) == 1 else "inconclusive"
            shown = ", ".join(
                f"{at(b)} {n:+d} ({u} unpaired)"
                for b, (n, u) in zip(passed, nets, strict=True)
            )
            print(f"READING: rule 1, {lib}: shortest - first {shown}: {reading}")
            # Rule 2: shortest at 250k against first at 1M, paired by task.
            rows = []
            for b in (low, high):
                lines = rows_of(cells[b][0]).read_text().splitlines()
                rows.append(
                    {r["behaviour"]: r for r in map(json.loads, filter(None, lines))}
                )
            tasks = rows[0].keys() | rows[1].keys()
            both = [
                (rows[0][t].get("solved_shortest", rows[0][t]["solved"]),
                 rows[1][t]["solved"])
                for t in tasks if t in rows[0] and t in rows[1]
            ]  # fmt: skip
            both = [(a, b) for a, b in both if a is not None and b is not None]
            gains = sum(a and not b for a, b in both)
            losses = sum(b and not a for a, b in both)
            unpaired = len(tasks) - len(both)
            reading = threshold(
                gains - losses,
                unpaired,
                lambda n: (
                    "worth a budget step" if n >= 0 else "not worth a budget step"
                ),
            )
            print(
                f"READING: rule 2, {lib}: shortest at {at(low)} against first at"
                f" {at(high)}: {gains} gains, {losses} losses, {unpaired} unpaired:"
                f" {reading}"
            )
        verdicts = []
        for b in passed:  # rule 3 is per cell
            n, u = paired(cells[b][1]["oracle_vs_shortest"])
            room = threshold(n, u, lambda x: "chooser room" if x >= 6 else "no room")
            verdicts.append(f"{at(b)} {n:+d} ({u} unpaired) {room}")
        shown = "; ".join(verdicts) or "not read, no cell passed rule 0"
        print(f"READING: rule 3, {lib}: oracle - shortest {shown}")


def summarize(rows: list[dict], fits: int = 1) -> dict:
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
    } | ({"fits": summarize_fits(rows)} if fits > 1 else {})


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def companions(out: Path) -> dict[str, Path]:
    """The files one output owns, all named from one stem (``out`` less ``.json``)."""
    stem = out.name.removesuffix(".json")
    return {
        "summary": out,
        "rows": out.with_name(f"{stem}.rows.jsonl"),
        "partial": out.with_name(f"{stem}.rows.jsonl.partial"),
        "tmp": out.with_name(f"{stem}.json.tmp"),
    }


def rows_of(summary: Path) -> Path:
    return companions(summary)["rows"]


def fresh(out: Path) -> Path:
    """``out``, or one timestamped stem beside it if any file it owns exists."""
    if any(p.exists() for p in companions(out).values()):
        stem, json_ = out.name.removesuffix(".json"), out.name.endswith(".json")
        out = out.with_name(f"{stem}.{stamp()}{'.json' if json_ else ''}")
    return out


def solve(args) -> Path:
    global TASKS, LIBRARY, ARGS
    if args.attempts is not None and args.attempts <= 0:
        raise SystemExit("--attempts must be positive; omit it for no work budget")
    if not 1 <= getattr(args, "fits", 1) <= beam.MAX_FITS:
        raise SystemExit(f"--fits must be 1 to {beam.MAX_FITS}")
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
    out = fresh(Path(args.out))
    files = companions(out)
    # Rows go to a partial file and the summary appears last, atomically.
    partial = files["partial"]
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
    summary = summarize(rows, getattr(args, "fits", 1))
    tmp = files["tmp"]
    tmp.write_text(json.dumps({**meta, "summary": summary}, indent=1) + "\n")
    partial.replace(files["rows"])
    tmp.replace(out)
    print(
        f"wrote {out}: {summary['solved']}/{summary['tasks']} solved"
        f" ({len(summary['not_run'])} ungraded) in {meta['wall_seconds']:.0f} s"
    )
    if "fits" in summary:
        fits = summary["fits"]
        cells = [
            f"{c} {fits[c]['solved']} ({fits[c]['wrong_fits']} wrong)" for c in CHOOSERS
        ]
        print(
            f"fits: {', '.join(cells)}; {fits['tasks_with_several_fits']} of"
            f" {fits['tasks_with_fits']} fitted tasks have several fits"
        )
    return out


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


def mine_command(args) -> Path:
    """Mine the sources in the order given (an earlier source wins length ties)."""
    programs = corpus(args.sources, args.train)
    chosen = mine(programs)
    meta = provenance(sys.argv) | {
        "sources": [[str(p), sha256(p)] for p in args.sources],
        "train_sha256": sha256(args.train),
        "corpus_tasks": len(programs),
        "corpus_families": len({parent(n) for n in programs}),
        "corpus_ops": sum(map(len, programs.values())),
    }
    out = fresh(Path(args.out))
    tmp = companions(out)["tmp"]
    tmp.write_text(json.dumps({**meta, "words": chosen}, indent=1) + "\n")
    tmp.replace(out)
    print(f"wrote {out}: {len(programs)} programs -> {len(chosen)} words")
    return out


GRID = (8, 16, 32, 64, 128)
WIDTHS = (256, 1024, 4096)


def cell_record(path: Path) -> dict:
    """A solve's files with their digests, and its rate over its graded tasks."""
    summary = json.loads(path.read_text())["summary"]
    rows = rows_of(path)
    solved, tasks = summary["solved"], summary["tasks"]
    return {
        "summary": str(path),
        "summary_sha256": sha256(path),
        "rows": str(rows),
        "rows_sha256": sha256(rows),
        "solved": solved,
        "tasks": tasks,
        "rate": 100 * solved / tasks if tasks else None,
    }


def comparable(cells: list[dict]) -> str | None:
    """None when every cell graded the same nonempty task set, else a status.

    Cells grading different tasks are not ranked: never seen in 121 saved runs.
    Tasks are identified by ``behaviour``, counted with repeats (the traced
    payloads have none; rows carry no other task identifier).
    """
    sets = set()
    for cell in cells:
        lines = Path(cell["rows"]).read_text().splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        sets.add(tuple(sorted(r["behaviour"] for r in rows if r["solved"] is not None)))
    if len(sets) > 1:
        return "inconclusive: cells graded different task sets"
    return None if next(iter(sets)) else "inconclusive: no task graded"


def run_cell(name: str, words_spec: str, n, width: int, slice_: str, args) -> Path:
    """One solve into the run directory; returns the path it wrote."""
    cell = argparse.Namespace(**{**vars(args), "out": str(args.dir / name)})
    cell.words, cell.n, cell.width, cell.slice = words_spec, n, width, slice_
    return solve(cell)


def choose(words_path: Path, prefix: str, args, earlier: list[dict]) -> dict:
    """Word count N and width with the best tuning-slice rate, ties to smaller.

    Ranks only when these cells and the ``earlier`` ones graded the same tasks;
    ``status`` says "chosen" or why nothing was.
    """
    result = {"words_file": [str(words_path), sha256(words_path)], "cells": []}
    mined = len(json.loads(words_path.read_text())["words"])
    if not mined:
        print(f"{prefix}: no fragment is shared by two families", flush=True)
        return result | {"status": "stopped: no words mined"}
    grid = sorted({(min(n, mined), w) for n in GRID for w in WIDTHS})
    for n, w in grid:
        name = f"{prefix}-tune-n{n}-w{w}.json"
        path = run_cell(name, str(words_path), n, w, "tune", args)
        result["cells"].append({"n": n, "width": w, **cell_record(path)})
    status = comparable(result["cells"] + earlier)
    if status:
        print(f"{prefix}: {status}; nothing ranked", flush=True)
        return result | {"status": status}
    best = max(result["cells"], key=lambda c: (c["rate"], -c["n"], -c["width"]))
    rates = {(c["n"], c["width"]): c["rate"] for c in result["cells"]}
    print(
        f"{prefix}: tuning rates {rates}; chose {best['n']}, {best['width']}",
        flush=True,
    )
    return result | {"status": "chosen", "chosen": best}


def mine_to(sources: list[Path], name: str, args) -> Path:
    out = str(args.dir / name)
    return mine_command(
        argparse.Namespace(sources=sources, out=out, train=args.payload)
    )


def write_final(name: str, value: dict, args) -> None:
    meta = provenance(sys.argv) | {
        "payload": str(args.payload),
        "payload_sha256": sha256(args.payload),
        "seed": args.seed,
        "config": {k: str(v) for k, v in vars(args).items() if k != "func"},
    }
    out = fresh(args.dir / name)
    out.write_text(json.dumps(meta | value, indent=1) + "\n")
    print(f"wrote {out}", flush=True)


def rounds(args) -> None:
    """Arm 2 (or, with --witnesses, the one-round arm 4) on train only.

    The final JSON's ``status`` says how the rounds ended. ``final`` is the
    chosen round when they stopped by the rule; when they ended inconclusive it
    is None and ``last_measured`` holds the best round measured before that.
    """
    if not args.witnesses and args.base_width is None:
        raise SystemExit("rounds needs --base-width (round 0's width) or --witnesses")
    tag = args.tag or stamp()[:15]
    if args.witnesses:
        words_path = mine_to([args.witnesses], f"arm4-{tag}-words.json", args)
        result = choose(words_path, f"arm4-{tag}", args, [])
        final = result.get("chosen")
        if result["status"] == "stopped: no words mined":
            final = {"words": None, "n": 0}
        value = {"status": result["status"], "round": result, "final": final}
        write_final(f"arm4-{tag}-final.json", value, args)
        return
    prefix, w0 = f"arm2-{tag}", args.base_width
    baseline = run_cell(f"{prefix}-r0-tune-w{w0}.json", "none", None, w0, "tune", args)
    zero = {"n": 0, "width": w0, **cell_record(baseline)}
    status = "inconclusive: round 0 graded no tuning task"
    first = "chosen" if zero["tasks"] else status
    history = [{"round": 0, "words_file": None, "status": first, "chosen": zero}]
    mined, sources = [], []
    if zero["tasks"]:
        status = "stopped: four rounds"
        out = run_cell(f"{prefix}-r0-mine.json", "none", None, w0, "mine", args)
        mined.append({"round": 0, **cell_record(out)})
        sources.append(rows_of(out))
    for k in range(1, 5 if mined else 1):
        words_path = mine_to(sources, f"{prefix}-r{k}-words.json", args)
        earlier = [h["chosen"] for h in history]
        result = choose(words_path, f"{prefix}-r{k}", args, earlier)
        history.append({"round": k, **result})
        if result["status"] != "chosen":
            status = result["status"]
            break
        chosen = result["chosen"]
        if chosen["rate"] < max(c["rate"] for c in earlier) + 1:
            status = "stopped: gain under one point"
            break
        n, w = chosen["n"], chosen["width"]
        out = run_cell(f"{prefix}-r{k}-mine.json", str(words_path), n, w, "mine", args)
        mined.append({"round": k, **cell_record(out)})
        sources.append(rows_of(out))
    # Every chosen round graded the baseline's task set, so their rates compare.
    measured = [h for h in history if h["status"] == "chosen"] if zero["tasks"] else []
    best = max(measured, key=lambda h: (h["chosen"]["rate"], -h["round"]), default=None)
    done = status.startswith("stopped")
    value = {
        "status": status,
        "history": history,
        "mine_cells": mined,
        "final": best if done else None,
        "last_measured": None if done else best,
    }
    write_final(f"{prefix}-final.json", value, args)
    print(status, flush=True)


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
            cells = [summary["by_band"][name] for name, _, _ in BANDS]
            rates = [pct(c["solved"], c["tasks"]) for c in cells]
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
            bands = [r["summary"]["by_band"][name]["tasks"] for name, _, _ in BANDS]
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
    run.add_argument(
        "--fits", type=int, default=1, help="collect up to this many distinct fits"
    )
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
    loop.add_argument("--tag", help="names this run's files; default: start time")
    loop.add_argument("--seconds", type=float, required=True)
    loop.add_argument("--seed", type=int, default=0)
    loop.add_argument("--attempts", type=int)
    loop.set_defaults(func=rounds)
    out = modes.add_parser("report")
    out.add_argument("out")
    out.add_argument("arms", nargs="+")
    out.add_argument("--title", default="")
    out.set_defaults(func=report)
    read = modes.add_parser("fits-read")
    read.add_argument("files", type=Path, nargs="+")
    read.set_defaults(func=fits_read)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
