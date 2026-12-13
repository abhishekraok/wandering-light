"""Stack-native oracle waypoints: cut known stack programs, search the pieces.

Run from the repo root as ``python -m experiments.learned_words.waypoints``:

    plan WITNESSES OUT.json         eligibility only, no search
    solve WITNESSES PAYLOAD OUT.json --library NAME=WORDS:WIDTH...

See "Follow-up: stack-native waypoints" in hypotheses/oracle-waypoints.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

from wandering_light.stack_machine import Config, format_stack, parse_stack, run_body
from wandering_light.stack_pbe import BASIS, load, run_program
from wandering_light.stack_pbe_eval import grade

from . import beam
from .run import GRADE_SECONDS, band, provenance, sha256, words

ARMS = [("oracle", k) for k in (1, 2, 3, 4, "L")]
ARMS += [("control", k) for k in (2, 3, 4, "L")]  # control k=1 is oracle k=1
OPS_BANDS = ((1, 10), (11, 20), (21, 40), (41, 80), (81, 10**9))
MIN_WIDTH = 64
WIDTH_RULES = {
    "scaled": f"stage width = max({MIN_WIDTH}, width // stages): budget and width "
    "both divide by the stage count, so each stage reaches the direct search's depth",
    "fixed": "stage width = width",
}


def cut_points(program) -> list[int]:
    """Positions between tokens where no quotation is open."""
    depth, cuts = 0, []
    for i, token in enumerate(program[:-1]):
        depth += (token == "[") - (token == "]")
        if depth == 0:
            cuts.append(i + 1)
    return cuts


def split_even(program, k: int) -> list[tuple] | None:
    """k pieces with the least sum of squared lengths; None if too few cuts."""
    ends = [*cut_points(program), len(program)]
    if len(ends) < k:
        return None
    layers = [{0: (0, None)}]  # end position -> (cost, start of this piece)
    for _ in range(k):
        layer = {}
        for start, (cost, _) in layers[-1].items():
            for end in ends:
                c = cost + (end - start) ** 2
                if end > start and (end not in layer or c < layer[end][0]):
                    layer[end] = (c, start)
        layers.append(layer)
    bounds = [len(program)]
    for layer in reversed(layers[1:]):
        bounds.append(layer[bounds[-1]][1])
    return [tuple(program[a:b]) for a, b in pairwise(reversed(bounds))]


def split_max(program, limit: int) -> list[tuple]:
    """Fewest pieces of at most ``limit`` ops; a longer quotation stays whole."""
    ends = [*cut_points(program), len(program)]
    bounds = [0]
    while bounds[-1] < len(program):
        start = bounds[-1]
        within = [e for e in ends if start < e <= start + limit]
        bounds.append(within[-1] if within else next(e for e in ends if e > start))
    return [tuple(program[a:b]) for a, b in pairwise(bounds)]


def pieces_for(program, k, limit: int) -> list[tuple] | None:
    return split_max(program, limit) if k == "L" else split_even(program, k)


@contextmanager
def limit_seconds(seconds: int = GRADE_SECONDS):
    """Python-side runs only: SIGALRM cannot interrupt the native search."""

    def expire(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def run_stack(program, text: str) -> tuple:
    outcome = run_program(program, parse_stack(text, basis=BASIS))
    if isinstance(outcome, str):
        raise RuntimeError(outcome)
    return outcome[0]


def waypoints(pieces, inputs) -> list[tuple[list[str], int]]:
    """The shown stacks before piece 1 and after each piece, and their height."""
    texts = list(inputs)
    points = [(texts, max(len(parse_stack(t, basis=BASIS)) for t in texts))]
    for piece in pieces:
        stacks = [run_stack(piece, text) for text in texts]
        texts = [format_stack(Config(stack)) for stack in stacks]
        points.append((texts, max(map(len, stacks))))
    return points


def evaluate(task, witness, library, base_width, arm, k, settings) -> dict:
    """One task, library and arm: search the stages, compose, grade.

    ``settings``: ``budget`` (attempts, all stages), ``max_piece``, ``width_rule``.
    """
    pieces = pieces_for(witness, k, settings.max_piece)
    row = {"behaviour": task.behaviour, "band": band(task), "arm": arm, "k": k}
    row |= {"witness_ops": len(witness), "eligible": pieces is not None}
    row |= {"solved": None, "outcome": "not_eligible", "stages": []}
    if pieces is None and arm == "oracle":
        return row
    stages = len(pieces) if pieces else k
    width = base_width
    if settings.width_rule == "scaled":
        width = max(MIN_WIDTH, base_width // stages)
    each = settings.budget // stages
    row |= {"n_stages": stages, "width": width, "stage_budget": each}

    def search(given, wanted):
        return beam.search(
            given, wanted, library, seed=0, width=width, seconds=120, attempts=each
        )

    try:
        program = None
        if arm == "oracle":
            with limit_seconds():
                points = waypoints(pieces, task.inputs)
            found = []
            for piece, (given, _), (wanted, height) in zip(
                pieces, points[:-1], points[1:], strict=True
            ):
                result = search(given, wanted)
                found.append(result.program)
                row["stages"].append(
                    {"ops": len(piece), "height": height, "attempts": result.attempts}
                    | {"found": result.program is not None}
                    | {"termination": result.termination}
                )
            row["missing"] = [i for i, p in enumerate(found) if p is None]
            if not row["missing"]:
                program = tuple(t for p in found for t in p)
        else:
            given, prefix = list(task.inputs), ()
            for stage in range(stages):
                result = search(given, task.outputs)
                partial = result.partial or ()
                row["stages"].append(
                    {"found": result.program is not None, "partial_ops": len(partial)}
                    | {"termination": result.termination, "attempts": result.attempts}
                )
                if result.program is not None:
                    program = prefix + result.program
                    break
                if stage + 1 == stages:
                    break
                prefix += partial
                with limit_seconds():
                    given = [format_stack(Config(run_stack(partial, g))) for g in given]
        row["program"] = program
        if program is None:
            row |= {"solved": False, "outcome": "not_found"}
            return row
        print("grading", task.behaviour, arm, k, file=sys.stderr, flush=True)
        run_body.cache_clear()
        with limit_seconds():
            score = grade(program, task, empty_is_identity=True)
        outcome = "solved" if score.solved else "held_out_fail"
        row["outcome"] = outcome if score.shown else "shown_fail"
        row["solved"] = score.solved
    except TimeoutError:
        row["outcome"] = "timeout"
    except Exception as error:  # one task must not lose the run
        row["outcome"] = f"error: {error!r}"
    return row


def ops_band(ops: int) -> str:
    lo, hi = next((lo, hi) for lo, hi in OPS_BANDS if lo <= ops <= hi)
    return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"


def eligibility(pairs, limit: int) -> dict:
    """Witnesses that can be cut into k pieces, by trace-step band."""
    table = defaultdict(Counter)
    for task, witness in pairs:
        ends = [0, *cut_points(witness), len(witness)]
        largest = max(b - a for a, b in pairwise(ends))
        for name in (band(task), "all"):
            cell = table[name]
            cell["witnesses"] += 1
            for k in (2, 3, 4):
                cell[f"k={k}"] += len(ends) - 1 >= k
            cell["one segment is over half the ops"] += 2 * largest > len(witness)
            cell[f"L pieces={min(len(split_max(witness, limit)), 9)}"] += 1
    return {name: dict(sorted(cell.items())) for name, cell in table.items()}


def summarize(rows: list[dict]) -> dict:
    """Solve rates per library, arm and k; piece find rates; chain breaks."""
    rates = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # solved, graded
    outcomes, pieces = defaultdict(Counter), defaultdict(lambda: [0, 0])
    matched = {r["behaviour"] for r in rows if r["k"] == 4 and r["eligible"]}
    for r in rows:
        key = f"{r['library']} {r['arm']} k={r['k']}"
        outcomes[key][r["outcome"]] += 1
        if r["arm"] == "oracle" and r["outcome"] == "not_found":
            missing, last = r["missing"], len(r["stages"]) - 1
            where = "several" if len(missing) > 1 else "only last"
            if len(missing) == 1 and missing[0] != last:
                where = "only first" if missing == [0] else "one middle"
            outcomes[key]["missing: " + where] += 1
        if r["solved"] is None:
            continue
        groups = ["all", "band " + r["band"], "ops " + ops_band(r["witness_ops"])]
        groups += ["matched k=4"] if r["behaviour"] in matched else []
        for group in groups:
            rates[key][group][0] += r["solved"]
            rates[key][group][1] += 1
        for s in r["stages"] if r["arm"] == "oracle" else ():
            height = "height 1" if s["height"] == 1 else "height 2+"
            cell = pieces[f"{r['library']} {height} ops {min(s['ops'], 16)}"]
            cell[0] += s["found"]
            cell[1] += 1
    return {
        "rates": rates,
        "outcomes": outcomes,
        "pieces": dict(sorted(pieces.items())),
    }


# Fork workers read this, filled in the parent before the pool starts.
STATE: dict = {"units": [], "libraries": {}, "args": None}


def run_unit(index: int) -> dict:
    task, witness, name, arm, k = STATE["units"][index]
    library, width = STATE["libraries"][name]
    return {"library": name} | evaluate(
        task, witness, library, width, arm, k, STATE["args"]
    )


def pairs_from(args, meta: dict) -> list:
    """Witness programs joined to payload tasks by behaviour; mismatches noted."""
    payload = {t.behaviour: t for t in load(args.payload)} if args.payload else {}
    pairs, meta["caveats"] = [], []
    for w in load(args.witnesses)[: args.limit]:
        task = payload.get(w.behaviour, w)
        if task.held_out_inputs != w.held_out_inputs or task.inputs != w.inputs:
            meta["caveats"].append(f"{w.behaviour}: examples differ from payload")
        pairs.append((task, tuple(w.program)))
    return pairs


def solve(args) -> None:
    meta = provenance(sys.argv) | {"witnesses_sha256": sha256(args.witnesses)}
    meta["payload_sha256"] = sha256(args.payload)
    pairs = pairs_from(args, meta)
    beam.build()
    meta["libraries"] = {}
    for spec in args.library:
        name, rest = spec.split("=", 1)
        words_spec, width = rest.rsplit(":", 1)
        listed = words(words_spec, args.n)
        STATE["libraries"][name] = (beam.Library(listed), int(width))
        digest = (
            None if words_spec in ("none", "authored") else sha256(Path(words_spec))
        )
        meta["libraries"][name] = {"spec": words_spec, "sha256": digest}
        meta["libraries"][name] |= {"width": int(width), "words": listed}
    names = list(STATE["libraries"])
    STATE["units"] = [(t, w, n, a, k) for t, w in pairs for n in names for a, k in ARMS]
    STATE["args"] = args
    meta |= {
        "config": {k: str(v) for k, v in vars(args).items() if k != "func"},
        "eligibility": eligibility(pairs, args.max_piece),
        "width_rule": WIDTH_RULES[args.width_rule],
        "scorer": "one-item goal: unchanged; several items: value distance by "
        "position from the top, plus 32 per missing or extra item",
    }
    out = Path(args.out)
    partial = out.with_suffix(".rows.jsonl.partial")
    start, rows = time.monotonic(), []
    with (
        partial.open("w") as handle,
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for row in pool.map(run_unit, range(len(STATE["units"])), chunksize=4):
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    meta |= {"wall_seconds": time.monotonic() - start}
    partial.replace(out.with_suffix(".rows.jsonl"))
    summary = summarize(rows)
    out.write_text(json.dumps({**meta, "summary": summary}, indent=1) + "\n")
    for key, groups in summary["rates"].items():
        cells = " ".join(f"{g}={s}/{n}" for g, (s, n) in sorted(groups.items()))
        print(f"{key:>24}: {cells}")
    print(
        f"{out}: {len(rows)} rows, {len(pairs)} tasks in {meta['wall_seconds']:.0f} s"
    )


def plan(args) -> None:
    table = eligibility(pairs_from(args, {}), args.max_piece)
    args.out.write_text(json.dumps(table, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(required=True)
    count = modes.add_parser("plan")
    count.add_argument("witnesses", type=Path)
    count.add_argument("out", type=Path)
    count.set_defaults(func=plan, payload=None)
    run = modes.add_parser("solve")
    run.add_argument("witnesses", type=Path)
    run.add_argument("payload", type=Path)
    run.add_argument("out")
    run.add_argument(
        "--library",
        action="append",
        required=True,
        help="NAME=WORDS:WIDTH, WORDS as in run.py's --words",
    )
    run.add_argument("--n", type=int, help="first N words of a words file")
    run.add_argument("--budget", type=int, default=250_000, help="attempts per arm")
    run.add_argument("--width-rule", choices=("scaled", "fixed"), default="scaled")
    run.add_argument("--workers", type=int, default=8)
    run.set_defaults(func=solve)
    for mode in (count, run):
        mode.add_argument("--max-piece", type=int, default=6, help="L, in base ops")
        mode.add_argument("--limit", type=int, help="first N witnesses (smoke runs)")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
