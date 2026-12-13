"""Stack-native oracle waypoints: cut known stack programs, search the pieces.

Run from the repo root as ``python -m experiments.learned_words.waypoints``:

    plan WITNESSES OUT.json         eligibility only, no search
    solve WITNESSES PAYLOAD OUT.json --library NAME=WORDS:WIDTH...

See "Follow-up: stack-native waypoints" in hypotheses/oracle-waypoints.md.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

from wandering_light.stack_machine import (
    Config,
    MachineError,
    format_stack,
    parse_stack,
    run_body,
)
from wandering_light.stack_pbe import BASIS, load, run_program
from wandering_light.stack_pbe_eval import grade

from . import beam
from .run import GRADE_SECONDS, band, companions, fresh, provenance, sha256, words

ARMS = [("oracle", k) for k in (1, 2, 3, 4, "L")]
ARMS += [("control", k) for k in (2, 3, 4, "L")]  # control k=1 is oracle k=1
OPS_BANDS = ((1, 10), (11, 20), (21, 40), (41, 80), (81, 10**9))
MIN_WIDTH = 64
# Stage searches that ran to their end. Any other termination (timeout,
# arena, unsupported, error, or one added later) leaves the arm ungraded.
COMPLETE = ("found", "budget", "exhausted")
HEIGHTS = {0: "height 0", 1: "height 1"}  # anything taller is "height 2+"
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


def height(texts) -> int:
    return max(len(parse_stack(text, basis=BASIS)) for text in texts)


def waypoints(pieces, inputs) -> list[tuple[list[str], int]]:
    """The shown stacks before piece 1 and after each piece, and their height."""
    texts = list(inputs)
    points = [(texts, height(texts))]
    for piece in pieces:
        stacks = [run_stack(piece, text) for text in texts]
        texts = [format_stack(Config(stack)) for stack in stacks]
        points.append((texts, max(map(len, stacks))))
    return points


def continue_from(partials, given) -> tuple[int | None, tuple, list[str]]:
    """The best-ranked partial program that runs on every shown stack and
    leaves stacks the next search can read.

    The beam ranks on four probe examples; a fifth or sixth can refuse the
    program or grow a stack past the engine's input limits. With no partial
    that passes, the next stage starts from the same stacks.
    """
    for rank, partial in enumerate(partials):
        try:
            with limit_seconds():
                stacks = [run_stack(partial, text) for text in given]
        except (RuntimeError, TimeoutError, MachineError, RecursionError):
            continue
        if not beam.within_limits(stacks):  # bounded: rejects before formatting
            continue
        texts = [format_stack(Config(stack)) for stack in stacks]
        if beam.readable(texts):
            return rank, partial, texts
    return None, (), list(given)


def stage_row(result, **extra) -> dict:
    return extra | {
        "found": result.program is not None,
        "termination": result.termination,
        "attempts": result.attempts,
    }


def evaluate(task, witness, library, base_width, arm, k, settings) -> dict:
    """One task, library and arm: search the stages, compose, grade.

    ``settings``: ``budget`` (attempts, all stages), ``max_piece``, ``width_rule``.
    A stage the engine stopped early (timeout or error) did not spend its
    budget, so its arm is left ungraded (``solved`` None), not counted a miss.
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
    seed = settings.seed
    row |= {"n_stages": stages, "width": width, "stage_budget": each, "seed": seed}

    def search(given, wanted, partials=False):
        found = beam.search_partials if partials else beam.search
        return found(
            given, wanted, library, seed=seed, width=width, seconds=120, attempts=each
        )

    try:
        program = None
        if arm == "oracle":
            # The task's own inputs and outputs bound the chain: with one piece
            # this is the direct search, with nothing replayed first.
            points = [(list(task.inputs), 0), (list(task.outputs), 0)]
            if stages > 1:
                with limit_seconds():
                    points = waypoints(pieces, task.inputs)
                reached = [parse_stack(t, basis=BASIS) for t in points[-1][0]]
                wanted = [parse_stack(t, basis=BASIS) for t in task.outputs]
                row["witness_reaches_outputs"] = reached == wanted
            points[-1] = (list(task.outputs), height(task.outputs))
            found = []
            for piece, (given, _), (wanted, high) in zip(
                pieces, points[:-1], points[1:], strict=True
            ):
                result = search(given, wanted)
                found.append(result.program)
                row["stages"].append(stage_row(result, ops=len(piece), height=high))
            row["missing"] = [i for i, p in enumerate(found) if p is None]
            if not row["missing"]:
                program = tuple(t for p in found for t in p)
        else:
            given, prefix = list(task.inputs), ()
            for stage in range(stages):
                last = stage + 1 == stages  # only a stage with a successor asks
                result, partials = (
                    (search(given, task.outputs), ())
                    if last
                    else search(given, task.outputs, partials=True)
                )
                row["stages"].append(stage_row(result))
                if result.program is not None:
                    program = prefix + result.program
                    break
                if last or result.termination not in COMPLETE:
                    break
                rank, partial, given = continue_from(partials, given)
                row["stages"][-1] |= {"partial_rank": rank, "partial_ops": len(partial)}
                prefix += partial
        row["program"] = program
        stopped = [
            s["termination"] for s in row["stages"] if s["termination"] not in COMPLETE
        ]
        if stopped:
            row["outcome"] = f"incomplete: {stopped[0]}"
            return row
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


def sign_test(gains: int, losses: int) -> float:
    """Two-sided exact sign test on the discordant pairs."""
    n = gains + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def height_ratio(groups: dict) -> dict:
    """Find rate of pieces whose goal stack has 2+ items over that of 1-item
    pieces, within groups of equal stage budget, stage width and piece length
    (the registered reading), weighted by group size; and pooled over groups.

    Only groups with pieces of both kinds enter the within-group ratio. Pieces
    whose goal is an empty stack (height 0) are in neither class; their count
    is reported apart.
    """
    both = [g for g in groups.values() if g["height 1"][1] and g["height 2+"][1]]
    weights = [g["height 1"][1] + g["height 2+"][1] for g in both]

    def weighted(kind: str) -> float:
        return sum(
            w * g[kind][0] / g[kind][1] for w, g in zip(weights, both, strict=True)
        )

    def pooled(kind: str) -> float | None:
        found = sum(g[kind][0] for g in groups.values())
        total = sum(g[kind][1] for g in groups.values())
        return found / total if total else None

    one, many = pooled("height 1"), pooled("height 2+")
    return {
        "within_groups": weighted("height 2+") / weighted("height 1")
        if both and weighted("height 1")
        else None,
        "groups_with_both": len(both),
        "pieces_in_them": sum(weights),
        "pooled": many / one if one and many is not None else None,
        "height_0_pieces": sum(
            g["height 0"][1] for g in groups.values() if "height 0" in g
        ),
        "by_group": {
            f"budget {b} width {w} ops {o}": dict(g)
            for (b, w, o), g in sorted(groups.items())
        },
    }


def label(arm: str, k) -> str:
    return "direct" if k == 1 else f"{arm} k={k}"


def summarize(rows: list[dict]) -> dict:
    """Rates over eligible graded rows; paired comparisons on shared tasks.

    A rate counts only rows eligible at that k and graded. The matched set is,
    per library, the tasks eligible at k=4 and graded in every arm. A paired
    comparison uses the tasks eligible and graded in both arms and records how
    many tasks it dropped. Piece find rates count every completed stage search,
    whether or not the composed program could be graded.
    """
    cells = defaultdict(dict)  # library -> (arm label) -> behaviour -> row
    outcomes, pieces = defaultdict(Counter), defaultdict(lambda: [0, 0])
    # library -> (stage budget, width, piece ops) -> height class -> [found, n]
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        name = label(r["arm"], r["k"])
        cells[r["library"]].setdefault(name, {})[r["behaviour"]] = r
        outcomes[f"{r['library']} {name}"][r["outcome"]] += 1
        if r["arm"] == "oracle" and r["outcome"] == "not_found" and r.get("missing"):
            missing, last = r["missing"], len(r["stages"]) - 1
            where = "several" if len(missing) > 1 else "only last"
            if len(missing) == 1 and missing[0] != last:
                where = "only first" if missing == [0] else "one middle"
            outcomes[f"{r['library']} {name}"]["missing: " + where] += 1
        for s in r["stages"] if r["arm"] == "oracle" else ():
            if s["termination"] in COMPLETE:
                high = HEIGHTS.get(s["height"], "height 2+")
                # Display table: lengths capped at 16; the ratio: exact length.
                for cell in (
                    pieces[f"{r['library']} {high} ops {min(s['ops'], 16)}"],
                    grouped[r["library"]][r["stage_budget"], r["width"], s["ops"]][
                        high
                    ],
                ):
                    cell[0] += s["found"]
                    cell[1] += 1

    def usable(r) -> bool:
        return r["eligible"] and r["solved"] is not None

    rates = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # solved, graded
    paired, matched_sizes = {}, {}
    for library, arms in cells.items():
        tasks = set.intersection(*(set(by) for by in arms.values()))
        four = arms.get("oracle k=4", {})
        matched = {
            t for t in tasks
            if t in four and four[t]["eligible"]
            and all(usable(by[t]) for by in arms.values())
        }  # fmt: skip
        matched_sizes[library] = len(matched)
        for name, by in arms.items():
            for t, r in by.items():
                if not usable(r):
                    continue
                groups = [
                    "all",
                    "band " + r["band"],
                    "ops " + ops_band(r["witness_ops"]),
                ]
                groups += ["matched"] if t in matched else []
                for group in groups:
                    rates[f"{library} {name}"][group][0] += r["solved"]
                    rates[f"{library} {name}"][group][1] += 1
        for k in (2, 3, 4, "L"):
            for a, b in ((f"oracle k={k}", "direct"), (f"oracle k={k}", f"control k={k}"),
                         (f"control k={k}", "direct")):  # fmt: skip
                if a not in arms or b not in arms:
                    continue
                both = [t for t in tasks if usable(arms[a][t]) and usable(arms[b][t])]
                gains = sum(arms[a][t]["solved"] > arms[b][t]["solved"] for t in both)
                losses = sum(arms[a][t]["solved"] < arms[b][t]["solved"] for t in both)
                paired[f"{library} {a} vs {b}"] = {
                    "tasks": len(both),
                    "dropped": len(tasks) - len(both),
                    "a_solved": sum(arms[a][t]["solved"] for t in both),
                    "b_solved": sum(arms[b][t]["solved"] for t in both),
                    "gains": gains,
                    "losses": losses,
                    "sign_test_p": sign_test(gains, losses),
                }
    return {
        "rates": rates,
        "paired": paired,
        "height_ratio": {lib: height_ratio(groups) for lib, groups in grouped.items()},
        "matched_tasks": matched_sizes,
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
        if args.payload and w.behaviour not in payload:
            meta["caveats"].append(f"{w.behaviour}: not in payload; graded on its copy")
        if (task.inputs, task.held_out_inputs) != (w.inputs, w.held_out_inputs):
            meta["caveats"].append(f"{w.behaviour}: inputs differ from payload")
        if (task.outputs, task.held_out_outputs) != (w.outputs, w.held_out_outputs):
            meta["caveats"].append(f"{w.behaviour}: outputs differ from payload")
        pairs.append((task, tuple(w.program)))
    return pairs


def solve(args) -> None:
    if not 0 <= args.seed < 1 << 64:
        raise SystemExit("--seed must be an unsigned 64-bit integer")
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
    meta["beam_seed"] = args.seed  # the value evaluate() passes to the beam
    # As in run.py: never overwrite; rows and summary appear only when complete.
    out = fresh(Path(args.out))
    files = companions(out)
    partial = files["partial"]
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
    summary = summarize(rows)
    files["tmp"].write_text(json.dumps({**meta, "summary": summary}, indent=1) + "\n")
    partial.replace(files["rows"])
    files["tmp"].replace(out)
    for key, groups in summary["rates"].items():
        cells = " ".join(f"{g}={s}/{n}" for g, (s, n) in sorted(groups.items()))
        print(f"{key:>24}: {cells}")
    for key, c in summary["paired"].items():
        print(
            f"{key}: {c['a_solved']} vs {c['b_solved']} of {c['tasks']}"
            f" (+{c['gains']} -{c['losses']}, p={c['sign_test_p']:.3g},"
            f" {c['dropped']} dropped)"
        )
    print("matched tasks:", summary["matched_tasks"], "caveats:", len(meta["caveats"]))
    for library, ratio in summary["height_ratio"].items():
        print(
            f"{library} 2+ item / 1 item piece find rate: within groups"
            f" {ratio['within_groups']} ({ratio['groups_with_both']} groups,"
            f" {ratio['pieces_in_them']} pieces), pooled {ratio['pooled']}"
        )
    print(
        f"{out}: {len(rows)} rows, {len(pairs)} tasks in {meta['wall_seconds']:.0f} s"
    )


def plan(args) -> None:
    meta = provenance(sys.argv) | {"witnesses_sha256": sha256(args.witnesses)}
    pairs = pairs_from(args, meta)
    meta["settings"] = {"max_piece": args.max_piece, "limit": args.limit}
    meta["eligibility"] = eligibility(pairs, args.max_piece)
    args.out.write_text(json.dumps(meta, indent=1) + "\n")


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
    run.add_argument("--seed", type=int, default=0, help="beam seed for every stage")
    run.set_defaults(func=solve)
    for mode in (count, run):
        mode.add_argument("--max-piece", type=int, default=6, help="L, in base ops")
        mode.add_argument("--limit", type=int, help="first N witnesses (smoke runs)")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
