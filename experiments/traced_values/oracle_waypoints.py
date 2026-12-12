"""Oracle waypoints: does handing the solver true intermediate values make long traced tasks solvable?

    cd ~/repos/wandering-light
    RUN=checkpoints/oracle-waypoints-20261212
    uv run python experiments/traced_values/oracle_waypoints.py build $RUN
        # -> $RUN/plan.json, $RUN/direct.jsonl.gz, $RUN/stages.jsonl.gz
    (solve both payloads with the frozen solver; see hypotheses/oracle-waypoints.md)
    uv run python experiments/traced_values/oracle_waypoints.py score $RUN
        # -> $RUN/scores.json, $RUN/figure.png

A waypoint for a target task is another traced value of the same reference
solution with fewer Python steps, read from the graded trace files on the
target's own example inputs. An ancestor is a waypoint whose expression is an
AST subtree of the target's inlined expression. Arms, each a set of searches:

- direct: inputs -> target;
- midpoint: inputs -> w, then inputs + w -> target, w the ancestor (else any
  waypoint) whose steps are nearest half the target's;
- best: the same for every waypoint, solved if any one composes;
- chain: every ancestor (else every waypoint) in step order, stage k searching
  inputs + w1..w(k-1) -> wk, then inputs + all -> target.

Stages compose into one mark-28 program: COPY(n) P1 COPY(n+1) P2 ... P_final,
where COPY(n) duplicates the top n stack items. A program that ran on a stack
runs the same with more items beneath, since no op reads the depth. The
composed program is graded on the target's shown and held-out examples by
the unmodified grader.
"""

import ast
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carve import band, rename  # noqa: E402

from wandering_light.stack_machine import (  # noqa: E402
    Config,
    MachineError,
    format_stack,
    parse_stack,
    run_body,
)
from wandering_light.stack_pbe import load, to_stack, to_value  # noqa: E402
from wandering_light.stack_pbe_eval import grade  # noqa: E402

# the main checkout, which holds checkpoints/, also when run from a worktree
MAIN = Path(
    subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
).parent
TRACE = MAIN / "checkpoints/traced-values-20261207"
TRAIN = TRACE / "payloads-test-carve/stack_pbe_traced_v1_train.jsonl.gz"
GROUPS = ("outside-v3", "output-rejected", "codeio", "kodcode")
BANDS = ("4-5", "6-8", "9+")
ARMS = ("direct", "midpoint", "best", "chain")
SHOWN = 6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def provenance(run):
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "train_sha256": sha(TRAIN),
        "seed": None,  # nothing here is random; the solver's ranking_seed is 0
        "inputs": {p.name: sha(p) for p in sorted(run.glob("*.jsonl.gz"))},
    }


def subtrees(expr):
    tree = rename(ast.parse(expr, mode="eval"))
    return {ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.expr)}


def norm(expr):
    return ast.unparse(rename(ast.parse(expr, mode="eval")))


def show(values):
    return format_stack(Config(tuple(values)))


def push(stack_text, value_text):
    """A stack with one more value on top."""
    return show(
        parse_stack(stack_text, basis="mark-28")
        + parse_stack(value_text, basis="mark-28")
    )


def plan_target(row, graded, siblings):
    """The waypoints of one target: [(id, steps, ancestor, value strings)]."""
    t = graded[row["behaviour"]]
    ins = [*row["inputs"], *row["held_out_inputs"]]
    outs = [*row["outputs"], *row["held_out_outputs"]]
    inside = subtrees(t["expr"])
    found, seen = [], {tuple(outs)}
    for w in siblings[t["parent"]]:
        if w["id"] == t["id"] or w["steps"] >= t["steps"]:
            continue
        try:
            by_input = {}
            for e in w["examples"]:
                key = show(to_stack(tuple(e["args"])))
                value = show((to_value(e["out"]),))
                if by_input.setdefault(key, value) != value:
                    raise MachineError("not a function of these inputs")
            values = tuple(by_input[x] for x in ins)
        except (KeyError, MachineError):
            continue  # not recorded on every target input, or not one value per input
        if values in seen:
            continue
        seen.add(values)
        found.append((w["id"], w["steps"], norm(w["expr"]) in inside, values))
    found.sort(key=lambda w: (w[1], w[0]))
    return t, ins, outs, found


def build(run, bands=None):
    graded, siblings = {}, defaultdict(list)
    for g in GROUPS:
        for line in (TRACE / f"graded-{g}.jsonl").open():
            r = json.loads(line)
            graded[r["id"]] = r
            siblings[r["parent"]].append(r)
    with gzip.open(TRAIN) as fh:
        rows = [json.loads(x) for x in fh]
    bands = bands.split(",") if bands else BANDS
    stages, targets, direct = {}, [], []

    def stage(ins, outs):
        key = json.dumps([ins, outs])
        if key not in stages:
            stages[key] = {
                "behaviour": f"stage-{len(stages)}",
                "inputs": ins[:SHOWN],
                "outputs": outs[:SHOWN],
                "held_out_inputs": ins[SHOWN:],
                "held_out_outputs": outs[SHOWN:],
            }
        return stages[key]["behaviour"]

    for row in rows:
        t = graded[row["behaviour"]]
        if band(t["steps"]) not in bands:
            continue
        t, ins, outs, ways = plan_target(row, graded, siblings)
        direct.append(row)
        chain = [w for w in ways if w[2]] or ways
        plan = {
            "behaviour": row["behaviour"],
            "steps": t["steps"],
            "band": band(t["steps"]),
            "expr": t["expr"],
            "arity": len(parse_stack(ins[0], basis="mark-28")),
            "waypoints": [
                {"id": i, "steps": s, "ancestor": a, "expr": graded[i]["expr"]}
                for i, s, a, _ in ways
            ],
            "single": {},
            "chain": [],
        }
        for i, _, _, values in ways:
            plan["single"][i] = [
                stage(ins, list(values)),
                stage([push(x, v) for x, v in zip(ins, values, strict=True)], outs),
            ]
        if chain:
            mid = min(chain, key=lambda w: abs(w[1] - t["steps"] / 2))
            plan["midpoint"] = mid[0]
            state = list(ins)
            for _, _, _, values in chain:
                plan["chain"].append(stage(state, list(values)))
                state = [push(x, v) for x, v in zip(state, values, strict=True)]
            plan["chain"].append(stage(state, outs))
        targets.append(plan)
    run.mkdir(parents=True, exist_ok=True)
    for name, payload in (("direct", direct), ("stages", list(stages.values()))):
        with gzip.GzipFile(run / f"{name}.jsonl.gz", "wb", mtime=0) as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in payload).encode())
    out = {**provenance(run), "bands": list(bands), "targets": targets}
    (run / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    have = Counter((p["band"], bool(p["waypoints"])) for p in targets)
    print(dict(sorted(have.items())), len(stages), "stage tasks")


def copy(n):
    """Duplicate the top n stack items: pack them in a list, copy it, unpack both."""
    if n == 1:
        return ("dup",)
    if n == 2:
        return ("over", "over")
    return ("quote", *("swap", "cons") * (n - 1), "dup", "[", "i", "]", "dip", "i")


def compose(arity, programs):
    out = ()
    for k, p in enumerate(programs[:-1]):
        out += copy(arity + k) + tuple(p)
    return out + tuple(programs[-1])


def results(path):
    """behaviour -> program (None when the search found nothing)."""
    return {r["behaviour"]: r["program"] for r in json.loads(path.read_text())["rows"]}


def score(run, prefix=""):
    """Grade every arm from one solver's results ("" for author0, "frozen-")."""
    plan = json.loads((run / "plan.json").read_text())
    found = results(run / f"{prefix}direct.json") | results(
        run / f"{prefix}stages.json"
    )
    controls = {
        name: results(run / f"{name}.json")
        for name in ("direct-repeat", "direct-big")
        if not prefix and (run / f"{name}.json").exists()
    }
    tasks = {t.behaviour: t for t in load(run / "direct.jsonl.gz", verify="off")}
    log = (run / f"{prefix}score.log").open("w")
    graded = {}

    def check(target, programs):
        """'solved', 'fits shown only', 'illegal', 'wrong' or 'stage missing'."""
        if any(p is None for p in programs):
            return "stage missing"
        program = compose(target["arity"], programs)
        key = (target["behaviour"], program)
        if key not in graded:
            print(target["behaviour"], " ".join(program), file=log, flush=True)
            run_body.cache_clear()
            s = grade(program, tasks[target["behaviour"]], empty_is_identity=True)
            graded[key] = (
                "solved"
                if s.solved
                else "fits shown only"
                if s.shown
                else "illegal"
                if not s.legal
                else "wrong"
            )
        return graded[key]

    rows = []
    for t in plan["targets"]:
        b = t["behaviour"]
        row = {"behaviour": b, "band": t["band"], "steps": t["steps"]}
        row["direct"] = check(t, [found[b]])
        for name, other in controls.items():
            row[name] = check(t, [other[b]])
        singles = {
            i: check(t, [found[s] for s in pair]) for i, pair in t["single"].items()
        }
        row["singles"] = singles
        row["midpoint"] = singles[t["midpoint"]] if t.get("midpoint") else "no waypoint"
        row["best"] = (
            "solved"
            if "solved" in singles.values()
            else "no waypoint"
            if not singles
            else Counter(singles.values()).most_common(1)[0][0]
        )
        row["chain"] = (
            check(t, [found[s] for s in t["chain"]]) if t["chain"] else "no waypoint"
        )
        row["chain_stages"] = len(t["chain"])
        row["chain_missing"] = [k for k, s in enumerate(t["chain"]) if found[s] is None]
        row["programs"] = {
            arm: " ".join(compose(t["arity"], [found[s] for s in stages]))
            for arm, stages in (
                ("direct", [b]),
                ("midpoint", t["single"].get(t.get("midpoint"), [])),
                ("chain", t["chain"]),
            )
            if stages and all(found[s] is not None for s in stages)
        }
        rows.append(row)
    arms = (*ARMS, *controls)
    table = {}
    for name in plan["bands"]:
        sub = [r for r in rows if r["band"] == name]
        table[name] = {
            "tasks": len(sub),
            "with_waypoints": sum(bool(r["singles"]) for r in sub),
            **{arm: sum(r[arm] == "solved" for r in sub) for arm in arms},
            "outcomes": {arm: dict(Counter(r[arm] for r in sub)) for arm in arms},
        }
    out = {
        **provenance(run),
        "solver_results": {
            n: json.loads((run / f"{n}.json").read_text())["system"]
            for n in (f"{prefix}direct", f"{prefix}stages", *controls)
        },
        "table": table,
        "rows": rows,
    }
    (run / f"{prefix}scores.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, v in table.items():
        print(name, {k: v[k] for k in ("tasks", "with_waypoints", *arms)})
    figure(run, table, prefix)


def figure(run, table, prefix=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [b for b in table if table[b]["tasks"]]
    arms = [a for a in (*ARMS, "direct-big") if a in table[names[0]]]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(arms)
    colours = ("#888888", "#4c9bd6", "#1f5f99", "#e07b39", "#cccccc")
    for k, arm in enumerate(arms):
        rates = [100 * table[b][arm] / table[b]["tasks"] for b in names]
        bars = ax.bar(
            [i + (k - (len(arms) - 1) / 2) * width for i in range(len(names))],
            rates,
            width,
            label=arm + (" (4x work, control)" if arm == "direct-big" else ""),
            color=colours[k],
            hatch="//" if arm == "direct-big" else None,
        )
        ax.bar_label(bars, fmt="%.0f", fontsize=7)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{b} steps\n(n={table[b]['tasks']})" for b in names])
    ax.set_ylabel("composed and graded solve rate (%)")
    solver = "full frozen system" if prefix else "author0 search, no learned parts"
    ax.set_title(f"Oracle waypoints on traced train tasks ({solver})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run / f"{prefix}figure.png", dpi=150)


def one_op(expr, have):
    """Is the value one Python operation on arguments, constants and values in `have`?"""
    root = rename(ast.parse(expr, mode="eval")).body
    kids = [c for c in ast.iter_child_nodes(root) if isinstance(c, ast.expr)]
    return bool(kids) and all(
        ast.unparse(c) in have
        or isinstance(c, ast.Constant)
        or (isinstance(c, ast.Name) and c.id.startswith("a"))
        for c in kids
    )


def obstacles(run, prefix=""):
    """Why chains fail in 6-8 and 9+, and whether a waypoint alone fixes the target."""
    plan = json.loads((run / "plan.json").read_text())
    found = results(run / f"{prefix}stages.json")
    with gzip.open(run / "stages.jsonl.gz") as fh:
        rows = {r["behaviour"]: r for r in map(json.loads, fh)}

    def values(stage):
        return [*rows[stage]["outputs"], *rows[stage]["held_out_outputs"]]

    missing, alone, gaps = Counter(), Counter(), defaultdict(list)
    for t in plan["targets"]:
        for a, b in t["single"].values():
            seen = {}
            fn = all(
                seen.setdefault(w, y) == y
                for w, y in zip(values(a), values(b), strict=True)
            )
            alone[f"{t['band']} target is a function of the waypoint: {fn}"] += 1
        if t["band"] == "4-5" or not t["chain"]:
            continue
        ways = [w for w in t["waypoints"] if w["ancestor"]] or t["waypoints"]
        exprs, have = [*(w["expr"] for w in ways), t["expr"]], set()
        last = "found" if found[t["chain"][-1]] is not None else "not found"
        gaps[f"{t['band']} final stage {last}"].append(
            t["steps"] - max(w["steps"] for w in ways)
        )
        for k, stage in enumerate(t["chain"]):
            kind = "final" if k == len(t["chain"]) - 1 else "waypoint"
            if found[stage] is None:
                far = "one op" if one_op(exprs[k], have) else "several ops"
                missing[f"{kind} stage not found, {far} beyond what was given"] += 1
            have.add(norm(exprs[k]))
    gaps = {k: sorted(v)[len(v) // 2] for k, v in sorted(gaps.items())}  # median
    out = {
        **provenance(run),
        "missing_stages": missing,
        "waypoint_alone": alone,
        "median_steps_beyond_last_waypoint": gaps,
    }
    (run / f"{prefix}obstacles.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in list(out)[-3:]}, indent=1))


if __name__ == "__main__":
    {"build": build, "score": score, "obstacles": obstacles}[sys.argv[1]](
        Path(sys.argv[2]).resolve(), *sys.argv[3:]
    )
