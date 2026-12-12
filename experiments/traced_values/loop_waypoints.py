"""Loop-body waypoints: the closed-value chain of oracle_waypoints.py plus each comprehension's body.

    cd ~/repos/wandering-light
    RUN=checkpoints/oracle-waypoints-20261212
    uv run python experiments/traced_values/loop_waypoints.py build $RUN
        # -> $RUN/loops-plan.json, $RUN/loops-stages.jsonl.gz, census in loops-plan.json
    (solve loops-stages.jsonl.gz with author0, as for stages.jsonl.gz)
    uv run python experiments/traced_values/loop_waypoints.py score $RUN
        # -> $RUN/loops-scores.json, $RUN/loops-figure.png

Every traced task is a closed Python expression over the arguments, so its only
loops are comprehensions, generator expressions and higher-order builtins:
a statement loop's values never close, so they never became tasks. Evaluating
the target's own expression with each comprehension instrumented therefore
re-traces its loops without running the downloaded solution. The expression
is checked against a whitelist and must reproduce the target's outputs.

A comprehension `[f(x) for x in it if p(x)]` with one generator and a body
whose free names are arguments becomes: a value stage for `it` (unless it is
an argument), one predicate sub-task (x, captured arguments) -> bool per `if`,
and one element sub-task (x, captured arguments) -> f(x) unless f is x. Body
pairs come from the outer task's shown inputs (search) and held-out inputs
(the solver's own check only). The body runs inside a quotation that sees only
its element, so captured arguments are consed into it:

    pick(it) [ P ] pick(y_k) cons .. pick(y_1) cons filter [ F ] .. cons map

These nodes are inserted into the closed-value chain of the first run before
the first waypoint that contains them; a waypoint that is the comprehension
itself is replaced by it. The composed program is graded as before.
"""

import ast
import gzip
import json
import signal
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_waypoints import (
    SHOWN,
    TRAIN,
    copy,
    norm,
    provenance,
    results,
)

from wandering_light.stack_machine import (
    Config,
    MachineError,
    format_stack,
    parse_stack,
    run_body,
)
from wandering_light.stack_pbe import load
from wandering_light.stack_pbe_eval import grade

COMPS = (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
REDUCERS = {"sum", "max", "min", "any", "all", "len", "sorted", "set", "list"}
SAFE = {
    n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
    for n in [
        "abs",
        "all",
        "any",
        "bin",
        "bool",
        "chr",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "int",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "ord",
        "pow",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    ]
}
BANNED = (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)
BODY_STACK = 16  # the authoring search's largest example count and stack


class UnsafeError(Exception):
    pass


def check(tree):
    for n in ast.walk(tree):
        if (
            isinstance(n, BANNED)
            or (isinstance(n, ast.Name) and n.id.startswith("__"))
            or (isinstance(n, ast.Attribute) and n.attr.startswith("_"))
        ):
            raise UnsafeError(ast.unparse(n))


def evaluate(code, env):
    def alarm(*_):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(2)
    try:
        return eval(code, {"__builtins__": SAFE, **env})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def machine(v):
    """A Python value as stack text, or MachineError."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, (dict, str)) or not hasattr(v, "__iter__"):
        raise MachineError(f"no machine value for {type(v).__name__}")
    return "( " + " ".join(machine(x) for x in v) + " )"
    raise MachineError(f"no machine value for {type(v).__name__}")


def stack(items):
    return format_stack(
        Config(parse_stack("[ " + " ".join(items) + " ]", basis="mark-28"))
    )


def free_names(comp):
    bound = {
        n.id for n in ast.walk(comp.generators[0].target) if isinstance(n, ast.Name)
    }
    names = []
    for part in (comp.elt, *comp.generators[0].ifs):
        for n in ast.walk(part):
            if (
                isinstance(n, ast.Name)
                and n.id not in bound
                and n.id not in SAFE
                and n.id not in names
            ):
                names.append(n.id)
    return names


def classify(tree):
    """Each loop-like node of a target: (node, kind, why not attempted or None)."""
    inside = set()
    for c in ast.walk(tree):
        if isinstance(c, (*COMPS, ast.Lambda)):
            for part in (
                (c.body,)
                if isinstance(c, ast.Lambda)
                else (
                    getattr(c, "elt", None) or c.value,
                    *(i for g in c.generators for i in g.ifs),
                    *(g.iter for g in c.generators[1:]),
                )
            ):
                inside |= {id(n) for n in ast.walk(part) if n is not part} | {id(part)}
    out = []
    for c in ast.walk(tree):
        if (
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id in ("sum", "max", "min", "any", "all", "len")
            and c.args
            and isinstance(c.args[0], COMPS)
        ):
            out.append(
                (
                    c,
                    "reduction over a loop (accumulator step)",
                    "builtin step, left to the next value stage",
                )
            )
        if isinstance(c, ast.Lambda):
            out.append((c, "lambda (sort key, map or filter function)", "lambda"))
        elif isinstance(c, (ast.SetComp, ast.DictComp)):
            out.append((c, "set or dict comprehension", "set or dict result"))
        elif isinstance(c, COMPS):
            it = c.generators[0].iter
            why = (
                "iterates over a string"
                if any(
                    isinstance(n, ast.Call) and getattr(n.func, "id", "") == "str"
                    for n in ast.walk(it)
                )
                or isinstance(it, ast.Constant)
                else "inside another loop body"
                if id(c) in inside
                else "several generators"
                if len(c.generators) > 1
                else "uses an outer loop variable"
                if any(not (n[0] == "a" and n[1:].isdigit()) for n in free_names(c))
                else None
            )
            out.append((c, "comprehension", why))
    return out


def instrument(tree, comps):
    """The expression with each attempted comprehension's iterable, ifs and element recorded."""

    class T(ast.NodeTransformer):
        def visit(self, node):
            node = self.generic_visit(node)
            k = next((k for k, c in enumerate(comps) if c is node), None)
            if k is None:
                return node
            g = node.generators[0]
            element = ast.parse(ast.unparse(g.target), mode="eval").body
            names = [ast.Name(n, ast.Load()) for n in free_names(node)]
            key = ast.Tuple([element, *names], ast.Load())

            def rec(tag, j, value):
                return ast.Call(
                    ast.Name("rec", ast.Load()),
                    [ast.Constant(k), ast.Constant(tag), ast.Constant(j), key, value],
                    [],
                )

            g.iter = ast.Call(
                ast.Name("seq", ast.Load()), [ast.Constant(k), g.iter], []
            )
            g.ifs = [rec("if", j, cond) for j, cond in enumerate(g.ifs)]
            node.elt = rec("elt", 0, node.elt)
            return node

    out = T().visit(tree)
    return ast.fix_missing_locations(out)


def target_plan(t, row, chain_exprs):
    """Census entry and stage plan for one target."""
    exprs = row["_args"]
    tree = ast.parse(t["expr"], mode="eval")
    check(tree)
    loops = classify(tree)
    census = Counter(kind for _, kind, _ in loops)
    census.update(f"not attempted: {why}" for _, _, why in loops if why)
    comps = [c for c, kind, why in loops if kind == "comprehension" and not why]
    # record bodies on every example
    seen = defaultdict(list)  # (k, tag, j) -> [(example, key, value)]
    iters = defaultdict(list)
    ex = [0]

    def rec(k, tag, j, key, value):
        seen[k, tag, j].append((ex[0], key, value))
        return value

    def seq(k, it):
        it = list(it)
        iters[k].append(ex[0])
        return it

    walk = list(ast.walk(tree))
    twin = list(ast.walk(ast.parse(t["expr"], mode="eval")))
    twins = [twin[next(i for i, n in enumerate(walk) if n is c)] for c in comps]
    code = compile(instrument(twin[0], twins), "<t>", "eval")
    for i, args in enumerate(exprs):
        ex[0] = i
        env = {f"a{j}": a for j, a in enumerate(args)}
        got = evaluate(code, {**env, "rec": rec, "seq": seq})
        if machine(got) != machine(t["examples"][i]["out"]):
            raise MachineError("instrumented expression does not reproduce the target")
    # nodes: chain waypoints (as subtrees of the target), iterables, comprehensions
    subs = {
        norm(ast.unparse(n)): n
        for n in ast.walk(tree)
        if isinstance(n, ast.expr) and not isinstance(n, ast.Slice)
    }
    # a waypoint that is not a subtree (the first run's fallback) stands alone
    nodes = [subs.get(norm(e)) or ast.parse(e, mode="eval").body for e in chain_exprs]
    order = sorted(
        comps, key=lambda c: len(list(ast.walk(c)))
    )  # inner comprehensions first
    bodies = []
    for c in order:
        it = c.generators[0].iter
        new = [] if (isinstance(it, ast.Name) and it.id.startswith("a")) else [it]
        new.append(c)
        for n in new:
            text = ast.unparse(n)
            nodes = [m for m in nodes if ast.unparse(m) != text]
            at = next(
                (i for i, m in enumerate(nodes) if any(x is n for x in ast.walk(m))),
                len(nodes),
            )
            nodes.insert(at, n)
    ordered = []  # keep the chain's order, but every node after the nodes inside it
    while nodes:
        n = next(
            n
            for n in nodes
            if not any(m is not n and any(x is m for x in ast.walk(n)) for m in nodes)
        )
        nodes.remove(n)
        ordered.append(n)
    nodes = ordered
    # values of every node on every example; body pairs
    plan = []
    for n in nodes:
        if any(n is c for c in comps):
            k = next(i for i, c in enumerate(comps) if c is n)
            c = comps[k]
            entry = {"kind": "comprehension", "expr": ast.unparse(c)}
            it = c.generators[0].iter
            entry["iter"] = ast.unparse(it)
            entry["captures"] = free_names(c)
            entry["bodies"] = []
            parts = [("if", j) for j in range(len(c.generators[0].ifs))]
            if not (
                isinstance(c.elt, ast.Name)
                and isinstance(c.generators[0].target, ast.Name)
                and c.elt.id == c.generators[0].target.id
            ):
                parts.append(("elt", 0))
            for tag, j in parts:
                pairs = {}
                for e, key, value in seen[k, tag, j]:
                    x = [machine(key[0]), *(machine(v) for v in key[1:])]
                    y = machine(bool(value)) if tag == "if" else machine(value)
                    split = "shown" if e < SHOWN else "held"
                    if pairs.setdefault(tuple(x), (split, y))[1] != y:
                        raise MachineError("body is not a function of its inputs")
                entry["bodies"].append({"tag": tag, "pairs": list(pairs.items())})
                bodies.append((tag, len(entry["captures"]), len(pairs)))
            plan.append(entry)
        else:
            vals = []
            for args in exprs:
                env = {f"a{j}": a for j, a in enumerate(args)}
                vals.append(
                    machine(evaluate(compile(ast.Expression(n), "<n>", "eval"), env))
                )
            plan.append({"kind": "value", "expr": ast.unparse(n), "values": vals})
    return census, comps, plan, bodies


def build(run):
    plan1 = json.loads((run / "plan.json").read_text())
    graded = {}
    from oracle_waypoints import GROUPS, TRACE

    for g in GROUPS:
        for line in (TRACE / f"graded-{g}.jsonl").open():
            r = json.loads(line)
            graded[r["id"]] = r
    with gzip.open(TRAIN) as fh:
        rows = {r["behaviour"]: r for r in map(json.loads, fh)}
    stages, targets = {}, []
    census, body_stats = defaultdict(Counter), []

    def stage(ins, outs, held=()):
        """A stage task; ins/outs are lists of stack texts, shown first."""
        key = json.dumps([ins, outs, list(held)])
        if key not in stages:
            stages[key] = {
                "behaviour": f"lstage-{len(stages)}",
                "inputs": ins,
                "outputs": outs,
                "held_out_inputs": [h[0] for h in held],
                "held_out_outputs": [h[1] for h in held],
            }
        return stages[key]["behaviour"]

    for t1 in plan1["targets"]:
        row, t = rows[t1["behaviour"]], graded[t1["behaviour"]]
        row["_args"] = [e["args"] for e in t["examples"]]
        ins = [*row["inputs"], *row["held_out_inputs"]]
        outs = [*row["outputs"], *row["held_out_outputs"]]
        ways = [w for w in t1["waypoints"] if w["ancestor"]] or t1["waypoints"]
        entry = {"behaviour": t1["behaviour"], "band": t1["band"], "steps": t1["steps"]}
        try:
            c, comps, plan, bodies = target_plan(t, row, [w["expr"] for w in ways])
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"[:200]
            census[t1["band"]]["targets not re-traced"] += 1
            targets.append(entry)
            continue
        census[t1["band"]].update(c)
        census[t1["band"]]["targets with a loop"] += bool(sum(c.values()))
        census[t1["band"]]["targets with an attempted comprehension"] += bool(comps)
        body_stats += [(t1["band"], *b) for b in bodies]
        entry["attempted"] = len(comps)
        arity = len(parse_stack(ins[0], basis="mark-28"))
        state = [
            [format_stack(Config((v,)))[2:-2] for v in parse_stack(x, basis="mark-28")]
            for x in ins
        ]
        schedule = []
        # state[i] = list of item texts on example i
        for node in plan:
            if node["kind"] == "value":
                census[t1["band"]]["value stages"] += 1
                s = stage(
                    [stack(st) for st in state[:SHOWN]],
                    [stack([v]) for v in node["values"][:SHOWN]],
                    [
                        (stack(st), stack([v]))
                        for st, v in zip(
                            state[SHOWN:], node["values"][SHOWN:], strict=True
                        )
                    ],
                )
                schedule.append({"kind": "value", "stage": s, "height": len(state[0])})
                values = node["values"]
            else:
                parts = []
                for b in node["bodies"]:
                    census[t1["band"]][
                        "predicate stages" if b["tag"] == "if" else "element stages"
                    ] += 1
                    shown = [(list(x), y) for x, (sp, y) in b["pairs"] if sp == "shown"]
                    held = [(list(x), y) for x, (sp, y) in b["pairs"] if sp == "held"]
                    held = shown[BODY_STACK:] + held
                    shown = shown[:BODY_STACK]
                    if not shown:
                        parts.append({"tag": b["tag"], "stage": None})
                        continue
                    parts.append(
                        {
                            "tag": b["tag"],
                            "stage": stage(
                                [stack(x) for x, _ in shown],
                                [stack([y]) for _, y in shown],
                                [(stack(x), stack([y])) for x, y in held],
                            ),
                        }
                    )
                schedule.append(
                    {
                        "kind": "comprehension",
                        "iter": node["iter"],
                        "captures": node["captures"],
                        "parts": parts,
                        "height": len(state[0]),
                    }
                )
                values = None  # recomputed below from the node's expression
            if values is None:
                expr = node["expr"]
                values = []
                for args in row["_args"]:
                    env = {f"a{j}": a for j, a in enumerate(args)}
                    values.append(machine(evaluate(compile(expr, "<c>", "eval"), env)))
            node["values"] = values
            state = [[*st, v] for st, v in zip(state, values, strict=True)]
        names = [f"a{j}" for j in range(arity)] + [n["expr"] for n in plan]
        if plan and plan[-1]["expr"] == ast.unparse(ast.parse(t["expr"], mode="eval")):
            schedule.append({"kind": "drop", "height": len(state[0])})
        else:
            schedule.append(
                {
                    "kind": "value",
                    "stage": stage(
                        [stack(st) for st in state[:SHOWN]],
                        outs[:SHOWN],
                        list(
                            zip(
                                [stack(st) for st in state[SHOWN:]],
                                outs[SHOWN:],
                                strict=True,
                            )
                        ),
                    ),
                    "height": len(state[0]),
                    "final": True,
                }
            )
        entry.update(arity=arity, names=names, schedule=schedule)
        targets.append(entry)
    with gzip.GzipFile(run / "loops-stages.jsonl.gz", "wb", mtime=0) as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in stages.values()).encode())
    pairs = defaultdict(list)
    for b, tag, captures, n in body_stats:
        pairs[b].append(n)
        census[b][f"{tag} bodies with captured arguments"] += bool(captures)
    summary = {
        b: {
            **dict(sorted(census[b].items())),
            "median body pairs (shown + held-out)": median(pairs[b]) if pairs[b] else 0,
        }
        for b in dict.fromkeys(t["band"] for t in plan1["targets"])
    }
    out = {**provenance(run), "census": summary, "targets": targets}
    (run / "loops-plan.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summary, indent=1), len(stages), "stage tasks")


def pick(depth):
    """Copy the item `depth` below the top to the top."""
    if depth < 0:
        raise ValueError("picks an item that is not on the stack yet")
    if depth == 0:
        return ("dup",)
    if depth == 1:
        return ("over",)
    return ("[", *pick(depth - 1), "]", "dip", "swap")


def compose(entry, found):
    """One mark-28 program for a target's steps, or the reason it has none."""
    try:
        return _compose(entry, found)
    except ValueError as error:
        return f"stages found, not composed: {error}"


def _compose(entry, found):
    names, program = entry["names"], ()
    for s in entry["schedule"]:
        h = s["height"]
        if s["kind"] == "value":
            p = found.get(s["stage"])
            if p is None:
                return (
                    "final stage not found"
                    if s.get("final")
                    else "value stage not found"
                )
            program += (copy(h) if not s.get("final") else ()) + tuple(p)
        elif s["kind"] == "drop":
            program += ("swap", "drop") * (h - 1)
        else:
            program += pick(h - 1 - names.index(s["iter"]))
            for part in s["parts"]:
                p = found.get(part["stage"]) if part["stage"] else None
                if p is None:
                    return f"{'predicate' if part['tag'] == 'if' else 'element'} stage not found"
                program += ("[", *p, "]")
                height = h + 2
                for name in reversed(s["captures"]):
                    program += (*pick(height - 1 - names.index(name)), "cons")
                program += ("filter" if part["tag"] == "if" else "map",)
    return program


def score(run):
    plan = json.loads((run / "loops-plan.json").read_text())
    found = results(run / "loops-stages.json")
    first = {
        r["behaviour"]: r for r in json.loads((run / "scores.json").read_text())["rows"]
    }
    tasks = {t.behaviour: t for t in load(run / "direct.jsonl.gz", verify="off")}
    log = (run / "loops-score.log").open("w")
    rows = []
    for e in plan["targets"]:
        b = e["behaviour"]
        row = {
            "behaviour": b,
            "band": e["band"],
            "direct": first[b]["direct"],
            "chain": first[b]["chain"],
            # the closed chain, with the direct search where it had no waypoint
            "chain_or_direct": first[b]["chain"]
            if first[b]["chain"] != "no waypoint"
            else first[b]["direct"],
            "loops": e.get("attempted", 0),
        }
        if "error" in e:
            row["body"] = "not re-traced"
        else:
            program = compose(e, found)
            if isinstance(program, str):
                row["body"] = program
            else:
                print(b, " ".join(program), file=log, flush=True)
                run_body.cache_clear()
                s = grade(program, tasks[b], empty_is_identity=True)
                row["body"] = (
                    "solved"
                    if s.solved
                    else "fits shown only"
                    if s.shown
                    else "wrong or illegal"
                )
                row["program"] = " ".join(program)
        row["either"] = "solved" if "solved" in (row["chain"], row["body"]) else "no"
        rows.append(row)
    table = {}
    for name in dict.fromkeys(r["band"] for r in rows):
        sub = [r for r in rows if r["band"] == name]
        table[name] = {
            "tasks": len(sub),
            "with an attempted loop": sum(r["loops"] > 0 for r in sub),
            **{
                a: sum(r[a] == "solved" for r in sub)
                for a in ("direct", "chain", "chain_or_direct", "body", "either")
            },
            "body outcomes": dict(Counter(r["body"] for r in sub)),
            "body outcomes, tasks with an attempted loop": dict(
                Counter(r["body"] for r in sub if r["loops"])
            ),
        }
    out = {
        **provenance(run),
        "solver": json.loads((run / "loops-stages.json").read_text())["system"],
        "table": table,
        "rows": rows,
    }
    (run / "loops-scores.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, v in table.items():
        print(name, json.dumps(v))
    figure(run, table)


def figure(run, table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = (
        ("direct", "direct", "#888888"),
        ("chain_or_direct", "closed-value chain (direct if none)", "#e07b39"),
        ("body", "chain + loop bodies", "#2a7f62"),
    )
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, (arm, label, colour) in enumerate(arms):
        rates = [100 * table[b][arm] / table[b]["tasks"] for b in list(table)]
        bars = ax.bar(
            [i + (k - 1) * 0.27 for i in range(len(list(table)))],
            rates,
            0.27,
            label=label,
            color=colour,
        )
        ax.bar_label(bars, fmt="%.0f", fontsize=7)
    ax.set_xticks(range(len(list(table))))
    ax.set_xticklabels([f"{b} steps\n(n={table[b]['tasks']})" for b in list(table)])
    ax.set_ylabel("composed and graded solve rate (%)")
    ax.set_title("Oracle waypoints with loop bodies (author0 search, train)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run / "loops-figure.png", dpi=150)


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]](Path(sys.argv[2]).resolve())
