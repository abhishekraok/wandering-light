"""Carve the graded traced tasks into a dev set and a training set, split by source solution.

    cd ~/repos/wandering-light
    uv run python experiments/traced_values/carve.py checkpoints/traced-values-20261207 [--publish]
        # -> wandering_light/evals/data/stack_pbe_traced_v1/{*_dev,*_train}.jsonl.gz, manifest.json

The payloads are not in git: --publish uploads them with the manifest and the
card to the Hub dataset and records the revision in the manifest, as the other
corpora do (corpus_hub). The dataset is private; a push to a repo that has been
made public is a release and needs --public, which is the owner's call. Without
--publish a rebuild whose payloads match the tracked manifest leaves it alone.

A task is one closed expression over one argument-type signature, each bound
variable renamed in its own scope (`[x for x in a0]` and `[n for n in a0]` are
one task). Of several instances the hand-written one is kept before CodeI/O's
before KodCode's, then the first in sha1(id) order. A task that is a world-v3
eval task is left out of both sets: it gives that task's outputs on its examples
(see reference()). A value a world-v3 solution only passes through on the way,
such as `len(a0)`, is not left out (owner, 2026-12-08).

Dev takes PER_BAND tasks per step band, a third from each family (hand-written
benchmarks, CodeI/O, KodCode) in sha1(id) order, a short family's share going
to the others in turn. Training is every other task, except those whose
solution also gave a dev task and those that are a world-v3 dev task, in the
same sense (train nothing on world-v3 dev). Copies of one solution
count as one: the same code once layout, comments and docstrings are set
aside, or KodCode's instruct (_I) and complete (_C) forms of one question.
"""

import ast
import gzip
import hashlib
import itertools
import json
import re
import subprocess
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wandering_light import corpus_hub  # noqa: E402
from wandering_light.stack_machine import (  # noqa: E402
    Config,
    format_stack,
    parse_stack,
)
from wandering_light.stack_pbe import (  # noqa: E402
    Task,
    assign_task_hash_split,
    load,
    to_stack,
    to_value,
)

NAME = "stack_pbe_traced_v1"
OUT = ROOT / "wandering_light/evals/data" / NAME
REPO_ID = "abhishekraok/wandering-light-stack-pbe-traced-v1"
WORLD_V3 = ROOT / "wandering_light/evals/data/stack_pbe_world_v3"
PER_BAND, SHOWN = 100, 6
BANDS = [
    ("0-1", 0, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4-5", 4, 5),
    ("6-8", 6, 8),
    ("9+", 9, 10**9),
]
FAMILY = {
    "outside-v3": "hand-written",
    "output-rejected": "hand-written",
    "codeio": "codeio",
    "kodcode": "kodcode",
}
FAMILIES = ["hand-written", "codeio", "kodcode"]
WORLD = ["world-eval", "world-dev", "world-fit"]
UPSTREAM = {
    "hand-written": "MBPP (CC BY 4.0), CodeARC (Apache-2.0), LeetCodeDataset (Apache-2.0)",
    "codeio": "hkust-nlp/CodeIO-PyEdu-Reasoning-Raw@413a78caa01e634318ef8aa0e84f5ff242f25807, ODC-By",
    "kodcode": "KodCode/KodCode-V1@97d81f0695ddd7c5c02bfe16436db9a17a4a21e5, CC BY-NC 4.0",
}


def band(steps):
    return next(name for name, lo, hi in BANDS if lo <= steps <= hi)


COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def rename(tree, free=None):
    """Give each bound variable a fresh name `_vN` in its own scope, in place.

    Given `free`, leave bound variables alone and rename the free names it maps.
    """
    fresh = iter(range(10**6))

    clash = set(free or ()) | set((free or {}).values())

    def bind(name):  # keep a bound name unless an argument could be captured by it
        return name if free is not None and name not in clash else f"_v{next(fresh)}"

    def visit(node, env):
        if isinstance(node, COMPS):
            env = dict(env)
            for gen in node.generators:
                visit(gen.iter, env)  # sees the enclosing scope and earlier clauses
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name):
                        env[n.id] = name = bind(n.id)
                        n.id = name
                for cond in gen.ifs:
                    visit(cond, env)
            for part in ("key", "value", "elt"):
                if hasattr(node, part):
                    visit(getattr(node, part), env)
        elif isinstance(node, ast.Lambda):
            a = node.args
            for default in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
                visit(default, env)
            env = dict(env)
            for arg in (*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg):
                if arg is not None:
                    env[arg.arg] = name = bind(arg.arg)
                    arg.arg = name
            visit(node.body, env)
        elif isinstance(node, ast.Name):
            node.id = (
                env[node.id] if node.id in env else (free or {}).get(node.id, node.id)
            )
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, env)

    visit(tree, {})
    return tree


def key(expr, args):
    """The expression with each bound variable renamed in its own scope, plus the argument types."""
    return (
        ast.unparse(rename(ast.parse(expr, mode="eval")))
        + " | "
        + ",".join("list" if isinstance(a, list) else "int" for a in args)
    )


def types(t):
    return key("0", t["examples"][0]["args"])


def reads(expr):
    """The argument indices an expression reads."""
    return sorted(
        {
            int(n.id[1:])
            for n in ast.walk(rename(ast.parse(expr, mode="eval")))
            if isinstance(n, ast.Name) and re.fullmatch(r"a\d+", n.id)
        }
    )


def relabel(expr, order):
    """The expression with argument a{order[j]} renamed a{j}."""
    new = {f"a{i}": f"a{j}" for j, i in enumerate(order)}
    return ast.unparse(rename(ast.parse(expr, mode="eval"), free=new))


def narrow(r):
    """A value's examples on the arguments its expression reads.

    A task has no expression and may ignore an argument, so it gets its examples
    on every set of arguments that still gives one output per input.
    """
    n = len(r["examples"][0]["args"])
    if r["expr"]:
        sets = [reads(r["expr"])]
    else:
        sets = [s for k in range(1, n + 1) for s in itertools.combinations(range(n), k)]
    out = []
    for idx in sets:
        ex = [
            {"args": [e["args"][i] for i in idx], "out": e["out"]}
            for e in r["examples"]
        ]
        seen = {}
        if all(
            seen.setdefault(repr(e["args"]), repr(e["out"])) == repr(e["out"])
            for e in ex
        ):
            out.append(ex)
    return out


def plain(v):
    return [plain(x) for x in v.items] if hasattr(v, "items") else v.value


def world_tasks():
    """World-v3's own tasks by group, as values with every shown and held-out example."""
    manifest = json.loads((WORLD_V3 / "manifest.json").read_text())
    if not all((WORLD_V3 / s["path"]).exists() for s in manifest["splits"].values()):
        corpus_hub.fetch_corpus(WORLD_V3 / "manifest.json")
    dev = set(json.loads((WORLD_V3 / "dev_split_v1.json").read_text())["dev"])
    out = {g: [] for g in WORLD}
    for t in load(WORLD_V3):
        group = (
            "world-eval"
            if t.split == "eval"
            else "world-dev"
            if t.behaviour in dev
            else "world-fit"
        )
        ins, outs = (*t.inputs, *t.held_out_inputs), (*t.outputs, *t.held_out_outputs)
        examples = []
        for i, o in zip(ins, outs, strict=True):
            (value,) = parse_stack(o)
            examples.append(
                {"args": [plain(a) for a in parse_stack(i)], "out": plain(value)}
            )
        out[group].append({"id": t.behaviour, "expr": None, "examples": examples})
    return out


def reference(rows, tasks=()):
    """Keys of the world-v3 values in rows, and of the tasks that reproduce one.

    A task reproduces a value when its expression, run in the tracer's sandbox
    on the value's examples, gives the value's outputs on at least three and
    differs on none. Only the arguments each expression reads count, in any
    order: `sorted(a0)` over three lists can be a one-list value's `sorted(a0)`. Examples too slow to run (a second, 1 GB) are skipped; a
    check with fewer than three left is undecided and counts as a match.
    Returns the keys and the number of undecided checks.
    """
    keys = {key(r["expr"], r["examples"][0]["args"]) for r in rows if r["expr"]}
    by_types = {}
    for r in rows:
        for examples in narrow(r):
            by_types.setdefault(types({"examples": examples}), []).append(examples)
    reps = {key(t["expr"], t["examples"][0]["args"]): t for t in tasks}
    jobs = []
    for k, t in reps.items():
        if k in keys:
            continue
        first = t["examples"][0]["args"]
        for order in itertools.permutations(reads(t["expr"])):
            expr = relabel(t["expr"], order)
            for examples in by_types.get(key("0", [first[i] for i in order]), ()):
                jobs.append((k, {"expr": expr, "examples": examples, "lenient": True}))
    if not jobs:
        return keys, 0
    import trace_values  # here, not at the top: it imports this module

    trace_values.require_sandbox()
    chunks = [jobs[i : i + 2000] for i in range(0, len(jobs), 2000)]
    with ThreadPoolExecutor(8) as ex:
        results = list(
            ex.map(
                lambda c: trace_values.child(
                    ["-c", trace_values.VERIFY], [j for _, j in c], 600
                ),
                chunks,
            )
        )
    verdicts = [
        (k, ok)
        for c, res in zip(chunks, results, strict=True)
        for (k, _), ok in zip(c, res or [None] * len(c), strict=True)
    ]
    found = {k for k, ok in verdicts if ok is not False}
    return keys | found, sum(ok is None for _, ok in verdicts)


def order(t):
    return hashlib.sha1(t["id"].encode()).hexdigest()


def fingerprint(code):
    """A solution's code with layout, comments and docstrings set aside."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # stray escapes upstream
            tree = ast.parse(code)
        for n in ast.walk(tree):
            body = getattr(n, "body", None)
            if (
                isinstance(body, list)
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                n.body = body[1:] or [ast.Pass()]
        code = ast.unparse(tree)
    except (SyntaxError, ValueError, RecursionError):
        pass
    return "code:" + hashlib.sha1(code.encode()).hexdigest()


def solution_groups(sources):
    """Solution id -> one id for every copy of that solution (see the module docstring)."""
    sources, root = list(sources), {}

    def find(x):
        while root.setdefault(x, x) != x:
            root[x] = x = root[root[x]]
        return x

    for s in sources:
        question = (
            re.sub(r"_[IC]$", "", s["id"]) if s["group"] == "kodcode" else s["id"]
        )
        for other in ("question:" + question, fingerprint(s["solution"])):
            root[find(s["id"])] = find(other)
    return {s["id"]: find(s["id"]) for s in sources}


def carve(tasks, eval_keys, dev_keys=frozenset(), groups=None):
    """(dev, train, left out as eval tasks, why the rest were left out of training)."""
    groups = groups or {}

    def solution(t):
        return groups.get(t["parent"], t["parent"])

    distinct, dropped = {}, {}
    for t in sorted(
        tasks, key=lambda t: (FAMILIES.index(FAMILY[t["group"]]), order(t))
    ):
        k = key(t["expr"], t["examples"][0]["args"])
        (dropped if k in eval_keys else distinct).setdefault(k, t)
    dev = {}
    for name, _, _ in BANDS:
        pools = {
            f: [
                (k, t)
                for k, t in distinct.items()
                if band(t["steps"]) == name and FAMILY[t["group"]] == f
            ]
            for f in FAMILIES
        }
        take = {
            f: min(
                PER_BAND // len(FAMILIES) + (i < PER_BAND % len(FAMILIES)),
                len(pools[f]),
            )
            for i, f in enumerate(FAMILIES)
        }
        while sum(take.values()) < PER_BAND and any(
            take[f] < len(pools[f]) for f in FAMILIES
        ):
            for f in FAMILIES:
                if sum(take.values()) < PER_BAND and take[f] < len(pools[f]):
                    take[f] += 1
        for f in FAMILIES:
            dev.update(pools[f][: take[f]])
    held = {solution(t) for t in dev.values()}
    rest = {k: t for k, t in distinct.items() if k not in dev}
    train = {
        k: t for k, t in rest.items() if solution(t) not in held and k not in dev_keys
    }
    left = {
        k: "sibling" if solution(t) in held else "world-dev"
        for k, t in rest.items()
        if k not in train
    }
    return dev, train, dropped, left


def payload_row(t, split):
    ins = tuple(
        format_stack(Config(to_stack(tuple(ex["args"])))) for ex in t["examples"]
    )
    outs = tuple(format_stack(Config((to_value(ex["out"]),))) for ex in t["examples"])
    return Task(
        behaviour=t["id"],
        summary=t["expr"],
        split=split,
        task_hash_split=assign_task_hash_split(ins[:SHOWN], outs[:SHOWN]),
        inputs=ins[:SHOWN],
        outputs=outs[:SHOWN],
        held_out_inputs=ins[SHOWN:],
        held_out_outputs=outs[SHOWN:],
        program=(),
        length=0,
        examples=SHOWN,
        held_out=len(ins) - SHOWN,
        fuel=0,
        tags=(t["source"], "traced", FAMILY[t["group"]], f"steps-{t['steps']}"),
        witness_source="none",
    )


def write(split, tasks, groups):
    path = OUT / f"{NAME}_{split}.jsonl.gz"
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        for t in tasks:
            row = json.dumps(asdict(payload_row(t, split)), sort_keys=True)
            fh.write((row + "\n").encode())
    return {
        "path": path.name,
        "records": len(tasks),
        "solutions": len({groups.get(t["parent"], t["parent"]) for t in tasks}),
        "bytes": path.stat().st_size,
        "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def counts(tasks):
    return {
        name: {
            f: sum(band(t["steps"]) == name and FAMILY[t["group"]] == f for t in tasks)
            for f in FAMILIES
        }
        for name, _, _ in BANDS
    }


def git(*args):
    done = subprocess.run(
        ["git", *args], capture_output=True, text=True, cwd=ROOT, check=False
    )
    return done.stdout.strip()


def main():
    run = Path(sys.argv[1]).resolve()

    def read(group):
        return [json.loads(line) for line in (run / f"graded-{group}.jsonl").open()]

    def digest(name):
        return "sha256:" + hashlib.sha256((run / name).read_bytes()).hexdigest()

    tasks = [t for g in FAMILY for t in read(g)]
    own = world_tasks()
    world = {g: reference(own[g], tasks) for g in WORLD}
    (eval_keys, _), (dev_keys, _), (fit_keys, _) = (world[g] for g in WORLD)
    undecided = sum(n for _, n in world.values())
    if undecided:
        print(f"CAVEAT: {undecided} checks against world-v3 did not finish: matches")
    groups = solution_groups(map(json.loads, (run / "sources.jsonl").open()))
    dev, train, dropped, left = carve(tasks, eval_keys, dev_keys, groups)
    # why each distinct expression is where it is, for atlas.py
    reasons = {
        **dict.fromkeys(dropped, "eval"),
        **left,
        **dict.fromkeys(dev, "dev"),
        **dict.fromkeys(train, "train"),
    }
    (run / "carve-keys.json").write_text(json.dumps(reasons, sort_keys=True) + "\n")
    why = Counter(left.values())
    OUT.mkdir(parents=True, exist_ok=True)
    traced = {
        g: [json.loads(line) for line in (run / f"traced-{g}.jsonl").open()]
        for g in (*FAMILY, *WORLD)
    }
    sums = run / "raw" / "SHA256SUMS"
    manifest = {
        "corpus": NAME,
        "schema_version": 2,
        "basis": "mark-28",
        "issue": "https://github.com/abhishekraok/wandering-light/issues/207",
        "generator": "experiments/traced_values/carve.py",
        "generator_description": __doc__.split("\n\n", 3)[3].strip(),
        "provenance": {
            "run_dir": f"checkpoints/{run.name}",
            "commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            **{
                f"{what}_at_commit": (run / f"{what[:-1]}-commit.txt")
                .read_text()
                .strip()
                if (run / f"{what[:-1]}-commit.txt").exists()
                else None
                for what in ("traced", "regraded")
            },
            "upstream": UPSTREAM,
            "raw": sums.read_text().splitlines() if sums.exists() else None,
            "inputs": {
                name: digest(name)
                for name in (
                    "sources.jsonl",
                    *(f"graded-{g}.jsonl" for g in (*FAMILY, *WORLD)),
                )
            },
            "world_v3_inputs": {
                p.name: "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    *sorted(WORLD_V3.glob("*.jsonl.gz")),
                    WORLD_V3 / "dev_split_v1.json",
                ]
            },
            "sandbox": sorted(
                {r.get("sandbox", "none") for rows in traced.values() for r in rows}
            ),
        },
        "config": {
            "per_band": PER_BAND,
            "shown": SHOWN,
            "bands": [b[0] for b in BANDS],
            "input_seed": 17,
            "passing_calls_per_solution": 40,
        },
        "splits": {
            "dev": write("dev", list(dev.values()), groups),
            "train": write("train", list(train.values()), groups),
        },
        "counts": {
            "tasks": len(dev) + len(train),
            "by_band_and_family": {
                "dev": counts(dev.values()),
                "train": counts(train.values()),
            },
            "solutions_traced": {g: len(traced[g]) for g in FAMILY},
            "values_traced": {
                g: sum(r.get("tasks", 0) for r in traced[g]) for g in FAMILY
            },
            "values_graded": {
                g: sum(r.get("graded", 0) for r in traced[g]) for g in FAMILY
            },
            "world_v3_solutions": {
                g: {
                    "traced": sum(r["ok"] for r in traced[g]),
                    "not_traced": sorted(r["id"] for r in traced[g] if not r["ok"]),
                    "values_graded": sum(r.get("graded", 0) for r in traced[g]),
                }
                for g in WORLD
            },
            "left_out_as_a_world_v3_eval_task": dict(
                Counter(FAMILY[t["group"]] for t in dropped.values())
            ),
            "left_out_of_training_as_sharing_a_solution_with_a_dev_task": why[
                "sibling"
            ],
            "left_out_of_training_as_a_world_v3_dev_task": why["world-dev"],
            "world_v3_tasks_checked": {g: len(own[g]) for g in WORLD},
            "world_v3_checks_undecided_and_left_out": undecided,
            "also_a_world_v3_dev_task": {"dev": sum(k in dev_keys for k in dev)},
            "also_a_world_v3_fit_task": {
                "dev": sum(k in fit_keys for k in dev),
                "train": sum(k in fit_keys for k in train),
            },
        },
    }
    path = OUT / corpus_hub.MANIFEST_NAME
    old = json.loads(path.read_text()) if path.exists() else {}
    same = all(
        old.get("splits", {}).get(s, {}).get("sha256") == entry["sha256"]
        for s, entry in manifest["splits"].items()
    )
    print(json.dumps({k: manifest[k] for k in ("splits", "counts")}, indent=1))
    publish = "--publish" in sys.argv[2:]
    if same and "hub" in old and not publish:
        print(
            "payloads match the tracked manifest: left as it is, with its Hub revision"
        )
        return
    if "hub" in old and not publish:
        print(
            "CAVEAT: payloads differ from the published ones; the manifest written now"
        )
        print("pins no Hub revision until `carve.py RUN --publish`")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
    corpus_hub.verify_corpus_files(OUT)
    if publish:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import RepositoryNotFoundError

        try:
            public = not HfApi().dataset_info(REPO_ID).private
        except RepositoryNotFoundError:
            public = False
        if public and "--public" not in sys.argv[2:]:
            sys.exit(
                f"{REPO_ID} is public: a push is a release (owner's call, --public)"
            )
        revision = corpus_hub.publish_corpus(
            OUT,
            repo_id=REPO_ID,
            private=True,
            extra_files=[OUT / "README.md"],
            commit_message=f"Publish {NAME}",
        )
        corpus_hub.verify_published_corpus(OUT, repo_id=REPO_ID, revision=revision)
        corpus_hub.record_hub_location(OUT, repo_id=REPO_ID, revision=revision)
        print(f"published {REPO_ID} @ {revision} ({'public' if public else 'private'})")


if __name__ == "__main__":
    main()
