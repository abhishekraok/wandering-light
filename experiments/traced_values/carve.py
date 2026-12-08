"""Carve the graded traced tasks into a dev set and a training set, split by source solution.

    cd ~/repos/wandering-light
    uv run python experiments/traced_values/carve.py checkpoints/traced-values-20261207 [--publish]
        # -> wandering_light/evals/data/stack_pbe_traced_v1/{*_dev,*_train}.jsonl.gz, manifest.json

The payloads are not in git: --publish uploads them with the manifest and the
card to the Hub dataset (private; making it public is the owner's call) and
records the revision in the manifest, as the other corpora do (corpus_hub).

A task is one closed expression over one argument-type signature, bound
variables renamed (`[x for x in a0]` and `[n for n in a0]` are one task). Of
several instances the hand-written one is kept before CodeI/O's before
KodCode's, then the first in sha1(id) order. A task whose expression is also a
graded value of a world-v3 eval solution is left out of both sets.

Dev takes PER_BAND tasks per step band, a third from each family (hand-written
benchmarks, CodeI/O, KodCode) in sha1(id) order, a short family's share going
to the others in turn. Training is every other task whose source solution gave
no dev task. Values of the world-v3 dev solutions are not here: they can only
ever be dev (checkpoints/trace-values-20261207).
"""

import ast
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wandering_light import corpus_hub  # noqa: E402
from wandering_light.stack_machine import Config, format_stack  # noqa: E402
from wandering_light.stack_pbe import (  # noqa: E402
    Task,
    assign_task_hash_split,
    to_stack,
    to_value,
)

NAME = "stack_pbe_traced_v1"
OUT = ROOT / "wandering_light/evals/data" / NAME
REPO_ID = "abhishekraok/wandering-light-stack-pbe-traced-v1"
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
UPSTREAM = {
    "hand-written": "MBPP (CC BY 4.0), CodeARC (Apache-2.0), LeetCodeDataset (Apache-2.0)",
    "codeio": "hkust-nlp/CodeIO-PyEdu-Reasoning-Raw@413a78caa01e634318ef8aa0e84f5ff242f25807, ODC-By",
    "kodcode": "KodCode/KodCode-V1@97d81f0695ddd7c5c02bfe16436db9a17a4a21e5, CC BY-NC 4.0",
}


def band(steps):
    return next(name for name, lo, hi in BANDS if lo <= steps <= hi)


def key(expr, args):
    """The expression with bound variables renamed, plus the argument types."""
    tree, names = ast.parse(expr, mode="eval"), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.setdefault(n.id, f"_v{len(names)}")
        if isinstance(n, ast.Lambda):
            for a in n.args.args:
                names.setdefault(a.arg, f"_v{len(names)}")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in names:
            n.id = names[n.id]
        if isinstance(n, ast.arg) and n.arg in names:
            n.arg = names[n.arg]
    return (
        ast.unparse(tree)
        + " | "
        + ",".join("list" if isinstance(a, list) else "int" for a in args)
    )


def order(t):
    return hashlib.sha1(t["id"].encode()).hexdigest()


def carve(tasks, eval_keys):
    """(dev, train, left out as eval values, siblings dropped) from graded task rows."""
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
    parents = {t["parent"] for t in dev.values()}
    train = {
        k: t for k, t in distinct.items() if k not in dev and t["parent"] not in parents
    }
    return dev, train, dropped, len(distinct) - len(dev) - len(train)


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


def write(split, tasks):
    path = OUT / f"{NAME}_{split}.jsonl.gz"
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        for t in tasks:
            row = json.dumps(asdict(payload_row(t, split)), sort_keys=True)
            fh.write((row + "\n").encode())
    return {
        "path": path.name,
        "records": len(tasks),
        "solutions": len({t["parent"] for t in tasks}),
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

    eval_keys = {key(t["expr"], t["examples"][0]["args"]) for t in read("world-eval")}
    fit_keys = {key(t["expr"], t["examples"][0]["args"]) for t in read("world-fit")}
    dev, train, dropped, siblings = carve(
        [t for g in FAMILY for t in read(g)], eval_keys
    )
    OUT.mkdir(parents=True, exist_ok=True)
    traced = {
        g: [json.loads(line) for line in (run / f"traced-{g}.jsonl").open()]
        for g in FAMILY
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
            "traced_at_commit": (run / "trace-commit.txt").read_text().strip()
            if (run / "trace-commit.txt").exists()
            else None,
            "upstream": UPSTREAM,
            "raw": sums.read_text().splitlines() if sums.exists() else None,
            "inputs": {
                name: digest(name)
                for name in (
                    "sources.jsonl",
                    *(
                        f"graded-{g}.jsonl"
                        for g in (*FAMILY, "world-eval", "world-fit")
                    ),
                )
            },
        },
        "config": {
            "per_band": PER_BAND,
            "shown": SHOWN,
            "bands": [b[0] for b in BANDS],
            "input_seed": 17,
            "passing_calls_per_solution": 40,
        },
        "splits": {
            "dev": write("dev", list(dev.values())),
            "train": write("train", list(train.values())),
        },
        "counts": {
            "tasks": len(dev) + len(train),
            "by_band_and_family": {
                "dev": counts(dev.values()),
                "train": counts(train.values()),
            },
            "solutions_traced": {g: len(rows) for g, rows in traced.items()},
            "values_traced": {
                g: sum(r.get("tasks", 0) for r in rows) for g, rows in traced.items()
            },
            "values_graded": {
                g: sum(r.get("graded", 0) for r in rows) for g, rows in traced.items()
            },
            "left_out_as_a_world_v3_eval_value": dict(
                Counter(FAMILY[t["group"]] for t in dropped.values())
            ),
            "left_out_as_sharing_a_solution_with_a_dev_task": siblings,
            "also_a_world_v3_training_half_value": {
                "dev": sum(k in fit_keys for k in dev),
                "train": sum(k in fit_keys for k in train),
            },
        },
    }
    path = OUT / corpus_hub.MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
    corpus_hub.verify_corpus_files(OUT)
    print(json.dumps({k: manifest[k] for k in ("splits", "counts")}, indent=1))
    if "--publish" in sys.argv[2:]:
        revision = corpus_hub.publish_corpus(
            OUT,
            repo_id=REPO_ID,
            private=True,
            extra_files=[OUT / "README.md"],
            commit_message=f"Publish {NAME}",
        )
        corpus_hub.verify_published_corpus(OUT, repo_id=REPO_ID, revision=revision)
        corpus_hub.record_hub_location(OUT, repo_id=REPO_ID, revision=revision)
        print(f"published {REPO_ID} @ {revision} (private)")


if __name__ == "__main__":
    main()
