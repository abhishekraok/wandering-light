"""Hold out half of `stack_pbe_world_v3`'s train split as a dev set.

The 44 eval tasks are not to be tuned against (owner, 2026-09-22). On
2026-12-06 the owner allowed up to half of train as a dev set that agents may
tune on. This writes that choice down as a list of behaviour ids; the
published payload is untouched, so every earlier number still names the same
train split. `fit` below is what is left of train.

The rule, in order:

1. Behaviours that share a program or a skeleton (`stack_pbe.skeleton`) form
   one group and stay on one side.
2. A group stays in fit if any member's program or skeleton is in `stack_pbe_v4`
   train or among the staged v4 witnesses, since policies trained there have
   seen that shape.
3. The remaining groups are stratified by source (the id's prefix) and by
   witness length in `mark-28` ops (1-20, 21-100, 101+). A group counts in
   its first member's stratum. Within a stratum, groups are ordered by a
   salted hash and taken for dev while that stratum's budget, half its
   behaviours, lasts. So dev is at most half of train; a stratum can land a
   few either side of half when a group spans strata, and the manifest
   records the counts as they fell.

Run from the repository root::

    uv run python experiments/world_behaviours/dev_split.py            # check
    uv run python experiments/world_behaviours/dev_split.py --write    # manifest
    uv run python experiments/world_behaviours/dev_split.py --payloads DIR
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wandering_light import corpus_hub  # noqa: E402
from wandering_light.stack_pbe import Task, load, skeleton  # noqa: E402

DATA = REPO / "wandering_light" / "evals" / "data"
WORLD = DATA / "stack_pbe_world_v3"
V4 = DATA / "stack_pbe_v4"
STAGED = REPO / "experiments" / "staged_witnesses" / "v4.jsonl"
MANIFEST = WORLD / "dev_split_v1.json"
SALT = "world-dev-split-v1"
BANDS = ((1, 20), (21, 100), (101, None))


def band(length: int) -> str:
    for low, high in BANDS:
        if high is None or length <= high:
            return f"{low}+" if high is None else f"{low}-{high}"
    raise ValueError(length)


def source(behaviour: str) -> str:
    return behaviour.split("-", 1)[0]


def shape(task: Task) -> str:
    return task.skeleton or skeleton(task.program)


def groups(tasks: list[Task]) -> list[list[Task]]:
    """Behaviours joined whenever two share a program or a skeleton."""
    parent = {t.behaviour: t.behaviour for t in tasks}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen: dict[tuple[str, str], str] = {}
    for task in tasks:
        for key in (("program", " ".join(task.program)), ("skeleton", shape(task))):
            if key in seen:
                parent[find(task.behaviour)] = find(seen[key])
            else:
                seen[key] = task.behaviour
    members: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        members[find(task.behaviour)].append(task)
    return [sorted(g, key=lambda t: t.behaviour) for g in members.values()]


def split(
    world_train: list[Task], seen_programs: set[str], seen_shapes: set[str]
) -> tuple[list[str], dict[str, str]]:
    """The dev ids, and why each pinned behaviour stayed in fit."""
    pinned: dict[str, str] = {}
    free: dict[tuple[str, str], list[list[Task]]] = defaultdict(list)
    for group in groups(world_train):
        reason = None
        for task in group:
            if " ".join(task.program) in seen_programs:
                reason = f"program of {task.behaviour} is in v4 train or staged"
            elif shape(task) in seen_shapes:
                reason = f"skeleton of {task.behaviour} is in v4 train or staged"
            if reason:
                break
        if reason:
            pinned.update({t.behaviour: reason for t in group})
            continue
        head = group[0]
        free[(source(head.behaviour), band(head.length))].append(group)

    stratum_size = Counter((source(t.behaviour), band(t.length)) for t in world_train)
    dev: list[str] = []
    for stratum in sorted(free):
        ordered = sorted(
            free[stratum],
            key=lambda g: hashlib.sha256(
                f"{SALT}:{g[0].behaviour}".encode()
            ).hexdigest(),
        )
        budget = stratum_size[stratum] // 2
        for group in ordered:
            if len(group) <= budget:
                dev.extend(t.behaviour for t in group)
                budget -= len(group)
    return sorted(dev), pinned


def seen_by_v4() -> tuple[set[str], set[str]]:
    programs: set[str] = set()
    for task in load(V4):
        if task.split != "train":
            continue
        programs.add(" ".join(task.program))
        programs.update(" ".join(p) for p in task.alternative_programs)
    for line in STAGED.read_text().splitlines():
        row = json.loads(line)
        programs.update(row[k] for k in ("program", "refused_program") if row.get(k))
    return programs, {skeleton(p.split()) for p in programs}


def ensure(corpus: Path) -> None:
    manifest = json.loads((corpus / "manifest.json").read_text())
    if not all((corpus / s["path"]).exists() for s in manifest["splits"].values()):
        corpus_hub.fetch_corpus(corpus / "manifest.json")


def build() -> dict:
    for corpus in (WORLD, V4):
        ensure(corpus)
    world_manifest = json.loads((WORLD / "manifest.json").read_text())
    train = [t for t in load(WORLD) if t.split == "train"]
    dev, pinned = split(train, *seen_by_v4())
    in_dev = set(dev)
    counts: dict[str, dict[str, int]] = {}
    for task in train:
        key = f"{source(task.behaviour)} {band(task.length)}"
        side = "dev" if task.behaviour in in_dev else "fit"
        counts.setdefault(key, {"dev": 0, "fit": 0})[side] += 1
    return {
        "name": "stack_pbe_world_v3_dev_v1",
        "generator": "experiments/world_behaviours/dev_split.py",
        "rule": (
            "groups sharing a program or skeleton stay together; a group whose "
            "program or skeleton is in stack_pbe_v4 train or the staged v4 "
            "witnesses stays in fit; the rest are stratified by source and "
            "witness length (1-20, 21-100, 101+ mark-28 ops), a group counting "
            "in its first member's stratum, and taken for dev in salted-hash "
            "order while half that stratum's behaviours lasts"
        ),
        "salt": SALT,
        "source": {
            "corpus": world_manifest["corpus"],
            "hub": world_manifest.get("hub"),
            "train": world_manifest["splits"]["train"],
        },
        # The two inputs that decide which groups are pinned to fit.
        "pinned_by": {
            "stack_pbe_v4 train": json.loads((V4 / "manifest.json").read_text())[
                "splits"
            ]["train"]["sha256"],
            str(STAGED.relative_to(REPO)): "sha256:"
            + hashlib.sha256(STAGED.read_bytes()).hexdigest(),
        },
        "train_behaviours": len(train),
        "dev_behaviours": len(dev),
        "fit_behaviours": len(train) - len(dev),
        "pinned_to_fit": len(pinned),
        "counts": dict(sorted(counts.items())),
        "dev": dev,
        "pinned": dict(sorted(pinned.items())),
    }


def dev_ids(manifest: Path = MANIFEST) -> frozenset[str]:
    """The committed dev behaviours. Everything else in world-v3 train is fit."""
    return frozenset(json.loads(manifest.read_text())["dev"])


def write_payloads(directory: Path) -> dict[str, int]:
    """Copy train's rows, unchanged, into a dev and a fit payload."""
    ensure(WORLD)
    world_manifest = json.loads((WORLD / "manifest.json").read_text())
    ids = dev_ids()
    train = WORLD / world_manifest["splits"]["train"]["path"]
    pinned = json.loads(MANIFEST.read_text())["source"]["train"]["sha256"]
    actual = "sha256:" + hashlib.sha256(train.read_bytes()).hexdigest()
    if actual != pinned:
        print(
            f"WARNING: {train.name} is {actual}, not the {pinned} the dev "
            "manifest was built from; these payloads are not the pinned split",
            file=sys.stderr,
        )
    directory.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[str]] = {"dev": [], "fit": []}
    with gzip.open(train, "rt") as handle:
        for line in handle:
            side = "dev" if json.loads(line)["behaviour"] in ids else "fit"
            rows[side].append(line)
    for side, lines in rows.items():
        path = directory / f"stack_pbe_world_v3_{side}.jsonl.gz"
        # mtime=0 and no name, so the same rows always give the same bytes.
        with (
            open(path, "wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
        ):
            out.write("".join(lines).encode())
    return {side: len(lines) for side, lines in rows.items()}


def commit() -> str:
    run = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    # The manifest is what this run writes, so it does not count as dirt.
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", f":!{MANIFEST.relative_to(REPO)}"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return run.stdout.strip() + ("-dirty" if dirty else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the manifest")
    parser.add_argument("--payloads", type=Path, help="write dev and fit payloads here")
    args = parser.parse_args(argv)
    if args.payloads:
        print(write_payloads(args.payloads))
        return 0
    built = build()
    if args.write:
        built["commit"] = commit()
        MANIFEST.write_text(json.dumps(built, indent=2) + "\n")
        print(f"wrote {MANIFEST}")
    elif MANIFEST.exists():
        same = json.loads(MANIFEST.read_text())["dev"] == built["dev"]
        print("manifest matches" if same else "manifest DIFFERS from the rule")
    summary = {k: v for k, v in built.items() if k not in ("dev", "pinned")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
