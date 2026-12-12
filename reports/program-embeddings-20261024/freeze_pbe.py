"""Materialize the frozen utility sample and fit-only program bank without execution."""

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from wandering_light.program_embedding_artifacts import git_metadata
from wandering_light.program_embedding_data import (
    BehaviorRecord,
    _assign_splits,
    load_records,
    manifest_for,
)
from wandering_light.program_embedding_train import exclude_programs

ROOT = Path.home() / "repos/wandering-light"
RUNS = ROOT / "checkpoints"
CORR = RUNS / "semantic-embeddings-20261031-corrected"
SOURCE = RUNS / "pbe-scale-20261024/corpus-v3/tasks_train.jsonl.gz"
OUT = RUNS / "embedding-pbe-20261211"
SEED = 20261211


def digest(data):
    return hashlib.sha256(data).hexdigest()


def groups(record, prefix):
    # Same components as embedding, plus explicit id/alias edges between snapshots.
    meta = record.provenance
    keys = (record.key, *meta.get("aliases", []))
    edges = [*meta.get("merged_split_groups", []), *("id:" + k for k in keys)]
    return replace(
        record,
        key=prefix + record.key,
        provenance={**meta, "merged_split_groups": edges},
    )


def select(original):
    old = [groups(r, "old:") for r in original]
    pool = []
    with gzip.open(SOURCE) as f:
        for row in map(json.loads, f):
            key = row["behaviour"]
            programs = [row["program"], *row.get("alternative_programs", [])]
            rec = BehaviorRecord(
                key,
                row["tags"][0],
                "",
                [" ".join(p) for p in programs],
                [],
                [],
                [],
                {"split_group": row["tags"][1]},
            )
            pool.append(
                (groups(rec, "new:"), row["length"], digest(f"{SEED}:{key}".encode()))
            )
    _assign_splits(old + [r for r, _, _ in pool])
    blocked = {r.provenance["component"] for r in old}
    chosen = {}
    for stratum in ("short", "random"):
        count = 0
        for line, (r, length, _) in sorted(
            enumerate(pool, 1),
            key=lambda x: x[1][1:] if stratum == "short" else x[1][2],
        ):
            group = r.provenance["component"]
            if group in blocked:
                continue
            chosen[line] = {
                "id": r.key[4:],
                "component": group,
                "stratum": stratum,
                "length": length,
                "line": line,
            }
            blocked.add(group)
            count += 1
            if count == 60:
                break
    with gzip.open(SOURCE) as f:
        tasks = {i: json.loads(line) for i, line in enumerate(f, 1) if i in chosen}
    order = sorted(
        chosen, key=lambda i: digest(f"order:{SEED}:{chosen[i]['id']}".encode())
    )
    return [chosen[i] for i in order], [tasks[i] for i in order]


def freeze():
    lineage = json.loads((CORR / "aligned-s0/provenance.json").read_text())
    original = load_records(ROOT, lineage["extra_task_paths"])
    records, _ = exclude_programs(
        original, lineage["training"]["exclude_program_sha256"]
    )
    data = manifest_for(records, ROOT)
    start = perf_counter()
    fit = [
        r for r in records if r.split == "train" and r.programs and len(r.examples) >= 4
    ]
    bank = sorted(
        {p for r in fit for p in r.programs}, key=lambda p: (len(p.split()), p)
    )
    elapsed = perf_counter() - start
    keys = digest("\n".join(r.key for r in fit).encode())
    print(data["records_digest"], len(fit), keys, len(bank), flush=True)
    chosen, tasks = select(original)
    assert len({t["behaviour"] for t in tasks}) == 120
    for t in tasks:
        assert len(set(t["inputs"])) == 6 and t["held_out_inputs"]
        assert not set(t["inputs"]).intersection(t["held_out_inputs"])
    (OUT / "bank.txt").write_text("\n".join(bank) + "\n")
    (OUT / "tasks.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks)
    )
    info = {
        **git_metadata(Path.cwd()),
        "seed": SEED,
        "wandb_run.url": lineage["wandb_url"],
        "config": {
            "cohort": "60 shortest, 60 hash sample from remaining components, one per component",
            "embedding": lineage["config"],
            "split": data["config"],
        },
        "fit_records": len(fit),
        "train_keys_digest": keys,
        "records_digest": data["records_digest"],
        "same_as_frozen": keys == lineage["train_keys_digest"]
        and data["records_digest"] == lineage["data"]["records_digest"],
        "bank_programs": len(bank),
        "dedup_sort_s": elapsed,
        "embedding_splits": data["counts"],
        "sha256": {
            str(p.relative_to(RUNS)): digest(p.read_bytes())
            for p in (
                SOURCE,
                CORR / "aligned-s0/best.pt",
                CORR / "data-manifest.json",
                OUT / "bank.txt",
                OUT / "tasks.jsonl",
            )
        },
        "tasks": chosen,
    }
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print({k: v for k, v in info.items() if k != "tasks"})


if __name__ == "__main__":
    freeze()
