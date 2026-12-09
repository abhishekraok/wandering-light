"""Carve a locked test split out of stack_pbe_traced_v1's training split (owner, 2026-12-08).

    cd ~/repos/wandering-light
    uv run python experiments/traced_values/carve_test.py checkpoints/traced-values-20261207 \
        checkpoints/traced-values-20261207/payloads-final-carve \
        checkpoints/traced-values-20261207/payloads-test-carve [--publish]

Test takes TEST_PER_BAND training tasks per step band, a third from each family,
in sha1(id) order: carve.py's rule for dev, applied to what dev left. Every other
training task that shares a source solution with a test task leaves training too,
as dev's siblings did. What remains is the new training split; dev is copied
unchanged. Test is for confirming a claimed result once: nothing tunes on it or
trains on it.

--publish copies the three splits into wandering_light/evals/data/stack_pbe_traced_v1,
rewrites its manifest and card for them, and uploads them to the private Hub
dataset as a new revision (carve.py's own --publish does the same for dev and
train). Revisions before this one keep the 2,867-task training split.
"""

import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carve import (
    BANDS,
    FAMILIES,
    FAMILY,
    NAME,
    OUT,
    REPO_ID,
    band,
    git,
    order,
    solution_groups,
)

from wandering_light import corpus_hub

TEST_PER_BAND = 50


def take(pool, per_band):
    """carve.carve's dev selection: per band, a third from each family, in pool order."""
    chosen = []
    for name, _, _ in BANDS:
        pools = {
            f: [t for t in pool if band(t["steps"]) == name and FAMILY[t["group"]] == f]
            for f in FAMILIES
        }
        n = {
            f: min(
                per_band // len(FAMILIES) + (i < per_band % len(FAMILIES)),
                len(pools[f]),
            )
            for i, f in enumerate(FAMILIES)
        }
        while sum(n.values()) < per_band and any(
            n[f] < len(pools[f]) for f in FAMILIES
        ):
            for f in FAMILIES:
                if sum(n.values()) < per_band and n[f] < len(pools[f]):
                    n[f] += 1
        for f in FAMILIES:
            chosen += pools[f][: n[f]]
    return chosen


def rows(path):
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh]


def write(path, payload):
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        for row in payload:
            fh.write((json.dumps(row, sort_keys=True) + "\n").encode())
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "records": len(payload),
        "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run, carved, out = (Path(a).resolve() for a in sys.argv[1:4])
    graded = {
        t["id"]: t
        for g in FAMILY
        for t in map(json.loads, (run / f"graded-{g}.jsonl").open())
    }
    groups = solution_groups(map(json.loads, (run / "sources.jsonl").open()))
    train_path = carved / f"{NAME}_train.jsonl.gz"
    train = rows(train_path)
    meta = [graded[r["behaviour"]] for r in train]
    pool = sorted(meta, key=lambda t: (FAMILIES.index(FAMILY[t["group"]]), order(t)))
    test = {t["id"] for t in take(pool, TEST_PER_BAND)}
    held = {groups.get(graded[i]["parent"], graded[i]["parent"]) for i in test}
    sibling = {
        t["id"]
        for t in meta
        if t["id"] not in test and groups.get(t["parent"], t["parent"]) in held
    }
    out.mkdir(parents=True, exist_ok=True)
    splits = {
        "test": write(
            out / f"{NAME}_test.jsonl.gz",
            [r | {"split": "test"} for r in train if r["behaviour"] in test],
        ),
        "train": write(
            out / f"{NAME}_train.jsonl.gz",
            [r for r in train if r["behaviour"] not in test | sibling],
        ),
    }
    shutil.copyfile(carved / f"{NAME}_dev.jsonl.gz", out / f"{NAME}_dev.jsonl.gz")
    splits["dev"] = {
        "path": f"{NAME}_dev.jsonl.gz",
        "bytes": (out / f"{NAME}_dev.jsonl.gz").stat().st_size,
        "records": len(rows(out / f"{NAME}_dev.jsonl.gz")),
        "sha256": digest(out / f"{NAME}_dev.jsonl.gz"),
    }

    def by_band(ids):
        c = Counter((band(graded[i]["steps"]), FAMILY[graded[i]["group"]]) for i in ids)
        return {b: {f: c[b, f] for f in FAMILIES} for b, _, _ in BANDS}

    record = {
        "command": __doc__.split("\n\n")[1].strip(),
        "rule": __doc__.split("\n\n")[2].strip(),
        "script_sha256": digest(Path(__file__)),
        "test_per_band": TEST_PER_BAND,
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "inputs": {
            "train": digest(train_path),
            "dev": digest(carved / f"{NAME}_dev.jsonl.gz"),
            "sources.jsonl": digest(run / "sources.jsonl"),
        },
        "splits": splits,
        "left_out_of_training_as_sharing_a_solution_with_a_test_task": len(sibling),
        "by_band_and_family": {"test": by_band(test), "siblings": by_band(sibling)},
        "test_ids": sorted(test),
        "sibling_ids": sorted(sibling),
    }
    (out / "test-carve.json").write_text(json.dumps(record, indent=1) + "\n")
    if "--publish" in sys.argv[4:]:
        kept = {r["behaviour"] for r in train} - test - sibling
        publish(out, record, by_band(kept))
    print(
        json.dumps(
            {
                k: record[k]
                for k in (
                    "splits",
                    "left_out_of_training_as_sharing_a_solution_with_a_test_task",
                    "by_band_and_family",
                )
            },
            indent=1,
        )
    )


def publish(out, record, train_by_band):
    """Put the three splits in the tracked corpus directory and publish them."""
    from huggingface_hub import HfApi

    manifest = json.loads((OUT / corpus_hub.MANIFEST_NAME).read_text())
    if manifest["splits"]["dev"]["sha256"] != record["splits"]["dev"]["sha256"]:
        print("CAVEAT: dev differs from the tracked manifest's dev")
    old_train = manifest["splits"]["train"]["records"]
    for entry in record["splits"].values():
        shutil.copyfile(out / entry["path"], OUT / entry["path"])
    manifest.pop("hub", None)
    manifest["splits"] = {s: record["splits"][s] for s in ("dev", "train", "test")}
    manifest["config"]["test_per_band"] = TEST_PER_BAND
    counts = manifest["counts"]
    sibling = record["left_out_of_training_as_sharing_a_solution_with_a_test_task"]
    counts["by_band_and_family"]["train"] = train_by_band
    counts["by_band_and_family"]["test"] = record["by_band_and_family"]["test"]
    counts["left_out_of_training_as_sharing_a_solution_with_a_test_task"] = sibling
    counts["tasks"] = sum(e["records"] for e in manifest["splits"].values())
    # carve.py counted this over the training split before the test carve; recounting
    # it per split needs carve.py's world-v3 checks rerun
    fit = counts["also_a_world_v3_fit_task"]
    fit[f"train before the test carve ({old_train} tasks)"] = fit.pop("train")
    manifest["test_carve"] = {
        "generator": "experiments/traced_values/carve_test.py",
        **{k: record[k] for k in ("command", "rule", "script_sha256", "commit")},
        "dirty": record["dirty"],
        "inputs": record["inputs"],
        "test_ids_and_siblings": "test-carve.json in the run's payloads-test-carve",
    }
    (OUT / corpus_hub.MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8"
    )
    corpus_hub.verify_corpus_files(OUT)
    if not HfApi().dataset_info(REPO_ID).private:
        sys.exit(f"{REPO_ID} is public: a push is a release (owner's call)")
    revision = corpus_hub.publish_corpus(
        OUT,
        repo_id=REPO_ID,
        private=True,
        extra_files=[OUT / "README.md"],
        commit_message=f"Add a locked test split to {NAME}",
    )
    corpus_hub.verify_published_corpus(OUT, repo_id=REPO_ID, revision=revision)
    corpus_hub.record_hub_location(OUT, repo_id=REPO_ID, revision=revision)
    print(f"published {REPO_ID} @ {revision} (private)")


if __name__ == "__main__":
    main()
