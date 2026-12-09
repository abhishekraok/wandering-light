"""Data for the Traced Values Atlas, the owner-facing map of stack_pbe_traced_v1.

    cd ~/repos/wandering-light
    uv run python experiments/traced_values/atlas.py checkpoints/traced-values-20261207 RUN/best-dev.json
        # -> RUN/atlas/index.html (a copy of atlas.html), RUN/atlas/data/{map,c000,...}.json

It shows `sample()`: 20 dev tasks per band, with the baseline's verdict (the
RESULT.json from `python -m wandering_light.solve`) and, once `beams.py` has
run, what the baseline beam did on each. Publish RUN/atlas as one artifact (the
URL is in docs/STATUS.md, Where things live); republish to that URL, never a
second copy.
"""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from wandering_light.solve import tasks_digest  # noqa: E402
from wandering_light.stack_pbe import load  # noqa: E402

sys.path.insert(0, str(HERE))
from carve import (  # noqa: E402
    BANDS,
    FAMILIES,
    FAMILY,
    NAME,
    OUT,
    band,
    key,
)

CHUNK, SHOWN, HELD = 120, 6, 6
# The atlas shows a sample of dev, not the whole set: 20 tasks per band, up to
# 5 of them ones the baseline solved, the rest unsolved and spread over the
# three families. PINNED tasks are always in (the owner asked about this one).
PER_BAND, SOLVED, SEED = 20, 5, 0
PINNED = ("kodcode-Filter_38770_I@3",)
DEBUGGER = "http://127.0.0.1:8010"


def file_sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recorded(path):
    """The complete rows of a JSONL file; a torn last line (an interrupted
    append) is dropped, and the file is cut back to the complete rows."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    rows = []
    for n, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
            print(f"CAVEAT: dropped a torn last line of {path.name}")
            path.write_text("".join(lines[:n]))
            return rows
    if lines and not lines[-1].endswith("\n"):  # whole, but its newline unwritten
        with path.open("a") as handle:
            handle.write("\n")
    return rows


def sample(dev, rows):
    """Dev payload indices for the atlas, in band order.

    `dev` is the loaded dev payload, `rows` the baseline's result rows.
    """
    import random

    solved = {r["behaviour"] for r in rows if r["solved"]}
    rng = random.Random(SEED)
    picked = []
    for _name, low, high in BANDS:
        pool = [i for i, t in enumerate(dev) if low <= int(t.tags[3][6:]) <= high]
        rng.shuffle(pool)
        take = [i for i in pool if dev[i].behaviour in PINNED]
        room = SOLVED - sum(dev[i].behaviour in solved for i in take)
        take += [i for i in pool if dev[i].behaviour in solved and i not in take][
            : max(room, 0)
        ]
        rest = {
            f: [
                i
                for i in pool
                if i not in take
                and dev[i].behaviour not in solved
                and dev[i].tags[2] == f
            ]
            for f in FAMILIES
        }
        while len(take) < PER_BAND and any(rest.values()):
            for f in FAMILIES:
                if rest[f] and len(take) < PER_BAND:
                    take.append(rest[f].pop())
        picked += take
    return picked


def show(value):
    """A value as text: JSON numbers past 2**53 would not survive the browser."""
    if isinstance(value, list):
        return "[" + ", ".join(show(v) for v in value) + "]"
    text = str(value) if abs(value) < 10**30 else f"<{len(str(abs(value)))}-digit int>"
    return text


def main():
    run = Path(sys.argv[1]).resolve()
    result = json.loads(Path(sys.argv[2]).read_text())
    verdict = {r["behaviour"]: r for r in result["rows"]}
    stale = result["tasks_sha256"] != tasks_digest(OUT / f"{NAME}_dev.jsonl.gz")
    if stale:
        print(
            "CAVEAT: the result was scored on a different dev payload than the one here"
        )
    split = {
        t.behaviour: s
        for s in ("dev", "train")
        for t in load(OUT / f"{NAME}_{s}.jsonl.gz")
    }
    dev = load(OUT / f"{NAME}_dev.jsonl.gz")
    chosen = {dev[i].behaviour: i for i in sample(dev, result["rows"])}
    beams = {b["id"]: b for b in recorded(run / "atlas-beams.jsonl")}
    baseline_sha = file_sha256(Path(sys.argv[2]))
    # the bytes this build reads, in the manifest's "sha256:<hex>" form
    dev_sha = "sha256:" + file_sha256(OUT / f"{NAME}_dev.jsonl.gz")

    def beam_of(behaviour):
        """A recorded trace, with a caveat when its inputs differ from this build's."""
        b = beams.get(behaviour)
        if b is None:
            return None
        stale = []
        if b.get("dev_sha256") != dev_sha:
            stale.append("it was recorded on a different dev payload")
        if b.get("baseline_sha256") != baseline_sha:
            stale.append("it was compared with a different baseline file")
        return {**b, "stale": stale}

    graded = {
        g: [json.loads(line) for line in (run / f"graded-{g}.jsonl").open()]
        for g in FAMILY
    }
    # why carve.py put each distinct expression where it is
    reasons = json.loads((run / "carve-keys.json").read_text())
    rows = [t for g in FAMILY for t in graded[g]]
    by_parent = defaultdict(list)
    for t in rows:
        t["key"] = key(t["expr"], t["examples"][0]["args"])
        by_parent[t["parent"]].append(t)
    names = [name for name, _, _ in BANDS]
    tasks = sorted(
        (t for t in rows if t["id"] in chosen),
        key=lambda t: (
            names.index(band(t["steps"])),
            split[t["id"]],
            FAMILIES.index(FAMILY[t["group"]]),
            t["steps"],
            len(t["expr"]),
            t["id"],
        ),
    )
    index = {t["id"]: i for i, t in enumerate(tasks)}
    kept = {t["key"]: i for i, t in enumerate(tasks)}
    parents = {t["parent"] for t in tasks}
    sources = [json.loads(line) for line in (run / "sources.jsonl").open()]
    solutions = {s["id"]: s for s in sources if s["id"] in parents}
    funnel = {
        r["id"]: r.get("funnel")
        for g in FAMILY
        for r in map(json.loads, (run / f"traced-{g}.jsonl").open())
        if r["id"] in parents
    }

    def status(t):
        """Where one graded value of a solution went: its split, or why it was left out."""
        if t["id"] in index:
            return [split[t["id"]], index[t["id"]]]
        if t["id"] in split:  # in the set, not in the atlas's sample
            return [split[t["id"]], -1]
        why = reasons.get(t["key"])
        if why in ("dev", "train"):
            return ["same", kept.get(t["key"], -1)]
        return [{"eval": "eval", "sibling": "sibling"}.get(why, "wdev"), -1]

    def solved(t):
        r = verdict.get(t["id"])
        if split[t["id"]] != "dev":
            return -1
        if r is None:  # a dev task this baseline file has no row for
            return -2
        if r["solved"]:
            return 2 if r["source"] == "library" else 1
        return 3 if r["shown_fit"] else 0

    light = [
        {
            "id": t["id"],
            "s": int(split[t["id"]] == "train"),
            "b": names.index(band(t["steps"])),
            "n": t["steps"],
            "f": FAMILIES.index(FAMILY[t["group"]]),
            "src": t["source"],
            "e": t["expr"],
            "k": t["key"].rsplit(" | ", 1)[1],
            "v": solved(t),
            "pl": len((verdict.get(t["id"]) or {}).get("program") or ()),
            "ix": chosen[t["id"]],
            "lib": (verdict.get(t["id"]) or {}).get("source") == "library",
        }
        for t in tasks
    ]
    out = run / "atlas"
    (out / "data").mkdir(parents=True, exist_ok=True)
    for old in (out / "data").glob("c*.json"):
        old.unlink()
    for c in range(0, len(tasks), CHUNK):
        part, sols = {}, {}
        for i, t in enumerate(tasks[c : c + CHUNK], c):
            ex, r = t["examples"], verdict.get(t["id"]) or {}
            part[i] = {
                "ex": [
                    [[show(a) for a in e["args"]], show(e["out"])]
                    for e in ex[: SHOWN + HELD]
                ],
                "total": len(ex),
                "p": t["parent"],
                "line": t["line"],
                "text": t["text"],
                "prog": r.get("program"),
                "term": r.get("termination"),
                "beam": beam_of(t["id"]),
            }
            s = solutions[t["parent"]]
            sols[t["parent"]] = {
                "entry": s["entry"],
                "code": s["solution"].replace("\r\n", "\n"),
                "funnel": funnel.get(t["parent"]),
                "vals": [
                    [
                        v["expr"],
                        v["steps"],
                        v["line"],
                        [show(a) for a in v["examples"][0]["args"]],
                        show(v["examples"][0]["out"]),
                        *status(v),
                    ]
                    for v in sorted(
                        by_parent[t["parent"]], key=lambda v: (v["steps"], v["id"])
                    )
                ],
            }
        (out / "data" / f"c{c // CHUNK:03d}.json").write_text(
            json.dumps({"tasks": part, "sols": sols}, separators=(",", ":"))
        )
    manifest = json.loads((OUT / "manifest.json").read_text())
    (out / "data" / "map.json").write_text(
        json.dumps(
            {
                "name": NAME,
                "bands": names,
                "families": FAMILIES,
                "chunk": CHUNK,
                "shown": SHOWN,
                "counts": manifest["counts"],
                "splits": manifest["splits"],
                "commit": manifest["provenance"]["commit"],
                "baseline": {
                    **result["summary"],
                    "commit": result["commit"],
                    "stale": stale,
                },
                "sample": {
                    "per_band": PER_BAND,
                    "solved_cap": SOLVED,
                    "seed": SEED,
                    "dev": len(dev),
                    "solutions": len(parents),
                },
                "debugger": DEBUGGER,
                "tasks": light,
            },
            separators=(",", ":"),
        )
    )
    shutil.copy(HERE / "atlas.html", out / "index.html")
    size = sum(p.stat().st_size for p in (out / "data").iterdir())
    print(
        f"{len(tasks)} tasks, {len(list((out / 'data').iterdir()))} files, {size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
