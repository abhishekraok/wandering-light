"""Data for the Traced Values Atlas, the owner-facing map of stack_pbe_traced_v1.

    cd ~/repos/wandering-light
    uv run python experiments/traced_values/atlas.py checkpoints/traced-values-20261207 [RESULT.json]
        # -> RUN/atlas/index.html (a copy of atlas.html), RUN/atlas/data/{map,c000,c001,...}.json

Publish RUN/atlas as one artifact (the URL is in docs/STATUS.md, Where things
live); republish to that URL, never a second copy. RESULT.json is the dev
baseline from `python -m wandering_light.solve`; without it no task is marked.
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
    solution_groups,
)

CHUNK, SHOWN, HELD = 120, 6, 6


def show(value):
    """A value as text: JSON numbers past 2**53 would not survive the browser."""
    if isinstance(value, list):
        return "[" + ", ".join(show(v) for v in value) + "]"
    text = str(value) if abs(value) < 10**30 else f"<{len(str(abs(value)))}-digit int>"
    return text


def main():
    run = Path(sys.argv[1]).resolve()
    result = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else None
    verdict = {r["behaviour"]: r for r in result["rows"]} if result else {}
    stale = bool(result) and result["tasks_sha256"] != tasks_digest(
        OUT / f"{NAME}_dev.jsonl.gz"
    )
    if stale:
        print(
            "CAVEAT: the result was scored on a different dev payload than the one here"
        )
    split = {
        t.behaviour: s
        for s in ("dev", "train")
        for t in load(OUT / f"{NAME}_{s}.jsonl.gz")
    }
    graded = {
        g: [json.loads(line) for line in (run / f"graded-{g}.jsonl").open()]
        for g in FAMILY
    }
    # carve.py's world-v3 eval keys: their expressions and those that reproduce one
    eval_keys = set(json.loads((run / "world-v3-keys.json").read_text())["world-eval"])
    rows = [t for g in FAMILY for t in graded[g]]
    by_parent = defaultdict(list)
    for t in rows:
        t["key"] = key(t["expr"], t["examples"][0]["args"])
        by_parent[t["parent"]].append(t)
    names = [name for name, _, _ in BANDS]
    tasks = sorted(
        (t for t in rows if t["id"] in split),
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
    groups = solution_groups(sources)
    held = {groups[t["parent"]] for t in tasks if split[t["id"]] == "dev"}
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
        if t["key"] in eval_keys:
            return ["eval", -1]
        if t["key"] in kept:
            return ["same", kept[t["key"]]]
        return ["sibling" if groups[t["parent"]] in held else "wdev", -1]

    def solved(t):
        r = verdict.get(t["id"])
        if split[t["id"]] != "dev" or r is None:
            return -1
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
                "baseline": result
                and {**result["summary"], "commit": result["commit"], "stale": stale},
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
