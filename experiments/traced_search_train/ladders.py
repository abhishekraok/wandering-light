"""Ladder cells against BEST on a dev set, task by task and by band.

    uv run python experiments/traced_search_train/ladders.py TASKS BEST.json \
        NAME=CELL.json [NAME=CELL.json ...] [--out OUT.json]

Each JSON holds solve ``rows`` (``python -m wandering_light.solve --json`` or
``best_system_cells.py``'s ``timing/<cell>.json``). A task counts when its row
is ``solved`` (held-out graded). Bands are the six step bands when the tasks
carry ``steps-N`` tags (traced) and otherwise witness ops: 20 or fewer,
21-100, over 100 (world-v3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest import NAMES, band, steps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wandering_light.stack_pbe import load

WORLD = ("<=20", "21-100", ">100")


def world_band(length: int) -> str:
    return WORLD[0] if length <= 20 else WORLD[1] if length <= 100 else WORLD[2]


def solved(path: Path) -> set[str]:
    return {r["behaviour"] for r in json.loads(path.read_text())["rows"] if r["solved"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("best", type=Path)
    parser.add_argument("cells", nargs="+", metavar="NAME=CELL.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    tasks = {t.behaviour: t for t in load(args.tasks)}
    traced = any(tag.startswith("steps-") for t in tasks.values() for tag in t.tags)
    names, of = (
        (NAMES, lambda t: band(steps(t)))
        if traced
        else (WORLD, lambda t: world_band(t.length))
    )
    bands = {b: [k for k, t in tasks.items() if of(t) == b] for b in names}
    best = solved(args.best)
    out = {"tasks": str(args.tasks), "best": str(args.best), "cells": {}}
    print(
        f"{'cell':<10} {'solved':>6} {'gain':>5} {'loss':>5} {'net':>5}  by band (net)"
    )
    for spec in ["BEST=" + str(args.best), *args.cells]:
        name, path = spec.split("=", 1)
        cell = solved(Path(path))
        gained, lost = sorted(cell - best), sorted(best - cell)
        by_band = {
            b: {
                "tasks": len(keys),
                "solved": len(cell & set(keys)),
                "net": len(cell & set(keys)) - len(best & set(keys)),
            }
            for b, keys in bands.items()
        }
        out["cells"][name] = {
            "file": path,
            "solved": len(cell),
            "gained": gained,
            "lost": lost,
            "net": len(gained) - len(lost),
            "by_band": by_band,
        }
        row = " ".join(f"{b}:{v['solved']}({v['net']:+d})" for b, v in by_band.items())
        print(
            f"{name:<10} {len(cell):>6} {len(gained):>5} {len(lost):>5} "
            f"{len(gained) - len(lost):>+5}  {row}"
        )
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
