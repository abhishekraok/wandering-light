"""Ladder cells against BEST on a dev set, task by task and by band.

    uv run python experiments/traced_search_train/ladders.py TASKS BEST.json \
        NAME=CELL.json [NAME=CELL.json ...] [--out OUT.json] [--figure OUT.png]

Each JSON holds solve ``rows`` (``python -m wandering_light.solve --json`` or
``best_system_cells.py``'s ``timing/<cell>.json``). A task counts when its row
is ``solved`` (held-out graded). Bands are the six step bands when the tasks
carry ``steps-N`` tags (traced) and otherwise witness ops: 20 or fewer,
21-100, over 100 (world-v3). The figure plots tasks solved against primitive
executions, one line per ladder from BEST: names ``b<N>`` are beam widths,
``d<N>`` depths and ``<N>m`` policy sizes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest import INK, MUTED, NAMES, SERIES, band, plt, steps, style

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wandering_light.stack_pbe import load

WORLD = ("<=20", "21-100", ">100")


def world_band(length: int) -> str:
    return WORLD[0] if length <= 20 else WORLD[1] if length <= 100 else WORLD[2]


def solved(path: Path) -> set[str]:
    return {r["behaviour"] for r in json.loads(path.read_text())["rows"] if r["solved"]}


def executions(path: Path) -> int:
    return sum(r["executions"] for r in json.loads(path.read_text())["rows"])


def ladder(name: str) -> str | None:
    if name[0] in "bd" and name[1:].isdigit():
        return {"b": "beam width", "d": "depth"}[name[0]]
    return "policy size" if name[-1] == "m" and name[:-1].isdigit() else None


def figure(cells, title, out):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    base = cells["BEST"]
    colours = dict(
        zip(("beam width", "depth", "policy size"), SERIES.values(), strict=True)
    )
    for name, colour in colours.items():
        members = [(k, c) for k, c in cells.items() if ladder(k) == name]
        if not members:
            continue
        points = [("BEST", base), *members]
        xs = [c["executions"] / base["executions"] for _, c in points]
        ys = [c["solved"] for _, c in points]
        ax.plot(
            xs,
            ys,
            color=colour,
            marker="o",
            markersize=8,
            linewidth=2,
            label=name,
            zorder=3,
        )
        for (k, c), x, y in zip(points[1:], xs[1:], ys[1:], strict=True):
            ax.annotate(
                f"{k}  {c['net']:+d}",
                (x, y),
                xytext=(6, 8 if name == "depth" else -14),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}x")
    ax.set_xlabel(
        "primitive executions, multiple of BEST's (log scale)", fontsize=9, color=MUTED
    )
    ax.set_ylabel("dev tasks solved (held-out graded)", fontsize=9, color=MUTED)
    style(ax, title)
    ax.set_xlabel(
        "primitive executions, multiple of BEST's (log scale)", fontsize=9, color=MUTED
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("best", type=Path)
    parser.add_argument("cells", nargs="+", metavar="NAME=CELL.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--title", default="Tasks solved against search cost, each ladder from BEST"
    )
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
            "executions": executions(Path(path)),
            "by_band": by_band,
        }
        row = " ".join(f"{b}:{v['solved']}({v['net']:+d})" for b, v in by_band.items())
        print(
            f"{name:<10} {len(cell):>6} {len(gained):>5} {len(lost):>5} "
            f"{len(gained) - len(lost):>+5}  {row}"
        )
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n")
    if args.figure:
        figure(out["cells"], args.title, args.figure)


if __name__ == "__main__":
    main()
