"""Read `solve --json` runs on the world-v3 dev payload into one table and figure.

    uv run python experiments/world_behaviours/dev_cells.py RUN_DIR REPORT_DIR

RUN_DIR holds `<cell>-dev.json` files and the dev payload `dev_split.py
--payloads` wrote. Writes `cells.json` and `figure.png` to REPORT_DIR.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.world_behaviours.dev_split import BANDS, band  # noqa: E402

PAYLOAD = "stack_pbe_world_v3_dev.jsonl.gz"
LABELS = [f"{lo}+" if hi is None else f"{lo}-{hi}" for lo, hi in BANDS]
# Ordinal blue ramp, light to dark; the longest band has no solves to draw.
COLOURS = ["#84b9f3", "#1757ac", "#0e3d7e"]


def read(run_dir: Path) -> dict:
    payload = run_dir / PAYLOAD
    with gzip.open(payload, "rt") as handle:
        tasks = [json.loads(line) for line in handle]
    length = {t["behaviour"]: t["length"] for t in tasks}
    sizes = dict.fromkeys(LABELS, 0)
    for task in tasks:
        sizes[band(task["length"])] += 1
    cells = {}
    for path in sorted(run_dir.glob("*-dev.json")):
        run = json.loads(path.read_text())
        solved = sorted(r["behaviour"] for r in run["rows"] if r["solved"])
        by_band = dict.fromkeys(LABELS, 0)
        for behaviour in solved:
            by_band[band(length[behaviour])] += 1
        cells[path.name.removesuffix("-dev.json")] = {
            "checkpoint": run["checkpoint"],
            "commit": run["commit"],
            "host": run["host"],
            "summary": run["summary"],
            "solved_by_band": by_band,
            "solved": solved,
        }
    return {
        "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
        "tasks": len(tasks),
        "band_sizes": sizes,
        "cells": cells,
    }


def figure(table: dict, names: dict[str, str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    rows = [n for n in names if n in table["cells"]][::-1]
    for y, name in enumerate(rows):
        left = 0
        counts = table["cells"][name]["solved_by_band"]
        for label, colour in zip(LABELS, COLOURS, strict=True):
            if counts[label]:
                ax.barh(y, counts[label], left=left, color=colour, height=0.55,
                        edgecolor="white", linewidth=2)  # fmt: skip
                left += counts[label]
        ax.text(left + 0.2, y, str(left), va="center", color="#191919", fontsize=10)
    ax.set_yticks(range(len(rows)), [names[n] for n in rows])
    ax.set_xlim(0, 14)
    ax.set_xlabel(f"tasks solved of {table['tasks']}", color="#666666")
    ax.tick_params(axis="x", colors="#666666", length=0)
    ax.tick_params(axis="y", colors="#191919", length=0)
    ax.xaxis.grid(True, color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    sizes = table["band_sizes"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOURS[:2]]
    ax.legend(
        handles,
        [f"witness {label} ops ({sizes[label]} tasks)" for label in LABELS[:2]],
        frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
        fontsize=9, labelcolor="#191919", borderaxespad=0.2,
    )  # fmt: skip
    fig.suptitle(
        f"World-v3 dev split: no cell solves any of the {sizes[LABELS[2]]} "
        "tasks with a witness over 100 ops",
        x=0.02, ha="left", fontsize=10.5, color="#191919",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out)


NAMES = {
    "best": "Pinned system (v4 programs), seed 0",
    "staged-s1-e3": "same recipe, seed 1",
    "staged-s2-e3": "same recipe, seed 2",
    "novelty-m2-s0-c3": "Novelty loop (own goals only), start",
    "novelty-m3-control-c3": "novelty loop, 3 cycles later",
}


def main(argv: list[str]) -> int:
    run_dir, report = Path(argv[1]), Path(argv[2])
    report.mkdir(parents=True, exist_ok=True)
    table = read(run_dir)
    (report / "cells.json").write_text(json.dumps(table, indent=2) + "\n")
    figure(table, NAMES, report / "figure.png")
    for name, cell in table["cells"].items():
        print(name, cell["solved_by_band"], cell["summary"]["memorised"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
