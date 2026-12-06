"""Read `solve --json` runs on the world-v3 dev payload into one table and figure.

    uv run python experiments/world_behaviours/dev_cells.py RUN_DIR REPORT_DIR

RUN_DIR holds `<cell>-dev.json` files and the dev payload `dev_split.py
--payloads` wrote. Writes `cells.json` and `figure.png` to REPORT_DIR.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.world_behaviours.dev_split import BANDS, band  # noqa: E402
from wandering_light.solve import tasks_digest  # noqa: E402

PAYLOAD = "stack_pbe_world_v3_dev.jsonl.gz"
LABELS = [f"{lo}+" if hi is None else f"{lo}-{hi}" for lo, hi in BANDS]
# Ordinal blue ramp, light to dark.
COLOURS = ["#84b9f3", "#1757ac", "#0e3d7e"]
# `system` keys that describe the pinned checkpoint rather than the search.
PINNED = ("name", "repo_id", "revision", "measured")


def read(run_dir: Path) -> dict:
    payload = run_dir / PAYLOAD
    with gzip.open(payload, "rt") as handle:
        tasks = [json.loads(line) for line in handle]
    sizes = dict.fromkeys(LABELS, 0)
    for task in tasks:
        sizes[band(task["length"])] += 1
    digest = tasks_digest(payload)
    expected = [(t["behaviour"], t["length"]) for t in tasks]
    cells = {}
    for path in sorted(run_dir.glob("*-dev.json")):
        run = json.loads(path.read_text())
        # Bands come from the run's own rows, so a cell from another payload
        # is still read as what it was.
        by_band = dict.fromkeys(LABELS, 0)
        for row in run["rows"]:
            by_band[band(row["length"])] += bool(row["solved"])
        # A run from before `solve` recorded the digest can only be checked
        # by the behaviours and witness lengths in its rows, in solve order:
        # the library carries programs from earlier tasks to later ones.
        recorded = run.get("tasks_sha256")
        same_rows = [(r["behaviour"], r["length"]) for r in run["rows"]] == expected
        if recorded is None:
            check = "ids and lengths" if same_rows else "differs"
        else:
            check = "digest" if recorded == digest else "differs"
        cells[path.name.removesuffix("-dev.json")] = {
            "checkpoint": run["checkpoint"],
            "checkpoint_is_best": run["checkpoint_is_best"],
            # Every cell shares the search settings; the pinned checkpoint's
            # name, revision and benchmark stay only on the cell that loaded it.
            "system": {
                k: v
                for k, v in run["system"].items()
                if run["checkpoint_is_best"] or k not in PINNED
            },
            "commit": run["commit"],
            "dirty": run.get("dirty"),
            "host": run["host"],
            "tasks": len(run["rows"]),
            "tasks_sha256": recorded,
            "payload_check": check,
            "summary": run["summary"],
            "solved_by_band": by_band,
            "solved": sorted(r["behaviour"] for r in run["rows"] if r["solved"]),
        }
    return {
        "payload_rows_sha256": digest,
        "tasks": len(tasks),
        "band_sizes": sizes,
        "cells": cells,
    }


def figure(table: dict, names: dict[str, str], out: Path) -> None:
    # A cell that ran on other rows is not comparable; it stays in cells.json
    # and out of the picture.
    rows = [
        n
        for n in names
        if n in table["cells"] and table["cells"][n]["payload_check"] != "differs"
    ][::-1]
    if not rows:
        out.unlink(missing_ok=True)  # an older chart would contradict cells.json
        print("no named cell ran on this payload: no figure")
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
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
    most = max(sum(table["cells"][n]["solved_by_band"].values()) for n in rows)
    ax.set_xlim(0, max(most * 1.25, 1))
    ax.set_xlabel(f"tasks solved of {table['tasks']}", color="#666666")
    ax.tick_params(axis="x", colors="#666666", length=0)
    ax.tick_params(axis="y", colors="#191919", length=0)
    ax.xaxis.grid(True, color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    sizes = table["band_sizes"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOURS]
    fig.legend(
        handles,
        [f"witness {label} ops ({sizes[label]} tasks)" for label in LABELS],
        frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.91), ncol=3,
        fontsize=9, labelcolor="#191919", borderaxespad=0,
    )  # fmt: skip
    longest = max(table["cells"][n]["solved_by_band"][LABELS[-1]] for n in rows)
    claim = (
        f"no cell solves any of the {sizes[LABELS[-1]]} tasks"
        if longest == 0
        else f"at most {longest} of the {sizes[LABELS[-1]]} tasks solved"
    )
    fig.suptitle(
        f"World-v3 dev split: {claim} with a witness over 100 ops",
        x=0.02, ha="left", fontsize=10.5, color="#191919",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.84))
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
        note = (
            " PAYLOAD DIFFERS, not drawn" if cell["payload_check"] == "differs" else ""
        )
        print(name, cell["solved_by_band"], cell["summary"]["memorised"], note)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
