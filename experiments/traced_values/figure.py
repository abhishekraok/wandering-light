"""The traced dev set's baseline and what is left for training, by Python steps.

cd ~/repos/wandering-light
uv run python experiments/traced_values/figure.py RESULT.json reports/traced-values-20261207
    # RESULT.json: `python -m wandering_light.solve ..._dev.jsonl.gz --json RESULT.json`
    # -> figure.png, ladder.json
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wandering_light.solve import tasks_digest  # noqa: E402
from wandering_light.stack_pbe import load  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carve import BANDS, FAMILIES, NAME, OUT, band  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
XLABEL = "Python steps to compute the value from the arguments"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(XLABEL, fontsize=10, color=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main():
    result = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    rows = {r["behaviour"]: r for r in result["rows"]}
    sets = {s: load(OUT / f"{NAME}_{s}.jsonl.gz") for s in ("dev", "train")}
    same = result["tasks_sha256"] == tasks_digest(OUT / f"{NAME}_dev.jsonl.gz")
    if not same:
        print(
            "CAVEAT: the result was scored on a different dev payload than the one here"
        )
    unscored = sum(t.behaviour not in rows for t in sets["dev"])
    if unscored:
        print(f"CAVEAT: {unscored} dev tasks have no verdict: left out of the rates")

    def where(split, name, family=None):  # dev: only the tasks with a verdict
        return [
            t
            for t in sets[split]
            if band(int(t.tags[3].removeprefix("steps-"))) == name
            and family in (None, t.tags[2])
            and (split == "train" or t.behaviour in rows)
        ]

    def solved(tasks, source=None):
        return sum(
            bool(r := rows.get(t.behaviour))
            and r["solved"]
            and source in (None, r["source"])
            for t in tasks
        )

    names = [name for name, _, _ in BANDS]
    ladder = {
        "result": Path(sys.argv[1]).name,
        "tasks_sha256": result["tasks_sha256"],
        "scored_on_this_payload": same,
        "dev_tasks_without_a_verdict": unscored,
        "commit": result["commit"],
        "dirty": result["dirty"],
        "checkpoint": result["checkpoint"],
        "summary": result["summary"],
        "bands": {
            name: {
                "solved": solved(where("dev", name)),
                "dev": len(where("dev", name)),
                "from_library": solved(where("dev", name), "library"),
                "by_family": {
                    f: [solved(where("dev", name, f)), len(where("dev", name, f))]
                    for f in FAMILIES
                },
                "train": len(where("train", name)),
            }
            for name in names
        },
    }
    bands = ladder["bands"]
    ticks = [name.replace("-", "\N{EN DASH}") for name in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    rates = [100 * bands[n]["solved"] / max(bands[n]["dev"], 1) for n in names]
    left.bar(ticks, rates, width=0.5, color=BLUE, zorder=2)
    for x, n, rate in zip(ticks, names, rates, strict=True):
        left.text(
            x,
            rate + 2,
            f"{bands[n]['solved']}/{bands[n]['dev']}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )
    left.set_ylim(0, 100)
    left.set_yticks([0, 25, 50, 75, 100])
    left.set_ylabel("% solved by the pinned recipe", fontsize=10, color=MUTED)
    total = sum(b["solved"] for b in bands.values())
    scored = sum(b["dev"] for b in bands.values())
    style(left, f"Dev set: {total} of {scored} solved")
    counts = [bands[n]["train"] for n in names]
    right.bar(ticks, counts, width=0.5, color=BLUE, zorder=2)
    for x, n in zip(ticks, counts, strict=True):
        right.text(
            x,
            n + max(counts) * 0.02,
            f"{n:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )
    right.set_ylim(0, max(counts) * 1.15)
    right.set_ylabel("distinct graded tasks", fontsize=10, color=MUTED)
    style(right, f"Left for training: {len(sets['train']):,} tasks")
    fig.suptitle(
        f"A {len(sets['dev'])}-task dev set graded by Python steps, "
        "with the rest of the traced tasks left for training"
        + ("" if same else "  (CAVEAT: scored on another payload)"),
        x=0.01,
        ha="left",
        fontsize=13,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figure.png", facecolor="white")
    (out / "ladder.json").write_text(json.dumps(ladder, indent=1) + "\n")
    print(json.dumps(bands))


main()
