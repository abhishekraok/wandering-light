"""Table and figure for macro-action-space (#162) from the run directory's JSON.

uv run python reports/macro-arm-20261205/analyse.py [RUN_DIR]
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/home/abhishekrao/repos/wandering-light/checkpoints/macro-arm-20261205")
)
SEEDS = (0, 1, 2)
# (label, run-directory name the cells are filed under, epoch, colour)
ARMS = (
    ("28 ops, epoch 3", "world-arm-20260922", 3, "#257de0"),
    ("161 actions, epoch 5", "macro-arm-20261205", 5, "#f47230"),
)
BUDGET = math.log(64)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def cell(kind: str, name: str, seed: int, epoch: int) -> dict | None:
    if kind == "solve":
        path = RUN / f"solve-{name}-s{seed}-e{epoch}.json"
        return json.loads(path.read_text()) if path.exists() else None
    path = RUN / f"deficit-{name}.json"
    return (
        json.loads(path.read_text()).get(f"s{seed}-e{epoch}") if path.exists() else None
    )


def rows() -> list[dict]:
    out = []
    for label, name, epoch, _ in ARMS:
        for seed in SEEDS:
            solve, deficit = (
                cell("solve", name, seed, epoch),
                cell("deficit", name, seed, epoch),
            )
            if not solve or not deficit:
                continue
            summary = solve["summary"]
            out.append(
                {
                    "arm": label,
                    "seed": seed,
                    "solved": summary["solved"],
                    "tasks": summary["tasks"],
                    "not_run": solve.get("not_run", []),
                    "memorised": summary["memorised"],
                    "max_depth": summary["terminations"].get("max_depth", 0),
                    "task_seconds": round(summary["seconds"]),
                    "wall_seconds": round(summary["wall_seconds"]),
                    "applications": summary["executions"],
                    "fuel": sum(r["fuel"] for r in solve["rows"]),
                    "solve_eval_sha256": eval_digest(solve),
                    "deficit_eval_sha256": eval_digest(deficit),
                    "workers": solve["workers"],
                    "length": deficit["length"]["median"],
                    "per_step": deficit["per_step_deficit"]["median"],
                    "accumulated": deficit["accumulated_deficit"]["median"],
                    "within_budget": deficit["within_budget"],
                    "witnesses": deficit["witnesses"],
                    "top1": deficit["top1_share"],
                    "refused_by_cap": len(deficit.get("refused_by_fuel_cap", [])),
                    "solved_behaviours": sorted(
                        r["behaviour"] for r in solve["rows"] if r["solved"]
                    ),
                }
            )
    return out


def table(data: list[dict]) -> str:
    lines = [
        "| arm | seed | solved | memorised | witness length | deficit per step | "
        "accumulated | within ln 64 | top-1 | summed task s | wall s | workers | "
        "stack applications | fuel charged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['arm']} | {r['seed']} | {r['solved']} of {r['tasks']} | {r['memorised']} | "
        f"{r['length']} | {r['per_step']:.3f} | {r['accumulated']:.1f} | "
        f"{r['within_budget']}/{r['witnesses']} | {r['top1']:.2f} | "
        f"{r['task_seconds']:,} | {r['wall_seconds']:,} | {r['workers']} | "
        f"{r['applications']:,} | {r['fuel']:,} |"
        for r in data
    ]
    return "\n".join(lines) + "\n"


def step_table() -> str:
    """Where the nats go along the witnesses (`step_breakdown.py`; not registered)."""
    kinds = (
        ("base op (28)", lambda s: not s["macro"]),
        ("macro (133)", lambda s: s["macro"]),
        ("macro in 80+ fit tasks", lambda s: s["macro"] and s["train_witnesses"] >= 80),
        ("macro in 20-79", lambda s: s["macro"] and 20 <= s["train_witnesses"] < 80),
        ("macro in 5-19", lambda s: s["macro"] and 5 <= s["train_witnesses"] < 20),
        ("macro in under 5", lambda s: s["macro"] and s["train_witnesses"] < 5),
    )
    lines = [
        "| seed | witness step is a | steps | share of steps | mean nats | "
        "policy's top choice | median rank | share of all nats |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        path = RUN / f"steps-s{seed}-e5.json"
        if not path.exists():
            continue
        steps = json.loads(path.read_text())["steps"]
        total = sum(s["deficit"] for s in steps)
        for label, keep in kinds:
            rows = [s for s in steps if keep(s)]
            nats = [s["deficit"] for s in rows]
            lines.append(
                f"| {seed} | {label} | {len(rows)} | {len(rows) / len(steps):.1%} | "
                f"{mean(nats):.2f} | {sum(n == 0 for n in nats) / len(nats):.1%} | "
                f"{median(s['rank'] for s in rows):.0f} | {sum(nats) / total:.1%} |"
            )
    return "\n".join(lines) + "\n"


def figure(data: list[dict], out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), dpi=160)
    panels = (
        ("solved", "Tasks solved, of 44", None),
        ("accumulated", "Median deficit along the witness, nats", BUDGET),
    )
    width = 0.34
    for ax, (key, title, line) in zip(axes, panels, strict=True):
        for index, (label, _name, _epoch, colour) in enumerate(ARMS):
            cells = [r for r in data if r["arm"] == label]
            values = [r[key] for r in cells]
            xs = [r["seed"] + (index - 0.5) * (width + 0.03) for r in cells]
            ax.bar(xs, values, width, color=colour, label=label, zorder=3)
            for x, value, r in zip(xs, values, cells, strict=True):
                text = (
                    f"{value:.0f}" if key == "solved" or value >= 10 else f"{value:.1f}"
                )
                if key == "solved" and r["tasks"] != 44:
                    text += f" of {r['tasks']}"
                ax.text(x, value, text, ha="center", va="bottom", color=INK, fontsize=9)
        if line is not None:
            ax.axhline(line, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
            ax.set_xlim(-0.5, 3.25)
            ax.text(
                2.45,
                line,
                "beam budget\nln 64 = 4.2",
                color=MUTED,
                fontsize=8,
                va="bottom",
                ha="left",
            )
        else:
            ax.axhline(4, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
            ax.set_xlim(-0.5, 3.25)
            ax.text(
                2.45,
                4,
                "registered\nbar: 4",
                color=MUTED,
                fontsize=8,
                va="bottom",
                ha="left",
            )
            ax.set_ylim(0, max(7, max(r["solved"] for r in data) + 3))
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS])
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    fig.suptitle(
        "World-v3 eval, 44 tasks: macros as actions against the 28-op baseline",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out)


MANIFEST = "wandering_light/evals/data/stack_pbe_world_v3/manifest.json"


def eval_digest(cell: dict) -> tuple[str, str]:
    """The world-v3 eval split a cell ran on, and where that reading comes from.

    A cell written before the driver recorded it has no world-v3 block. For a
    clean one, the manifest as it stood at its recorded commit; otherwise
    unknown, with the committed digest named as a candidate.
    """
    recorded = cell.get("provenance")
    if not recorded:
        return "unknown", "the cell recorded no provenance"
    for block in recorded.get("corpora", []):
        if block["name"] == "stack_pbe_world_v3":
            return block["splits"]["eval"], "cell provenance"
    commit = recorded["commit"]
    shown = subprocess.run(
        ["git", "show", f"{commit}:{MANIFEST}"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode:
        return "unknown", "not recorded, and the cell's commit is not in this checkout"
    digest = json.loads(shown.stdout)["splits"]["eval"]["sha256"]
    if recorded.get("dirty"):
        return (
            "unknown",
            f"not recorded; dirty tree at {commit[:7]}, where it was {digest}",
        )
    return digest, f"manifest at the cell's commit {commit[:7]}"


def caveats(data: list[dict]) -> list[str]:
    """Said in the saved report, never enforced: the cells must share one eval split."""
    stages = ("solve_eval_sha256", "deficit_eval_sha256")
    known = {r[k][0] for r in data for k in stages} - {"unknown"}
    if len(known) < 2:
        return []
    return [
        f"The cells ran on {len(known)} different world-v3 eval splits "
        "(`summary.json`, per cell): the rows are not one comparison."
    ]


def main() -> None:
    data = rows()
    if len(data) != len(ARMS) * len(SEEDS):
        raise SystemExit(f"{len(data)} of {len(ARMS) * len(SEEDS)} cells under {RUN}")
    notes = caveats(data)
    (HERE / "table.md").write_text(table(data) + "".join(f"\n{n}\n" for n in notes))
    by_arm = {
        label: {
            "solved": [r["solved"] for r in data if r["arm"] == label],
            "mean_solved": mean(r["solved"] for r in data if r["arm"] == label),
            "accumulated": [r["accumulated"] for r in data if r["arm"] == label],
        }
        for label, *_ in ARMS
        if any(r["arm"] == label for r in data)
    }
    (HERE / "summary.json").write_text(
        json.dumps(
            {
                "run_dir": str(RUN),
                "arms": by_arm,
                "caveats": notes,
                "cells": data,
            },
            indent=2,
        )
        + "\n"
    )
    (HERE / "steps.md").write_text(step_table())
    figure(data, HERE / "figure.png")
    print(table(data), *notes, sep="\n")


if __name__ == "__main__":
    main()
