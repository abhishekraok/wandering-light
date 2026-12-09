"""Traced dev against the number of traced training labels, and the gain by band.

    uv run python experiments/traced_expert_train/figure.py READOUT.json OUT.png \
        --labels expert=1337 union=501 r1clean=366 control=0

READOUT.json is `readout.py`'s output with every arm named in ``--labels``.
Left: dev tasks solved by each arm (dots are seeds, the bar is the mean),
placed by how many traced training tasks it was given. Right: each arm's mean
gain over ``control`` in each step band.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "traced_search_train"))
from harvest import GRID, INK, MUTED, NAMES, style  # noqa: E402

# Categorical slots 1-3 of the reference palette; the control is the neutral ink.
COLOR = {"expert": "#257de0", "union": "#f47230", "r1clean": "#00b894"}
LABEL = {
    "expert": "expert witnesses",
    "union": "round two (own search)",
    "r1clean": "round one clean (own search)",
    "control": "control (no traced labels)",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("readout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", nargs="+", required=True, metavar="ARM=N")
    args = parser.parse_args(argv)
    labels = {k: int(v) for k, v in (item.split("=") for item in args.labels)}
    arms = json.loads(args.readout.read_text())["arms"]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    for name, n in labels.items():
        seeds = [s["solved"] for s in arms[name]]
        color = COLOR.get(name, MUTED)
        left.scatter([n] * len(seeds), seeds, s=22, color=color, zorder=4)
        left.plot([n - 25, n + 25], [mean(seeds)] * 2, color=color, lw=2, zorder=3)
        m = mean(seeds)
        left.annotate(
            f"{LABEL[name]}\n{m:.1f} ({m / 6:.1f}%)",
            (n, m),
            xytext=(-34 if n > 1000 else 34, 0),
            textcoords="offset points",
            ha="right" if n > 1000 else "left",
            va="center",
            fontsize=8,
            color=INK,
        )
    left.set_xlim(-60, max(labels.values()) * 1.08)
    style(left, "Dev solved by label count; dots are seeds")
    left.set_xlabel("traced training tasks with a label", fontsize=9, color=MUTED)
    left.set_ylabel("traced dev tasks solved (of 600)", fontsize=9, color=MUTED)

    base = {n: mean(s["by_band"][n] for s in arms["control"]) for n in NAMES}
    treated = [name for name in labels if name != "control"]
    order = [name for name in ("r1clean", "union", "expert") if name in treated]
    width = 0.8 / len(order)
    for j, name in enumerate(order):
        gains = [mean(s["by_band"][n] for s in arms[name]) - base[n] for n in NAMES]
        xs = [i + (j - (len(order) - 1) / 2) * width for i in range(len(NAMES))]
        right.bar(
            xs,
            gains,
            width * 0.92,
            color=COLOR[name],
            label=f"{LABEL[name]} ({labels[name]:,} labels)",
            zorder=3,
        )
    right.axhline(0, color=GRID, lw=1, zorder=2)
    right.set_xticks(range(len(NAMES)), NAMES)
    right.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(right, "Gain over the control by step band (mean of 3 seeds)")
    right.set_ylabel(
        "mean gain over control (of 100 per band)", fontsize=9, color=MUTED
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
