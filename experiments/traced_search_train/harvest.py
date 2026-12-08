"""What a search over the traced training split found, as training data.

    uv run python experiments/traced_search_train/harvest.py TRAIN.jsonl.gz OUT \
        --solve SOLVE.json [MORE.json ...] [--dev DEV_SOLVE.json DEV.jsonl.gz]

Each SOLVE.json is `python -m wandering_light.solve PAYLOAD --json SOLVE.json`
over some of TRAIN's tasks, perhaps with others: rows join TRAIN's tasks by
``behaviour``, so a solve of an earlier carve can be reused. A library fit of
a program whose search ran on a task outside TRAIN is not counted as found, so
nothing reaches training through a task the carve removed. Writes to OUT:

- ``tasks.jsonl``: every training task whose program passes its held-out
  examples, with that program filled in, one `stack_pbe.Task` per line: the
  ``--new-tasks`` file of `experiments/staged_arms.py`. Programs that fit only
  the shown examples are left out.
- ``harvest.json``: counts by band, family, source and chain, and provenance.
- ``harvest.png``: found programs by band and family, and the train solve
  rate beside the dev baseline's when ``--dev`` is given.

Chains are the tasks one reference solution gives (``behaviour`` is
``<solution id>@<node>``). A pair is nested when one task's expression is an
AST subtree of the other's.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "traced_values"))
from carve import BANDS, FAMILIES, band  # noqa: E402

from wandering_light.solve import tasks_digest  # noqa: E402
from wandering_light.stack_pbe import load  # noqa: E402

NAMES = [name for name, _, _ in BANDS]
# The reference palette's first three categorical slots, and its text and grid inks.
SERIES = {"hand-written": "#257de0", "codeio": "#f47230", "kodcode": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def steps(task) -> int:
    return int(task.tags[3].removeprefix("steps-"))


def solution(task) -> str:
    return task.behaviour.rsplit("@", 1)[0]


def nested(small: str, large: str) -> bool:
    """Whether ``small`` parses to a strict subtree of ``large``."""
    try:
        inner = ast.dump(ast.parse(small, mode="eval").body)
        outer = ast.parse(large, mode="eval").body
    except SyntaxError:
        return False
    return any(ast.dump(node) == inner for node in ast.walk(outer) if node is not outer)


def joined(tasks, results):
    """``(pairs, facts)``: each task with its row, joined by behaviour."""
    rows, origin = {}, {}
    for result in results:
        for row in result["rows"]:
            if row["behaviour"] in rows:
                print(
                    f"CAVEAT: {row['behaviour']} is in two results; the first is kept"
                )
                continue
            rows[row["behaviour"]] = row
            if row["source"] == "search" and row["program"] is not None:
                origin.setdefault(tuple(row["program"]), row["behaviour"])
    names = {t.behaviour for t in tasks}
    facts = {
        "rows_outside_payload": len(set(rows) - names),
        "tasks_without_row": sorted(names - set(rows)),
        "library_fits_found_outside_payload": [],
    }
    pairs = []
    for task in tasks:
        row = rows.get(task.behaviour)
        if row is None:
            continue
        if (
            row["solved"]
            and row["source"] == "library"
            and origin.get(tuple(row["program"])) not in names
        ):
            facts["library_fits_found_outside_payload"].append(task.behaviour)
            row = row | {"solved": False, "shown_fit": False}
        pairs.append((task, row))
    for key in ("tasks_without_row", "library_fits_found_outside_payload"):
        if facts[key]:
            print(f"CAVEAT: {len(facts[key])} {key.replace('_', ' ')}")
    return pairs, facts


def by_band(pairs, keep=lambda task, row: True):
    counts = {name: {"tasks": 0, "solved": 0} for name in NAMES}
    for task, row in pairs:
        if keep(task, row):
            cell = counts[band(steps(task))]
            cell["tasks"] += 1
            cell["solved"] += bool(row["solved"])
    return counts


def chains(pairs):
    groups = defaultdict(list)
    for task, row in pairs:
        groups[solution(task)].append((task, row))
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    solved_per_chain = Counter(sum(r["solved"] for _, r in v) for v in multi.values())
    nest = Counter()
    for members in multi.values():
        for (ta, ra), (tb, rb) in combinations(members, 2):
            if nested(ta.summary, tb.summary):
                small, large = (ta, ra), (tb, rb)
            elif nested(tb.summary, ta.summary):
                small, large = (tb, rb), (ta, ra)
            else:
                continue
            key = (
                "both"
                if small[1]["solved"] and large[1]["solved"]
                else "smaller only"
                if small[1]["solved"]
                else "larger only"
                if large[1]["solved"]
                else "neither"
            )
            nest[key] += 1
            if steps(large[0]) - steps(small[0]) == 1:
                nest[f"{key}, one step apart"] += 1
    return {
        "solutions": len(groups),
        "solutions_with_several_tasks": len(multi),
        "tasks_in_them": sum(len(v) for v in multi.values()),
        "found_in_them": sum(r["solved"] for v in multi.values() for _, r in v),
        "chains_by_found_count": dict(sorted(solved_per_chain.items())),
        "chains_fully_found": sum(
            all(r["solved"] for _, r in v) for v in multi.values()
        ),
        "nested_pairs": dict(sorted(nest.items())),
    }


def summarise(pairs, facts, results, paths, tasks_path):
    found = [(t, r) for t, r in pairs if r["solved"]]
    lengths = defaultdict(list)
    for task, row in found:
        lengths[band(steps(task))].append(len(row["program"]))
    return {
        "solves": [
            {
                "file": str(path),
                "commit": result.get("commit"),
                "dirty": result.get("dirty"),
                "tasks_file": result.get("tasks_file"),
                "tasks_sha256": result.get("tasks_sha256"),
                "checkpoint": result.get("checkpoint"),
                "summary": result.get("summary"),
            }
            for result, path in zip(results, paths, strict=True)
        ],
        "join": facts,
        "tasks_file": str(tasks_path),
        "tasks_sha256": tasks_digest(tasks_path),
        "tasks": len(pairs),
        "found": len(found),
        "memorised": sum(r["shown_fit"] and not r["solved"] for _, r in pairs),
        "found_by_source": dict(Counter(r["source"] for _, r in found)),
        "distinct_programs": len({tuple(r["program"]) for _, r in found}),
        "terminations": dict(Counter(r["termination"] for _, r in pairs)),
        "by_band": by_band(pairs),
        "by_band_and_family": {
            family: by_band(pairs, lambda t, r, f=family: t.tags[2] == f)
            for family in FAMILIES
        },
        "median_program_length_by_band": {
            name: median(lengths[name]) if lengths[name] else None for name in NAMES
        },
        "chains": chains(pairs),
    }


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(
        "Python steps to compute the value from the arguments", fontsize=9, color=MUTED
    )
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def figure(train, dev, out, note=None, dev_label="dev, BEST baseline"):
    panels = 2 if dev else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.6 * panels, 4.0), squeeze=False)
    ax = axes[0][0]
    x = range(len(NAMES))
    bottom = [0] * len(NAMES)
    for family in FAMILIES:
        heights = [train["by_band_and_family"][family][n]["solved"] for n in NAMES]
        ax.bar(
            x,
            heights,
            0.6,
            bottom=bottom,
            color=SERIES[family],
            label=family,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        bottom = [b + h for b, h in zip(bottom, heights, strict=True)]
    for i, name in enumerate(NAMES):
        cell = train["by_band"][name]
        ax.text(
            i,
            bottom[i],
            f"{cell['solved']}/{cell['tasks']}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    ax.set_xticks(list(x), NAMES)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(
        ax,
        f"Programs found on the training split: {train['found']} of {train['tasks']}",
    )
    if dev:
        ax = axes[0][1]
        width = 0.36
        for offset, (label, data, color) in zip(
            (-width / 2, width / 2),
            (
                ("train, round one", train, "#257de0"),
                (dev_label, dev, "#f47230"),
            ),
            strict=True,
        ):
            rates = [
                100 * data["by_band"][n]["solved"] / max(1, data["by_band"][n]["tasks"])
                for n in NAMES
            ]
            ax.bar(
                [i + offset for i in x],
                rates,
                width * 0.9,
                color=color,
                label=label,
                zorder=3,
            )
            for i, rate in enumerate(rates):
                ax.text(
                    i + offset,
                    rate,
                    f"{rate:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=MUTED,
                )
        ax.set_xticks(list(x), NAMES)
        ax.set_ylabel("solved, % of tasks in the band", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        style(ax, "Held-out solve rate by band")
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(out, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--solve", nargs="+", type=Path, required=True)
    parser.add_argument("--note", default=None, help="a line printed under the figure")
    parser.add_argument("--dev-label", default="dev, BEST baseline")
    parser.add_argument("--dev", nargs=2, type=Path, metavar=("DEV_SOLVE", "DEV_TASKS"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = load(args.tasks)
    results = [json.loads(path.read_text()) for path in args.solve]
    pairs, facts = joined(tasks, results)
    train = summarise(pairs, facts, results, args.solve, args.tasks)
    dev = None
    if args.dev:
        dev_result = json.loads(args.dev[0].read_text())
        dev_pairs, dev_facts = joined(load(args.dev[1]), [dev_result])
        dev = summarise(dev_pairs, dev_facts, [dev_result], args.dev[:1], args.dev[1])
        train["dev_baseline"] = {
            k: dev[k] for k in ("tasks", "found", "by_band", "tasks_sha256")
        }
    with (args.out / "tasks.jsonl").open("w") as handle:
        for task, row in pairs:
            if row["solved"]:
                program = tuple(row["program"])
                found = dataclasses.replace(task, program=program, length=len(program))
                handle.write(
                    json.dumps(dataclasses.asdict(found), sort_keys=True) + "\n"
                )
    (args.out / "harvest.json").write_text(
        json.dumps(train, indent=2, sort_keys=True) + "\n"
    )
    figure(train, dev, args.out / "harvest.png", args.note, args.dev_label)
    print(
        json.dumps(
            {
                k: train[k]
                for k in (
                    "tasks",
                    "found",
                    "memorised",
                    "found_by_source",
                    "distinct_programs",
                    "by_band",
                    "chains",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
