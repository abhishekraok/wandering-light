"""Traced dev by band for each arm and seed, and the paired contrast between two arms.

    uv run python experiments/traced_search_train/readout.py DEV.jsonl.gz OUT \
        --arm control c0.json c1.json c2.json \
        --arm treatment t0.json t1.json t2.json \
        [--arm library l.json] --pair treatment control [--found tasks.jsonl]

Each JSON is `python -m wandering_light.solve DEV --json`. An arm's files are
its seeds in order, and ``--pair TREATMENT CONTROL`` contrasts seed i of the
treatment with seed i of the control: a gain is solved by the treatment and not
the control. With ``--pair`` it also prints the registered reading of
traced-search-then-train: helps when the mean net gain is at least max(R, 6)
and the treatment is ahead in every pair (R is the control's range over seeds),
hurts when it is behind in every pair by a mean of at least that, null when the
mean is within it, and mixed otherwise; ``--bar`` replaces max(R, 6) with a
registered bar. ``--found`` is the treatment's added training tasks: a dev solve
the treatment gains is counted as verbatim when its program is one of theirs.
Writes ``readout.json`` and ``readout.png`` to OUT and prints a table.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest import INK, MUTED, NAMES, band, steps, style  # noqa: E402

from wandering_light.solve import tasks_digest  # noqa: E402
from wandering_light.stack_pbe import load  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def read(path, bands):
    result = json.loads(Path(path).read_text())
    rows = {r["behaviour"]: r for r in result["rows"] if r["behaviour"] in bands}
    if len(rows) != len(result["rows"]):
        print(
            f"CAVEAT: {path}: {len(result['rows']) - len(rows)} rows are not dev tasks"
        )
    per_band = dict.fromkeys(NAMES, 0)
    for behaviour, row in rows.items():
        per_band[bands[behaviour]] += bool(row["solved"])
    return {
        "file": str(path),
        "checkpoint": result.get("checkpoint"),
        "commit": result.get("commit"),
        "dirty": result.get("dirty"),
        "tasks_sha256": result.get("tasks_sha256"),
        "seed_library": result.get("seed_library"),
        "solved": sum(per_band.values()),
        "by_band": per_band,
        "memorised": sum(r["shown_fit"] and not r["solved"] for r in rows.values()),
        "from_library": sum(
            r["solved"] and r["source"] == "library" for r in rows.values()
        ),
        "rows": rows,
    }


def contrast(a, b, bands, found):
    shared = a["rows"].keys() & b["rows"].keys()
    gained = [
        k for k in shared if a["rows"][k]["solved"] and not b["rows"][k]["solved"]
    ]
    lost = [k for k in shared if b["rows"][k]["solved"] and not a["rows"][k]["solved"]]
    return {
        "gained": len(gained),
        "lost": len(lost),
        "net": len(gained) - len(lost),
        "gained_by_band": {n: sum(bands[k] == n for k in gained) for n in NAMES},
        "lost_by_band": {n: sum(bands[k] == n for k in lost) for n in NAMES},
        "gained_verbatim": sum(tuple(a["rows"][k]["program"]) in found for k in gained),
        "gained_behaviours": sorted(gained),
        "lost_behaviours": sorted(lost),
    }


def figure(arms, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    names = list(arms)
    width = 0.8 / len(names)
    for j, name in enumerate(names):
        offset = (j - (len(names) - 1) / 2) * width
        seeds = arms[name]
        means = [mean(s["by_band"][n] for s in seeds) for n in NAMES]
        xs = [i + offset for i in range(len(NAMES))]
        total = mean(s["solved"] for s in seeds)
        label = f"{name}: {total:.1f}" + (
            f" (mean of {len(seeds)})" if len(seeds) > 1 else ""
        )
        ax.bar(xs, means, width * 0.9, color=COLORS[j], label=label, zorder=3)
        if len(seeds) > 1:
            for x, n in zip(xs, NAMES, strict=True):
                ax.scatter(
                    [x] * len(seeds),
                    [s["by_band"][n] for s in seeds],
                    s=10,
                    color=INK,
                    zorder=4,
                )
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.set_ylabel("dev tasks solved (of 100 per band)", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(ax, "Traced dev solved by band; dots are seeds")
    fig.tight_layout()
    fig.savefig(out, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dev", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--arm", nargs="+", action="append", required=True, metavar=("NAME", "JSON")
    )
    parser.add_argument("--pair", nargs=2, metavar=("TREATMENT", "CONTROL"))
    parser.add_argument("--found", type=Path)
    parser.add_argument(
        "--bar", type=int, help="the registered bar (default: max(R, 6) of CONTROL)"
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = load(args.dev)
    bands = {t.behaviour: band(steps(t)) for t in tasks}
    digest = tasks_digest(args.dev)
    arms = {name: [read(p, bands) for p in paths] for name, *paths in args.arm}
    for seeds in arms.values():
        for s in seeds:
            if s["tasks_sha256"] != digest:
                print(f"CAVEAT: {s['file']} was scored on another dev payload")
    found = set()
    if args.found:
        found = {
            tuple(json.loads(line)["program"])
            for line in args.found.read_text().splitlines()
            if line.strip()
        }
    record = {
        "dev": str(args.dev),
        "dev_sha256": digest,
        "found_file": str(args.found) if args.found else None,
        "found_programs": len(found),
        "arms": {
            name: [{k: v for k, v in s.items() if k != "rows"} for s in seeds]
            for name, seeds in arms.items()
        },
    }
    print(
        f"{'arm':<12} {'seed':>4} {'total':>5}  " + " ".join(f"{n:>4}" for n in NAMES)
    )
    for name, seeds in arms.items():
        for i, s in enumerate(seeds):
            print(
                f"{name:<12} {i:>4} {s['solved']:>5}  "
                + " ".join(f"{s['by_band'][n]:>4}" for n in NAMES)
            )
        totals = [s["solved"] for s in seeds]
        record["arms_summary"] = record.get("arms_summary", {}) | {
            name: {"mean": mean(totals), "range": max(totals) - min(totals)}
        }
    if args.pair:
        a, b = (arms[n] for n in args.pair)
        pairs = [contrast(x, y, bands, found) for x, y in zip(a, b, strict=False)]
        nets = [p["net"] for p in pairs]
        bar = args.bar or max(record["arms_summary"][args.pair[1]]["range"], 6)
        gain = mean(nets)
        reading = (
            "helps"
            if gain >= bar and all(n > 0 for n in nets)
            else "hurts"
            if gain <= -bar and all(n < 0 for n in nets)
            else "null"
            if abs(gain) < bar
            else "mixed"
        )
        record["pair"] = {
            "arms": args.pair,
            "by_seed": pairs,
            "mean_net": gain,
            "bar": bar,
            "reading": reading,
        }
        for i, p in enumerate(pairs):
            print(
                f"seed {i}: {args.pair[0]} vs {args.pair[1]}: +{p['gained']} -{p['lost']} "
                f"net {p['net']:+d}; gained by band {p['gained_by_band']}; "
                f"{p['gained_verbatim']} gained with a program verbatim in --found"
            )
        if len(nets) > 1:
            print(
                f"registered reading: {reading} "
                f"(mean net {gain:+.2f}, bar {bar}"
                + (")" if args.bar else " = max(R, 6))")
            )
    (args.out / "readout.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    figure(arms, args.out / "readout.png")


if __name__ == "__main__":
    main()
