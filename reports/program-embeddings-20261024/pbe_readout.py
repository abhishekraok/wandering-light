"""Check complete pairs and report the preregistered stratified bootstrap."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path.home() / "repos/wandering-light/checkpoints/embedding-pbe-20261211"
ARMS = ("best", "simple", "io")


def rows(name):
    return list(map(json.loads, (OUT / f"{name}.jsonl").read_text().splitlines()))


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def summarize(cell, covered, shown, strata):
    selected = np.array([r["source"] == "bank" for r in cell])
    solved = np.array([r["solved"] is True for r in cell])
    times = [r["seconds"] for r in cell]
    rankings = [r["rank_s"] for r in cell if "rank_s" in r]
    return {
        "verified": int(solved.sum()),
        "stratum": {s: int(solved[strata == s].sum()) for s in ("short", "random")},
        "seconds": sum(times),
        "seconds_clipped": sum(min(1, t) for t in times),
        "termination": dict(Counter(r["termination"] for r in cell)),
        "verified_by_source": dict(Counter(r["source"] for r in cell if r["solved"])),
        "unknown_grade": sum(r["solved"] is None for r in cell),
        "shown_only": sum(r["shown"] is True and r["solved"] is False for r in cell),
        "over_900ms_fits": sum(
            t >= 0.9 and r["program"] is not None
            for t, r in zip(times, cell, strict=True)
        ),
        "late_fits": sum(r.get("late_fit", False) for r in cell),
        "lookup_s": sum(r["lookup_s"] for r in cell),
        "lookup_limit": sum(r.get("lookup_cap", False) for r in cell),
        "lookup_interrupted": sum(r.get("interrupted", False) for r in cell),
        "median_checked": float(np.median([r.get("checked", 0) for r in cell])),
        "rank_complete": len(rankings),
        "no_candidate_checked": sum(r.get("checked") == 0 for r in cell),
        "median_rank_ms_if_complete": float(np.median(rankings) * 1000)
        if rankings
        else None,
        "bank_selected": int(selected.sum()),
        "bank_verified": int((selected & solved).sum()),
        "conditional_shown": float(selected[shown].mean()) if shown.any() else None,
        "conditional_verified": float((selected & solved)[covered].mean())
        if covered.any()
        else None,
    }


def paired(io, control, draws):
    # NaN would contaminate a binary contrast. Keep unknowns outside decisions.
    if any(r["solved"] is None for r in io + control):
        return {"decision": "unknown"}
    a, b = [np.array([r["solved"] for r in cell]) for cell in (io, control)]
    x, y = [np.array([r["seconds"] for r in cell]) for cell in (io, control)]
    change = a.astype(int) - b.astype(int)
    ratio = x.sum() / y.sum()
    diff_ci = interval(change[draws].sum(axis=1))
    ratio_ci = interval(x[draws].sum(axis=1) / y[draws].sum(axis=1))
    common = a & b
    return {
        "gained": int((a & ~b).sum()),
        "lost": int((b & ~a).sum()),
        "delta_verified": int(change.sum()),
        "delta_ci": diff_ci,
        "delta_seconds": float((x - y).sum()),
        "delta_seconds_ci": interval((x - y)[draws].sum(axis=1)),
        "ratio": float(ratio),
        "ratio_ci": ratio_ci,
        "clipped_ratio": float(np.minimum(x, 1).sum() / np.minimum(y, 1).sum()),
        "joint_verified": int(common.sum()),
        "joint_io_slower": int(((x > y) & common).sum()),
        "joint_identical_program": sum(
            r["solved"] and s["solved"] and r["program"] == s["program"]
            for r, s in zip(io, control, strict=True)
        ),
        "joint_median_delta_ms": float(1000 * np.median((x - y)[common]))
        if common.any()
        else None,
        "improves": bool(
            (change.sum() >= 3 and diff_ci[0] > 0)
            or (change.sum() >= 0 and ratio <= 0.9 and ratio_ci[1] < 1)
        ),
    }


def figure(result):
    import matplotlib.pyplot as plt

    dark, muted, accent = "#112d3b", "#446479", "#096756"
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=160)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def label(x, y, txt, size=12, color=dark, weight="normal", align="left"):
        ax.text(
            x, y, txt, color=color, fontsize=size, weight=weight, ha=align, va="center"
        )

    label(0.04, 0.91, "Frozen I/O retrieval added no verified solves", 23, dark, "bold")
    label(
        0.04,
        0.815,
        "120 fresh behaviours with a 1 s deadline per task. Both lookups spend up to 100 ms within that second.",
        13,
        muted,
    )
    cols = [0.04, 0.367, 0.513, 0.649, 0.805, 0.953]

    def line(y, values, color=dark, size=14, weight="normal"):
        for j, (x, txt) in enumerate(zip(cols, values, strict=True)):
            label(x, y, txt, size, color, weight, "right" if j else "left")

    line(
        0.695,
        ["Method", "Verified", "Bank solves", "Timeouts", "Wall time", "Capped"],
        muted,
        12,
        "bold",
    )
    ax.hlines([0.64, 0.52, 0.40, 0.28], 0.04, 0.96, color="#d1dfe3", lw=1)
    ax.axhspan(0.28, 0.4, 0.03, 0.97, color="#e5f5ee", zorder=0)
    for arm, name, y in zip(
        ARMS,
        ["BEST alone", "Shortest first + BEST", "Frozen I/O + BEST"],
        [0.58, 0.46, 0.34],
        strict=True,
    ):
        r = result["arms"][arm]
        values = [
            name,
            str(r["verified"]),
            str(r["bank_verified"]) if arm != "best" else "—",
            str(r["termination"].get("wall_clock_cap", 0)),
            f"{r['seconds']:.2f} s",
            f"{r['seconds_clipped']:.2f} s",
        ]
        line(
            y,
            values,
            accent if arm == "io" else dark,
            14,
            "bold" if arm == "io" else "normal",
        )
    b = result["bank"]
    label(
        0.04,
        0.19,
        f"The bank of 10,166 programs covered {b['verified']} tasks. Coverage was unresolved on {b['unknown_tasks']} more.",
        14,
        dark,
        "bold",
    )
    label(
        0.04,
        0.095,
        "Wall time includes timeout handling. Capped time stops at 1 s per task. Both exclude the one-time index build.",
        11.4,
        muted,
    )
    fig.savefig(OUT / "pbe.png", metadata={"Description": json.dumps(result["timing"])})
    plt.close(fig)


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    strata = np.array([t["stratum"] for t in manifest["tasks"]])
    keys = [t["id"] for t in manifest["tasks"]]
    audit = rows("audit")
    graded = rows("graded")
    assert len(keys) == len(set(keys)) == 120 and len(graded) == 360
    assert [a["id"] for a in audit] == keys
    shown = np.array([bool(a["shown"]) for a in audit])
    covered = np.array([bool(a["verified"]) for a in audit])
    unknown = np.array([bool(a["unknown_shown"] or a["unknown_hidden"]) for a in audit])
    cells = {arm: [r for r in graded if r["arm"] == arm] for arm in ARMS}
    for cell in cells.values():
        assert [r["id"] for r in cell] == keys
        for r, check in zip(cell, audit, strict=True):
            assert r["program"] is None or r["seconds"] <= 1
            if r["source"] == "bank":
                assert r["bank_id"] in check["shown"] + check["unknown_shown"]
                if r["solved"]:
                    assert (
                        r["bank_id"]
                        in check["verified"]
                        + check["unknown_hidden"]
                        + check["unknown_shown"]
                    )
    rng = np.random.default_rng(manifest["seed"])
    draws = np.hstack(
        [
            rng.choice(np.flatnonzero(strata == s), (10000, 60))
            for s in ("short", "random")
        ]
    )
    result = {
        "resamples": 10000,
        "strata_sizes": dict(Counter(t["stratum"] for t in manifest["tasks"])),
        "timing": json.loads((OUT / "timing-meta.json").read_text()),
        "index": json.loads((OUT / "index.json").read_text()),
        "audit": json.loads((OUT / "audit-meta.json").read_text()),
        "bank": {
            "total": len(keys) * manifest["bank_programs"],
            "shown": int(shown.sum()),
            "verified": int(covered.sum()),
            "unknown_tasks": int((unknown & ~covered).sum()),
            "unknown_checks": sum(
                len(a["unknown_shown"]) + len(a["unknown_hidden"]) for a in audit
            ),
            "io_top10_shown": sum(
                bool(set(r.get("top10", [])) & set(a["shown"]))
                for r, a in zip(cells["io"], audit, strict=True)
            ),
            "io_top10_verified": sum(
                bool(set(r.get("top10", [])) & set(a["verified"]))
                for r, a in zip(cells["io"], audit, strict=True)
            ),
        },
        "arms": {k: summarize(v, covered, shown, strata) for k, v in cells.items()},
        "paired_io_vs": {
            k: paired(cells["io"], cells[k], draws) for k in ("best", "simple")
        },
    }
    print(
        json.dumps(
            {k: v for k, v in result.items() if k in ("bank", "arms", "paired_io_vs")},
            indent=2,
        )
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

    # Per-task evidence for the contrasts without the task payloads or weights.
    with (OUT / "pairs.jsonl").open("w") as f:
        for i, check in enumerate(audit):
            row = {"id": keys[i], "stratum": str(strata[i]), "bank": check}
            for arm, cell in cells.items():
                row[arm] = {
                    k: v
                    for k, v in cell[i].items()
                    if k not in ("id", "program", "arm")
                }
            print(json.dumps(row, separators=(",", ":")), file=f)
    figure(result)


if __name__ == "__main__":
    main()
