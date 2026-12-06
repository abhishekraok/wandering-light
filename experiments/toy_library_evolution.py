"""Toy 2D picture of how a library evolves under #95 and #96.

The point is a mental-model check, not a model of the stack machine.

World.  A state is a point ``(x, y)`` on the integer half-plane ``y >= 0``.
Read ``y`` as stack depth and ``x`` as progress.  Four primitives move one
cell: N (push), S (pop, guarded: needs ``y >= 1``), E and W (transform at
constant depth).  A macro is a primitive string; it is legal at a state iff
every step is, so a macro that dips ``m`` cells is guarded by ``y >= m`` --
the analogue of a macro inheriting a stack-effect guard.  That is why the
measured ``b_eff`` sits below ``|L|``.

Tasks.  Every task starts at ``START`` and names a target point, so all tasks
can be drawn from one origin.  A witness is *authored*: a concatenation of
hidden idioms plus noise, not a shortest program.  BFS at depth ``DEPTH`` in
library space is the solver; a task is *covered* iff BFS reaches its target,
and that reach is also its certification "shortest in L".

Two acceptance policies are run on the same data.

* **search-cost** (#96): candidates are contiguous token runs of the training
  witnesses ranked by hops saved; accept the candidate that most lowers the
  closed-form estimate ``sum_w b_eff(L)^d'_w``; stop when none lowers it.
* **mdl** (#41): candidates are token digrams ranked by frequency; accept iff
  description length falls.  This is the criterion that went degenerate.

After every acceptance the library is measured on validation the way #95
asks: coverage and cost to clear over the covered set, as a pair, with the
construction cost inside the clock.  Cost is fuel: a macro charges the
primitive steps it executes, and a guard failure charges the steps before it.

Run::

    uv run --extra experiments python experiments/toy_library_evolution.py \
        --report-dir reports/toy-library-evolution-20260901
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import dataclass

import numpy as np

PRIM = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
PRIMITIVES = tuple(PRIM)
START = (0, 1)
DEPTH = 5

# Hidden idioms the generator composes witnesses from.  A miner should recover
# something like them.  (name, program, sampling weight)
IDIOMS = [
    ("run", "EEEEEEE", 0.30),
    ("dip", "NNEESS", 0.25),
    ("stair", "NENENE", 0.15),
    ("hook", "ENNE", 0.12),
    ("descent", "SESESE", 0.10),
    ("push2", "NN", 0.08),
]

# Palette: dataviz skill reference instance, light mode.
CAT = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]
# Reach field: a neutral ramp (light -> dark = near -> far) so the categorical
# macro colors drawn over it stay distinct.
SEQ = ["#f0efec", "#e1e0d9", "#d2d1c8", "#bfbdb2", "#a8a69a"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


# --------------------------------------------------------------------------
# Programs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """A library entry: its program and the closed form of applying it."""

    prog: str
    dx: int
    dy: int
    dip: int  # legal at (x, y) iff y >= dip
    fail_steps: tuple[int, ...]  # steps executed before the guard fails, per y < dip

    @classmethod
    def from_prog(cls, prog: str) -> Entry:
        x = y = 0
        lows = []
        for ch in prog:
            dx, dy = PRIM[ch]
            x += dx
            y += dy
            lows.append(y)
        dip = max(0, -min(lows, default=0))
        fail_steps = []
        for y0 in range(dip):
            steps = next(i + 1 for i, low in enumerate(lows) if y0 + low < 0)
            fail_steps.append(steps)
        return cls(prog, x, y, dip, tuple(fail_steps))

    def apply(self, state):
        """Return ``(next_state_or_None, fuel)``."""
        x, y = state
        if y >= self.dip:
            return (x + self.dx, y + self.dy), len(self.prog)
        return None, self.fail_steps[y]


def walk(state, prog):
    x, y = state
    for ch in prog:
        dx, dy = PRIM[ch]
        x += dx
        y += dy
        if y < 0:
            return None
    return (x, y)


def points(state, prog):
    pts = [state]
    x, y = state
    for ch in prog:
        dx, dy = PRIM[ch]
        x += dx
        y += dy
        pts.append((x, y))
    return pts


def make_witness(rng):
    weights = np.array([w for _, _, w in IDIOMS])
    weights = weights / weights.sum()
    while True:
        k = int(rng.integers(2, 9))
        parts = []
        for _ in range(k):
            parts.append(IDIOMS[int(rng.choice(len(IDIOMS), p=weights))][1])
            if rng.random() < 0.2:
                parts.append(str(rng.choice(list(PRIMITIVES))))
        prog = "".join(parts)
        end = walk(START, prog)
        if end is not None and end != START:
            return prog


def tokenize(prog: str, library: list[str]) -> list[int]:
    """Fewest library tokens that spell ``prog``; primitives guarantee a parse."""
    n = len(prog)
    best = [math.inf] * (n + 1)
    best[0] = 0
    back: list[tuple[int, int] | None] = [None] * (n + 1)
    for i in range(n):
        if best[i] == math.inf:
            continue
        for idx, s in enumerate(library):
            j = i + len(s)
            if j <= n and prog.startswith(s, i) and best[i] + 1 < best[j]:
                best[j] = best[i] + 1
                back[j] = (i, idx)
    toks = []
    j = n
    while j > 0:
        i, idx = back[j]
        toks.append(idx)
        j = i
    return toks[::-1]


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


@dataclass
class Search:
    dist: dict
    found_at: dict  # state -> cumulative fuel when first generated
    parent: dict  # state -> (state, entry index)
    fuel: int  # full-ball fuel
    legal: int
    expansions: int
    y_hist: Counter  # depth histogram of expanded states

    @property
    def b_eff(self) -> float:
        return self.legal / self.expansions

    def path(self, target):
        toks = []
        s = target
        while self.parent[s] is not None:
            s, idx = self.parent[s]
            toks.append(idx)
        return toks[::-1]


def bfs(library: list[str], depth: int = DEPTH) -> Search:
    entries = [Entry.from_prog(p) for p in library]
    dist = {START: 0}
    found_at = {START: 0}
    parent = {START: None}
    frontier = [START]
    fuel = legal = expansions = 0
    y_hist: Counter = Counter()
    for d in range(depth):
        nxt = []
        for s in frontier:
            expansions += 1
            y_hist[s[1]] += 1
            for idx, e in enumerate(entries):
                t, used = e.apply(s)
                fuel += used
                if t is None:
                    continue
                legal += 1
                if t not in dist:
                    dist[t] = d + 1
                    found_at[t] = fuel
                    parent[t] = (s, idx)
                    nxt.append(t)
        frontier = nxt
    return Search(dist, found_at, parent, fuel, legal, expansions, y_hist)


def b_eff_from_hist(library: list[str], y_hist: Counter) -> float:
    """Closed-form ``b_eff`` of a trial library over a measured depth histogram."""
    total = sum(y_hist.values())
    b = 0.0
    for prog in library:
        dip = Entry.from_prog(prog).dip
        b += sum(c for y, c in y_hist.items() if y >= dip) / total
    return b


def estimate(library: list[str], train: list[str], y_hist: Counter) -> float:
    """#96's closed form: ``sum_w b_eff(L)^d'_w`` over compressed witnesses."""
    b = b_eff_from_hist(library, y_hist)
    return sum(b ** len(tokenize(w, library)) for w in train)


# --------------------------------------------------------------------------
# Measurement (#95)
# --------------------------------------------------------------------------


def measure(library, train, val, construction, base_covered=None):
    search = bfs(library)
    targets = [walk(START, w) for w in val]
    covered = [t in search.dist for t in targets]
    d_train = [len(tokenize(w, library)) for w in train]
    d_val = [len(tokenize(w, library)) for w in val]
    cost_cov = sum(
        search.found_at[t] for t, c in zip(targets, covered, strict=True) if c
    )
    if base_covered is None:
        base_covered = covered
    cost_base = sum(
        search.found_at[t]
        for t, c, b in zip(targets, covered, base_covered, strict=True)
        if b and c
    )
    n_fail = sum(1 for c in covered if not c)
    return {
        "library_size": len(library),
        "macros": len(library) - len(PRIMITIVES),
        "b_eff": search.b_eff,
        "ball_states": len(search.dist),
        "coverage": float(np.mean(covered)),
        "covered": covered,
        "cost_covered": cost_cov,
        "cost_per_covered": cost_cov / max(1, sum(covered)),
        "cost_on_baseline_set": cost_base,
        "cost_per_baseline_task": cost_base
        / max(1, sum(1 for c, b in zip(covered, base_covered, strict=True) if b and c)),
        "cost_failed": n_fail * search.fuel,
        "construction": construction,
        "median_d_train": float(np.median(d_train)),
        "frac_d_le_depth_val": float(np.mean([d <= DEPTH for d in d_val])),
        "estimate": sum(search.b_eff**d for d in d_train),
    }


def gate(row, base):
    """#96's lexicographic pair against the previous library."""
    if row["coverage"] < base["coverage"]:
        return "fail: coverage fell"
    if row["coverage"] > base["coverage"]:
        return "pass: coverage rose"
    if row["cost_covered"] < base["cost_covered"]:
        return "pass: cost fell"
    return "fail: neither"


# --------------------------------------------------------------------------
# Acceptance policies
# --------------------------------------------------------------------------


def _record(history, library, train, val, construction, base_covered, log):
    row = measure(library, train, val, construction, base_covered)
    row["library"] = list(library)
    row["gate"] = gate(row, history[-1]) if history else "baseline"
    history.append(row)
    if log:
        print(
            f"  |L|={row['library_size']:3d} b_eff={row['b_eff']:6.2f} "
            f"cov={row['coverage']:.2f} cost_cov={row['cost_covered']:>10,} "
            f"base_set={row['cost_on_baseline_set']:>10,} "
            f"med_d'={row['median_d_train']:4.0f} est={row['estimate']:.2e} "
            f"{row['gate']}"
        )
    return row


def run_search_cost(train, val, rounds, top_k, max_tokens, max_prims, log=True):
    library = list(PRIMITIVES)
    history: list[dict] = []
    construction = 0
    corpus_prims = sum(len(w) for w in train)
    print("search-cost policy (#96)")
    base = _record(history, library, train, val, construction, None, log)
    base_covered = base["covered"]
    for _ in range(rounds):
        toks = [tokenize(w, library) for w in train]
        y_hist = bfs(library).y_hist
        est = estimate(library, train, y_hist)
        cands: Counter = Counter()
        for tk in toks:
            n = len(tk)
            for i in range(n):
                for j in range(i + 2, min(n, i + max_tokens) + 1):
                    cands[tuple(tk[i:j])] += 1
        scored: dict[str, tuple[int, int]] = {}
        for run, cnt in cands.items():
            s = "".join(library[i] for i in run)
            if len(s) > max_prims or s in library:
                continue
            hops = cnt * (len(run) - 1)
            if hops > scored.get(s, (0, 0))[0]:
                scored[s] = (hops, cnt)
        ranked = sorted(scored.items(), key=lambda kv: -kv[1][0])[:top_k]
        best = None
        for s, (hops, cnt) in ranked:
            construction += corpus_prims
            e = estimate([*library, s], train, y_hist)
            if e < est and (best is None or e < best[1]):
                best = (s, e, hops, cnt)
        if best is None:
            print("  converged: no candidate lowers the estimate")
            break
        library.append(best[0])
        if log:
            print(
                f"  accept {best[0]!r} (hops saved {best[2]}, count {best[3]}) "
                f"est {est:.2e} -> {best[1]:.2e}"
            )
        _record(history, library, train, val, construction, base_covered, log)
    return library, history


def run_mdl(train, val, rounds, top_k, log=True):
    library = list(PRIMITIVES)
    history: list[dict] = []
    construction = 0
    corpus_prims = sum(len(w) for w in train)
    print("mdl policy (#41)")
    base = _record(history, library, train, val, construction, None, log)
    base_covered = base["covered"]
    for _ in range(rounds):
        toks = [tokenize(w, library) for w in train]
        n_tokens = sum(len(t) for t in toks)
        b_size = len(library)
        digrams: Counter = Counter()
        for tk in toks:
            i = 0
            while i + 1 < len(tk):  # non-overlapping, as Sequitur counts
                digrams[(tk[i], tk[i + 1])] += 1
                i += 2 if (i + 2 < len(tk) and tk[i + 2] == tk[i]) else 1
        ranked = sorted(digrams.items(), key=lambda kv: -kv[1])[:top_k]
        accepted = None
        for (a, b), freq in ranked:
            s = library[a] + library[b]
            if s in library:
                continue
            construction += corpus_prims
            before = n_tokens * math.log2(b_size)
            after = (n_tokens - freq) * math.log2(b_size + 1) + 2 * math.log2(b_size)
            if after < before:
                accepted = (s, freq, before - after)
                break
        if accepted is None:
            print("  converged: no digram clears the MDL bar")
            break
        library.append(accepted[0])
        if log:
            print(
                f"  accept {accepted[0]!r} (count {accepted[1]}, saves {accepted[2]:.0f} bits)"
            )
        _record(history, library, train, val, construction, base_covered, log)
    return library, history


def run_measured_gate(train, val, rounds, top_k, max_tokens, max_prims, log=True):
    """Accept iff the *measured* pair passes: what the closed form approximates."""
    library = list(PRIMITIVES)
    history: list[dict] = []
    construction = 0
    corpus_prims = sum(len(w) for w in train)
    print("measured-gate policy (#95 pair, selection on validation)")
    base = _record(history, library, train, val, construction, None, log)
    base_covered = base["covered"]
    for _ in range(rounds):
        toks = [tokenize(w, library) for w in train]
        cands: Counter = Counter()
        for tk in toks:
            n = len(tk)
            for i in range(n):
                for j in range(i + 2, min(n, i + max_tokens) + 1):
                    cands[tuple(tk[i:j])] += 1
        scored: dict[str, int] = {}
        for run, cnt in cands.items():
            s = "".join(library[i] for i in run)
            if len(s) > max_prims or s in library:
                continue
            scored[s] = max(scored.get(s, 0), cnt * (len(run) - 1))
        ranked = sorted(scored.items(), key=lambda kv: -kv[1])[:top_k]
        accepted = None
        current = history[-1]
        for s, hops in ranked:
            construction += corpus_prims
            trial = measure([*library, s], train, val, construction, base_covered)
            if gate(trial, current).startswith("pass"):
                accepted = (s, hops)
                break
        if accepted is None:
            print("  converged: no candidate passes the measured gate")
            break
        library.append(accepted[0])
        if log:
            print(f"  accept {accepted[0]!r} (hops saved {accepted[1]})")
        _record(history, library, train, val, construction, base_covered, log)
    return library, history


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _style():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
        }
    )


def macro_color(idx: int) -> str:
    k = idx - len(PRIMITIVES)
    return CAT[k] if k < len(CAT) else MUTED


def draw_map(ax, library, search, val_targets, samples, xlim, ylim, title):
    """Draw one library's depth ball, the validation targets and sample witnesses.

    Returns one info line per sample witness for the caller to place.
    """
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    cells = [(s, d) for s, d in search.dist.items() if d >= 1]
    rects = [Rectangle((x - 0.5, y - 0.5), 1, 1) for (x, y), _ in cells]
    ax.add_collection(
        PatchCollection(
            rects, facecolor=[SEQ[d - 1] for _, d in cells], edgecolor="none"
        )
    )
    ax.axhline(-0.5, color=AXIS, lw=1)
    covered = [t for t in val_targets if t in search.dist]
    missed = [t for t in val_targets if t not in search.dist]
    if covered:
        ax.scatter(*zip(*covered, strict=True), s=12, color=INK, zorder=5, lw=0)
    if missed:
        ax.scatter(
            *zip(*missed, strict=True),
            s=12,
            facecolor="none",
            edgecolor=MUTED,
            lw=0.8,
            zorder=5,
        )
    info = []
    for label, w in zip("abc", samples, strict=False):
        pts = points(START, w)
        ax.plot(*zip(*pts, strict=True), color=INK2, lw=0.7, zorder=3)
        toks = tokenize(w, library)
        pos = START
        for idx in toks:
            s = library[idx]
            if idx >= len(PRIMITIVES):
                seg = points(pos, s)
                ax.plot(
                    *zip(*seg, strict=True),
                    color=macro_color(idx),
                    lw=3,
                    solid_capstyle="round",
                    zorder=4,
                )
            pos = walk(pos, s)
        ax.annotate(
            label,
            xy=pos,
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color=INK,
            zorder=6,
        )
        d_in_l = search.dist.get(pos)
        found = f"BFS {d_in_l} hops" if d_in_l is not None else "unreached"
        info.append(f"{label}  {len(w)} ops -> {len(toks)} tokens, {found}")
    ax.plot(*START, marker="o", color=INK, ms=5, zorder=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.5, loc="left", color=INK)
    ax.tick_params(labelsize=7)
    return info


def info_box(ax, lines):
    ax.text(
        0.99,
        0.97,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=INK2,
        family="monospace",
        bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 2},
        zorder=8,
    )


def library_legend(fig, library, ncol=6):
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=macro_color(i),
            lw=3,
            label=f"{i - len(PRIMITIVES) + 1}: {library[i]}",
        )
        for i in range(len(PRIMITIVES), len(library))
    ][: len(CAT)]
    if handles:
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=ncol,
            fontsize=8,
            handlelength=1.4,
            title="macros in acceptance order",
            title_fontsize=8,
        )


def pick_samples(val, k=3):
    """Validation witnesses whose targets fan out in distinct directions."""
    ends = [walk(START, w) for w in val]
    angles = np.array([math.atan2(y - START[1], x) for x, y in ends])
    order = np.argsort(angles)
    picks = [order[int(q * (len(order) - 1))] for q in np.linspace(0.15, 0.85, k)]
    return [val[i] for i in picks]


def _extent(val):
    targets = [walk(START, w) for w in val]
    xs = [t[0] for t in targets]
    ys = [t[1] for t in targets]
    return targets, (min(*xs, 0) - 2, max(xs) + 2), (-1, max(ys) + 2)


def figure_evolution(history, val, out, rounds_to_show):
    import matplotlib.pyplot as plt

    targets, xlim, ylim = _extent(val)
    samples = pick_samples(val)
    n = len(rounds_to_show)
    ncol = 3
    nrow = math.ceil(n / ncol)
    panel_w = 4.8
    panel_h = panel_w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) + 0.55
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(panel_w * ncol, panel_h * nrow + 0.8),
        squeeze=False,
        layout="constrained",
    )
    for ax, r in zip(axes.flat, rounds_to_show, strict=False):
        row = history[r]
        search = bfs(row["library"])
        title = (
            f"after {row['macros']} macros:  b_eff {row['b_eff']:.1f}   "
            f"coverage {row['coverage']:.0%}   fuel/covered {row['cost_per_covered']:,.0f}"
        )
        lines = draw_map(
            ax, row["library"], search, targets, samples, xlim, ylim, title
        )
        info_box(ax, lines)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    library_legend(fig, history[rounds_to_show[-1]]["library"])
    fig.suptitle(
        f"Depth-{DEPTH} reach in library space as the library grows (search-cost policy, #96). "
        "Shaded: BFS distance 1-5 in L, light = near. Dots: validation targets, filled = covered. "
        "Colored: macro tokens of three sample witnesses a, b, c.",
        fontsize=9,
        color=INK2,
        x=0.01,
        ha="left",
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


def figure_metrics(hist_a, hist_b, hist_c, out):
    import matplotlib.pyplot as plt

    def series(h, key):
        return [r["macros"] for r in h], [r[key] for r in h]

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8))
    a_col, b_col, c_col, a_light = CAT[0], CAT[1], CAT[2], "#86b6ef"
    panels = [
        ("b_eff", "effective branching b_eff (measured in the ball)", False),
        ("coverage", f"validation coverage at depth {DEPTH} (BFS in L)", False),
        ("median_d_train", "median compressed witness length d' (train)", False),
        ("cost_per_covered", "measured fuel per covered validation task", True),
        ("estimate", "closed-form estimate  sum_w b_eff^d'  (#96)", True),
        ("ball_states", f"states in the depth-{DEPTH} ball", True),
    ]
    for ax, (key, title, log) in zip(axes.flat, panels, strict=True):
        xa, ya = series(hist_a, key)
        xb, yb = series(hist_b, key)
        xc, yc = series(hist_c, key)
        ax.plot(
            xa,
            ya,
            color=a_col,
            lw=2,
            marker="o",
            ms=4,
            label="search-cost estimate (#96)",
        )
        ax.plot(xb, yb, color=b_col, lw=2, marker="o", ms=4, label="mdl (#41)")
        ax.plot(
            xc,
            yc,
            color=c_col,
            lw=2,
            marker="o",
            ms=4,
            label="measured pair gate (#95)",
        )
        if key == "coverage":
            ax.plot(
                xa,
                [r["frac_d_le_depth_val"] for r in hist_a],
                color=a_light,
                lw=1.5,
                ls=(0, (3, 2)),
                label=f"proxy: witness d' <= {DEPTH}",
            )
            ax.set_ylim(0, 1.02)
        if key == "cost_per_covered":
            ax.plot(
                xa,
                [max(1, r["cost_per_baseline_task"]) for r in hist_a],
                color=a_light,
                lw=1.5,
                ls=(0, (3, 2)),
                label="same, on the tasks covered at 0 macros",
            )
        if log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("accepted macros")
        ax.grid(True, axis="y")
        ax.legend(loc="best")
    fig.suptitle(
        "Three acceptance policies on the same toy corpus. Each point is one accepted macro.",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def figure_one_task(history, val, out, rounds_to_show):
    """One witness re-tokenized round by round, beside BFS's shortest-in-L path."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    targets = [walk(START, w) for w in val]
    # The task covered latest by the search-cost policy is the informative one.
    balls = [bfs(row["library"]).dist for row in history]
    first_cover = []
    for i, t in enumerate(targets):
        rs = [r for r, ball in enumerate(balls) if t in ball]
        first_cover.append((rs[0] if rs else len(history), i))
    first_cover.sort()
    idx = first_cover[len(first_cover) * 2 // 3][1]
    w = val[idx]
    target = targets[idx]
    pts = points(START, w)
    xlim = (min(p[0] for p in pts) - 1, max(p[0] for p in pts) + 4)
    ylim = (-1, max(p[1] for p in pts) + 2)
    ncol = 2
    nrow = math.ceil(len(rounds_to_show) / ncol)
    panel_w = 5.5
    panel_h = panel_w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) + 0.55
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(panel_w * ncol, panel_h * nrow + 0.8),
        squeeze=False,
        layout="constrained",
    )
    for ax, r in zip(axes.flat, rounds_to_show, strict=False):
        row = history[r]
        library = row["library"]
        search = bfs(library)
        draw_map(ax, library, search, [target], [w], xlim, ylim, "")
        if target in search.dist:
            toks = search.path(target)
            pos = START
            path = [pos]
            for t in toks:
                pos = walk(pos, library[t])
                path.append(pos)
            ax.plot(
                *zip(*path, strict=True),
                color=INK,
                lw=1.4,
                ls=(0, (1, 2)),
                marker="o",
                ms=4,
                zorder=7,
                path_effects=[patheffects.withStroke(linewidth=4, foreground=SURFACE)],
            )
            certified = f"BFS finds {len(toks)} hops in L"
        else:
            certified = f"BFS at depth {DEPTH} does not reach it"
        ax.set_title(
            f"after {row['macros']} macros: witness {len(w)} ops -> "
            f"{len(tokenize(w, library))} tokens; {certified}",
            fontsize=8.5,
            loc="left",
        )
    for ax in list(axes.flat)[len(rounds_to_show) :]:
        ax.axis("off")
    library_legend(fig, history[rounds_to_show[-1]]["library"], ncol=4)
    fig.suptitle(
        "One validation task across rounds. Thin line: authored witness. Colored: its macro tokens. "
        "Dotted: BFS's shortest path in library space, which need not follow the witness.",
        fontsize=9,
        color=INK2,
        x=0.01,
        ha="left",
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


def animate(history, val, out):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    targets, xlim, ylim = _extent(val)
    samples = pick_samples(val)
    w = 8.0
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) + 1.6
    fig, ax = plt.subplots(figsize=(w, h))

    def frame(r):
        ax.clear()
        for artist in list(fig.legends):
            artist.remove()
        row = history[r]
        title = (
            f"round {r}: {row['macros']} macros, b_eff {row['b_eff']:.1f}, "
            f"coverage {row['coverage']:.0%}, fuel/covered {row['cost_per_covered']:,.0f}"
        )
        lines = draw_map(
            ax, row["library"], bfs(row["library"]), targets, samples, xlim, ylim, title
        )
        info_box(ax, lines)
        library_legend(fig, row["library"], ncol=4)
        fig.tight_layout(rect=(0, 0.14, 1, 1))

    anim = FuncAnimation(fig, frame, frames=len(history), interval=1200)
    anim.save(out, writer=PillowWriter(fps=1))
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=300)
    parser.add_argument("--n-val", type=int, default=150)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--mdl-rounds", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--max-prims", type=int, default=16)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    _style()

    rng = np.random.default_rng(args.seed)
    train = [make_witness(rng) for _ in range(args.n_train)]
    val = [make_witness(rng) for _ in range(args.n_val)]
    lens = [len(w) for w in train]
    ends = [walk(START, w) for w in train]
    manhattan = [abs(x - START[0]) + abs(y - START[1]) for x, y in ends]
    print(
        f"train {len(train)} witnesses, length median {np.median(lens):.0f} "
        f"(min {min(lens)}, max {max(lens)}); primitive shortest median "
        f"{np.median(manhattan):.0f}; share with primitive shortest <= {DEPTH}: "
        f"{np.mean([m <= DEPTH for m in manhattan]):.1%}"
    )

    _, hist_a = run_search_cost(
        train, val, args.rounds, args.top_k, args.max_tokens, args.max_prims
    )
    _, hist_b = run_mdl(train, val, args.mdl_rounds, args.top_k)
    _, hist_c = run_measured_gate(
        train, val, args.mdl_rounds, args.top_k, args.max_tokens, args.max_prims
    )

    os.makedirs(args.report_dir, exist_ok=True)
    n_a = len(hist_a)
    show = sorted({0, 1, 2, min(3, n_a - 1), min(5, n_a - 1), n_a - 1})
    figure_evolution(hist_a, val, os.path.join(args.report_dir, "evolution.png"), show)
    figure_metrics(hist_a, hist_b, hist_c, os.path.join(args.report_dir, "metrics.png"))
    one = sorted({0, 1, min(3, n_a - 1), n_a - 1})
    figure_one_task(hist_a, val, os.path.join(args.report_dir, "one_task.png"), one)
    if not args.no_gif:
        animate(hist_a, val, os.path.join(args.report_dir, "evolution.gif"))

    def strip(h):
        return [{k: v for k, v in r.items() if k != "covered"} for r in h]

    with open(os.path.join(args.report_dir, "summary.json"), "w") as f:
        json.dump(
            {
                "args": vars(args),
                "idioms": IDIOMS,
                "search_cost": strip(hist_a),
                "mdl": strip(hist_b),
                "measured_gate": strip(hist_c),
            },
            f,
            indent=1,
        )
    print(f"wrote {args.report_dir}")


if __name__ == "__main__":
    main()
