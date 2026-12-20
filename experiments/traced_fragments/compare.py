"""Compare paired fragment search cells using only their saved results."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from experiments.learned_words.run import fresh, parent, provenance, rows_of, sha256

from .words import vocabulary


def read_rows(path):
    with path.open() as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def counts(pairs):
    outcomes = Counter((left["solved"], right["solved"]) for left, right in pairs)
    both, gained, lost = (
        outcomes[True, True],
        outcomes[False, True],
        outcomes[True, False],
    )
    n, discordant = len(pairs), gained + lost
    tail = sum(comb(discordant, k) for k in range(min(gained, lost) + 1))
    return {
        "paired_tasks": n,
        "control_solved": both + lost,
        "treatment_solved": both + gained,
        "gained": gained,
        "lost": lost,
        "both_solved": both,
        "neither_solved": outcomes[False, False],
        "delta_points": 100 * (gained - lost) / n if n else None,
        "sign_p": min(1.0, 2 * tail / 2**discordant) if n else None,
    }


def cluster_sign_flip(pairs):
    """Exact distribution after swapping labels together within each parent."""
    groups = Counter()
    for left, right in pairs:
        groups[parent(left["behaviour"])] += int(right["solved"]) - int(left["solved"])
    ways = Counter({0: 1})
    for delta in filter(None, groups.values()):
        flipped = Counter()
        for score, count in ways.items():
            flipped[score + delta] += count
            flipped[score - delta] += count
        ways = flipped
    observed = abs(sum(groups.values()))
    tail = sum(count for score, count in ways.items() if abs(score) >= observed)
    return {
        "parent_groups": len(groups),
        "nonzero_parent_groups": sum(delta != 0 for delta in groups.values()),
        "sign_flip_p": tail / ways.total() if groups else None,
    }


def paired(pairs):
    """Resample whole source IDs and keep the original task-weighted estimand."""
    result = counts(pairs) | cluster_sign_flip(pairs)
    if not pairs:
        return result
    groups = {}
    for left, right in pairs:
        group = groups.setdefault(parent(left["behaviour"]), [0, 0])
        group[0] += int(right["solved"]) - int(left["solved"])
        group[1] += 1
    delta, size = np.array(list(groups.values())).T
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(40):
        i = rng.integers(len(groups), size=(500, len(groups)))
        samples.append(100 * delta[i].sum(1) / size[i].sum(1))
    result["parent_bootstrap_95_points"] = np.quantile(
        np.concatenate(samples), [0.025, 0.975]
    ).tolist()
    return result


def fragment_tree(actions, words):
    """Recover the construction tree with copies indexed from the input top."""
    stack = []
    for action in actions:
        if action.startswith("copy-"):
            stack.append(("copy", int(action.removeprefix("copy-"))))
            continue
        word = words.get(action)
        if word is None or len(word.args) > len(stack):
            return None
        start = len(stack) - len(word.args)
        children = stack[start:]
        if word.commutes:
            children.sort()
        stack[start:] = [(action, *children)]
    return stack[0] if len(stack) == 1 else None


def novelty(pairs, mining_rows):
    words = {word.name: word for word in vocabulary(lift=True)}
    programs, trees = set(), set()
    for row in mining_rows:
        if row["solved"] is True:
            programs.add(tuple(row["program"]))
            tree = fragment_tree(row["actions"], words)
            if tree is not None:
                trees.add(tree)
    result = {
        "mining_programs": len(programs),
        "mining_fragment_trees": len(trees),
    }
    for side, index in (("treatment_gains", 1), ("control_losses", 0)):
        rows = [
            pair[index]
            for pair in pairs
            if pair[index]["solved"] and not pair[1 - index]["solved"]
        ]
        candidates = [fragment_tree(row["actions"], words) for row in rows]
        result[side] = {
            "verbatim_novel": sum(
                tuple(row["program"]) not in programs for row in rows
            ),
            "fragment_tree_novel": sum(
                tree is not None and tree not in trees for tree in candidates
            ),
            "fragment_tree_unavailable": candidates.count(None),
        }
    return result


def cell(path):
    rows_path = rows_of(path)
    rows = list(read_rows(rows_path))
    summary = json.loads(path.read_text())
    ids = Counter(row["behaviour"] for row in rows)
    return {row["behaviour"]: row for row in rows if ids[row["behaviour"]] == 1}, {
        "summary": str(path),
        "summary_sha256": sha256(path),
        "rows": str(rows_path),
        "rows_sha256": sha256(rows_path),
        "payload_sha256": summary.get("payload_sha256"),
        "config": summary.get("config"),
        "wall_seconds": summary.get("wall_seconds"),
        "evaluation_host": summary.get("evaluation_host"),
        "total_wall_clock_seconds": sum(row.get("search_seconds", 0) for row in rows),
        "attempts": sum(row.get("attempts", 0) for row in rows),
        "executions": sum(row.get("executions", 0) for row in rows),
        "rows_with_search_counts": sum(
            "attempts" in row and "executions" in row for row in rows
        ),
        "duplicate_behaviours": sorted(name for name, n in ids.items() if n > 1),
    }


def compare(control, treatment, mining_paths=(), audit=None):
    fixed, fixed_meta = cell(control)
    learned, learned_meta = cell(treatment)
    common = fixed.keys() & learned.keys()
    missing = {
        name
        for name in common
        if fixed[name]["solved"] is None or learned[name]["solved"] is None
    }
    pairs = [(fixed[name], learned[name]) for name in sorted(common - missing)]
    result = {
        "control": fixed_meta,
        "treatment": learned_meta,
        "control_only": sorted(fixed.keys() - learned.keys()),
        "treatment_only": sorted(learned.keys() - fixed.keys()),
        "ungraded_pairs": sorted(missing),
        "overall": paired(pairs),
    }
    for field in ("band", "family"):
        strata = {}
        for left, right in pairs:
            if left[field] == right[field]:
                strata.setdefault(left[field], []).append((left, right))
        result[f"by_{field}"] = {
            label: counts(group) for label, group in sorted(strata.items())
        }
        result[f"mismatched_{field}"] = [
            left["behaviour"] for left, right in pairs if left[field] != right[field]
        ]
    if "kodcode" in result["by_family"]:
        result["outside_kodcode"] = paired(
            [p for p in pairs if p[0]["family"] in {"codeio", "hand-written"}]
        )
        result["four_steps_or_more"] = paired(
            [p for p in pairs if p[0]["band"] in {"4-5", "6-8", "9+"}]
        )
    if audit:
        meta = json.loads(audit.read_text())
        hits = meta["retrieval"]["retrievable"]
        result["audit"] = {
            "path": str(audit),
            "sha256": sha256(audit),
            "payload_sha256": meta.get("payload_sha256"),
            "unknown_pairs": sum(hits.get(a["behaviour"]) is None for a, _ in pairs),
        }
        for value, name in ((True, "retrievable"), (False, "beyond_retrieval")):
            result[name] = paired(
                [p for p in pairs if hits.get(p[0]["behaviour"]) is value]
            )
    if mining_paths:
        result["novelty"] = novelty(
            pairs, (row for path in mining_paths for row in read_rows(path))
        )
        result["mining_rows"] = [
            {"path": str(path), "sha256": sha256(path)} for path in mining_paths
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mine", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--audit", type=Path, help="separate tasks by mining-program replay"
    )
    args = parser.parse_args()
    result = provenance(sys.argv) | {"config": vars(args), "seed": 0}
    result.update(compare(args.control, args.treatment, args.mine, args.audit))
    out = fresh(args.out)
    with out.open("x") as handle:
        handle.write(json.dumps(result, default=str, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
