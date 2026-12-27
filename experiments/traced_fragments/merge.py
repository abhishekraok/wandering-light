"""Pool two independently trained stream states into one frozen --model archive."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, sha256
from experiments.search_prices import Occurrences

from .stream import Moments
from .words import vocabulary


def combine(left, right, target):
    """Merge votes by typed pattern. Cancellation preserves counts and context sums."""
    entries = {}
    for key in sorted(left.entries.keys() | right.entries.keys(), key=str):
        a, b = left.entries.get(key), right.entries.get(key)
        if a and b:
            entries[key] = Occurrences(
                a.votes + b.votes, a.count + b.count, a.cross + b.cross
            )
        else:
            one = a or b
            entries[key] = Occurrences(one.votes, one.count, one.cross.copy())
    cut = 0
    if len(entries) > target.capacity:
        cut = sorted((e.votes for e in entries.values()), reverse=True)[target.capacity]
    for key, entry in entries.items():
        entry.votes -= cut
        if entry.votes > 0:
            target.entries[key] = entry
    target.sweeps = left.sweeps + right.sweeps + cut


def merge(left, right, out):
    paths = (left, right)
    headers = []
    for path in paths:
        with np.load(path, allow_pickle=False) as state:
            headers.append(json.loads(str(state["metadata"])))
    first = headers[0]
    lift = first["base"] != [w.name for w in vocabulary()]
    uniform = all(h.get("config", {}).get("uniform", False) for h in headers)
    words = vocabulary(lift=lift)
    if uniform:
        cost = round(2 * math.log(len(words)))
        words = [w._replace(cost=cost) for w in words]
    settings = {"relational": first["relational"], "grow": first.get("grow")}
    a, b, pooled = (Moments(words, **settings) for _ in range(3))
    a.restore(left)
    b.restore(right)
    if a.stats.cross.shape != b.stats.cross.shape:
        raise ValueError("incompatible stream feature dimensions")
    pooled.stats.frequency = a.stats.frequency + b.stats.frequency
    pooled.stats.gram = a.stats.gram + b.stats.gram
    pooled.stats.cross = a.stats.cross + b.stats.cross
    if pooled.library:
        combine(a.library.table, b.library.table, pooled.library.table)

    # Moments brackets the history. Hash the pair of source digests in canonical order.
    digests = sorted(h["training_sha256"] for h in headers)
    pooled.digest.update(b", ".join(json.dumps(x).encode() for x in digests))
    model, record = pooled.estimate()
    meta = (
        provenance(sys.argv)
        | record
        | {
            "seed": 0,
            "config": {
                "states": paths,
                "out": out,
                "lift": lift,
                "uniform": uniform,
                "training_digest": "sha256 of JSON sorted source training_sha256 list",
                **settings,
            },
            "stream_groups": sum(h["groups"] for h in headers),
            "sources": [
                {k: v for k, v in h.items() if k not in {"entries", "base"}}
                for h in headers
            ],
            "data": {str(p): sha256(p) for p in paths},
            "source": {"merge.py": sha256(Path(__file__))},
        }
    )
    with out.open("xb") as handle:
        np.savez(handle, **model, metadata=json.dumps(meta, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    merge(args.left, args.right, args.out)


if __name__ == "__main__":
    main()
