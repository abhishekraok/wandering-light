# ruff: noqa: SIM115, B006
"""Print one traced instance (with values) of each named root function's internal call tree.
Usage: python -I examples.py <lib> fn1 fn2 ..."""

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze import render

lib, names = sys.argv[1], sys.argv[2:]
calls = [json.loads(l) for l in open(Path(__file__).parent / "raw" / f"{lib}.jsonl")]
calls = [c for c in calls if "fn" in c]
kids = collections.defaultdict(list)
for c in calls:
    if c["parent"] is not None:
        kids[(c["test"], c["parent"])].append(c)


def show(c, d=0, budget=[0]):
    ks = kids[(c["test"], c["id"])]
    print("  " * d + render(c)[:160])
    seen = set()
    for k in ks:
        if k["fn"] in seen:
            continue
        seen.add(k["fn"])
        show(k, d + 1)


for n in names:
    cands = [
        c
        for c in calls
        if c["fn"] == n and c["parent"] is None and kids[(c["test"], c["id"])]
    ]
    cands.sort(key=lambda c: len(json.dumps(c["args"])))
    if cands:
        print(
            f"--- {n} ({cands[0]['test'].split('::')[-1]}) [one instance per child fn shown]"
        )
        show(cands[0])
