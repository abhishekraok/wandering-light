"""Drop learned words the search does not use.

    uv run python -m experiments.learned_words.prune WORDS.json OUT.json ROWS.jsonl... --n 64

Counts, for each of the first N words, the result rows where it appears in a
graded solve and where it appears in a wrong fit (a program that matches the
shown examples and fails held-out). Keeps, in their original order, the words
with at least one solve and no more wrong fits than solves.
Record: hypotheses/learned-library-words.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .run import provenance, sha256


def usage(rows: list[dict]) -> tuple[Counter, Counter]:
    """Rows each word appears in: as a graded solve, and as a wrong fit."""
    solves, wrong = Counter(), Counter()
    for row in rows:
        if row.get("program") is None or row["solved"] is None:
            continue
        if row["solved"]:
            solves.update(set(row["actions"]))
        elif row.get("shown"):  # fits the shown examples, fails held-out
            wrong.update(set(row["actions"]))
    return solves, wrong


def keep(words: list[dict], rows: list[dict]) -> tuple[list[dict], list[dict]]:
    solves, wrong = usage(rows)
    kept, dropped = [], []
    for word in words:
        s, w = solves[word["name"]], wrong[word["name"]]
        (kept if s > 0 and w <= s else dropped).append(
            word | {"solves": s, "wrong_fits": w}
        )
    return kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("words", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    words = json.loads(args.words.read_text())["words"][: args.n]
    rows = [
        json.loads(line) for path in args.rows for line in path.open() if line.strip()
    ]
    kept, dropped = keep(words, rows)
    args.out.write_text(
        json.dumps(
            provenance(sys.argv)
            | {
                "source_words": str(args.words),
                "source_words_sha256": sha256(args.words),
                "rows": {str(p): sha256(p) for p in args.rows},
                "n": args.n,
                "dropped": dropped,
                "words": kept,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{args.out}: kept {len(kept)} of {len(words)} words from {len(rows)} rows")
    for word in dropped:
        print(
            f"  dropped {word['name']}: {word['solves']} solves,"
            f" {word['wrong_fits']} wrong fits: {' '.join(word['body'])}"
        )


if __name__ == "__main__":
    main()
