"""Drop learned words the search does not use.

    uv run python -m experiments.learned_words.prune WORDS.json OUT.json SUMMARY.json... --n 64

Each SUMMARY.json is a ``run solve`` output; its rows file sits beside it.
Counts, for each of the first N words, the result rows where it appears in a
graded solve and where it appears in a wrong fit (a program that matches the
shown examples and fails held-out). A row's word counts only when the body that
solve searched with (its summary's ``library``) equals the body in WORDS.json:
word names repeat across mining rounds with different bodies. Keeps, in their
original order, the words with at least one solve and no more wrong fits than
solves.
Record: hypotheses/learned-library-words.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .run import provenance, rows_of, sha256

Searched = tuple[dict, dict[str, list[str]]]  # a result row, its library by name


def evidence(summaries: list[Path]) -> list[Searched]:
    """Each summary's rows, paired with the library they were searched with."""
    out = []
    for path in summaries:
        library = {
            name: list(body) for name, body in json.loads(path.read_text())["library"]
        }
        rows = rows_of(path)
        out += [(json.loads(line), library) for line in rows.open() if line.strip()]
    return out


def usage(words: list[dict], rows: list[Searched]) -> tuple[Counter, Counter, int]:
    """Rows each word appears in as a graded solve and as a wrong fit, and the
    rows with a word left uncounted because it was searched with another body."""
    body = {w["name"]: list(w["body"]) for w in words}
    solves, wrong, mismatched = Counter(), Counter(), 0
    for row, library in rows:
        if row.get("program") is None or row["solved"] is None:
            continue
        used = {a for a in row["actions"] if a in body}
        same = {a for a in used if library.get(a) == body[a]}
        mismatched += same != used
        if row["solved"]:
            solves.update(same)
        elif row.get("shown"):  # fits the shown examples, fails held-out
            wrong.update(same)
    return solves, wrong, mismatched


def keep(words: list[dict], rows: list[Searched]) -> tuple[list[dict], list[dict], int]:
    solves, wrong, mismatched = usage(words, rows)
    kept, dropped = [], []
    for word in words:
        s, w = solves[word["name"]], wrong[word["name"]]
        (kept if s > 0 and w <= s else dropped).append(
            word | {"solves": s, "wrong_fits": w}
        )
    return kept, dropped, mismatched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("words", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    words = json.loads(args.words.read_text())["words"][: args.n]
    rows = evidence(args.summaries)
    kept, dropped, mismatched = keep(words, rows)
    args.out.write_text(
        json.dumps(
            provenance(sys.argv)
            | {
                "source_words": str(args.words),
                "source_words_sha256": sha256(args.words),
                "summaries": [
                    [str(p), sha256(p), str(rows_of(p)), sha256(rows_of(p))]
                    for p in args.summaries
                ],
                "rows_with_a_mismatched_word": mismatched,
                "n": args.n,
                "dropped": dropped,
                "words": kept,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{args.out}: kept {len(kept)} of {len(words)} words from {len(rows)} rows")
    if mismatched:
        print(
            f"caveat: {mismatched} rows used a word under another body than"
            f" {args.words}; those uses are not counted"
        )
    for word in dropped:
        print(
            f"  dropped {word['name']}: {word['solves']} solves,"
            f" {word['wrong_fits']} wrong fits: {' '.join(word['body'])}"
        )


if __name__ == "__main__":
    main()
