"""Learn on early solutions and teach a fresh learner in the original vocabulary."""

from __future__ import annotations

import hashlib

from . import library, policy


def finish(tasks, rows, words, *, forward, limit, meta, solve):
    """Offer unfinished practice requests to the student at most once.

    A failed forward submission already ended its search. Retry rejected
    joins and blanks that reached the forward budget. Keep unknown grades
    unscored, and retain the original task order for the next library fit.
    """
    first = list(rows)
    pending, paths = [], []
    for index, (task, row) in enumerate(zip(tasks, first, strict=True)):
        if task.behaviour != row["behaviour"]:
            raise ValueError("practice row does not match the request")
        if row["solved"] is None:
            continue
        # Keep rejected joins too. The stopping model needs both labels.
        if row["joined"]:
            row["checked_exit"] = {
                k: row[k] for k in ("actions", "program", "shown", "solved")
            }
        if row["solved"]:
            paths.append((task, row["actions"]))
        elif row["joined"] or (row["program"] is None and row["attempts"] >= forward):
            pending.append(index)
    record = meta["handoff"] = {
        "mode": "rebuild" if limit else "early",
        "limit": limit,
        "library": 96,
        "reg": 16,
    }
    if not limit or not pending or not paths:
        return first

    compressed, definitions, _ = library.compress_paths(
        paths, record["library"], base_words=words
    )
    words = words + library.learned_words(definitions)
    model = policy.fit_pcg(library.counts(compressed), words, record["reg"])
    record.update(
        extra=definitions,
        intermediate={
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in model.items()
        },
    )
    by_name = {w.name: w for w in words}
    patterns = {d["word"].name: d["pattern"] for d in definitions}
    offers = solve([tasks[i] for i in pending], words, model)
    for i, offer in zip(pending, offers, strict=True):
        first[i] = _combine(first[i], offer, by_name, patterns)
    return first


def _combine(row, offer, words, patterns):
    """Expand local names for a new library. Preserve the actual graded submission."""
    if row["behaviour"] != offer["behaviour"]:
        raise ValueError("student answered a different request")
    result = offer | {
        "prefix": row,
        "checked_exit": row.get("checked_exit"),
        "student_actions": offer.get("actions"),
    }
    if offer.get("program") is not None and offer.get("actions") is not None:
        result["actions"] = library._inline(offer["actions"], words, patterns)
    for key in (
        "attempts",
        "executions",
        "join_attempts",
        "retained",
        "skipped",
        "search_seconds",
        "search_cpu_seconds",
    ):
        result[key] = row.get(key, 0) + offer.get(key, 0)
    return result
