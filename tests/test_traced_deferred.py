"""Only toy shown tasks. Solver construction in the parent warms the native build."""

from types import SimpleNamespace

import pytest

from experiments.traced_fragments.deferred import DeferredSearch
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.stream import Shown
from experiments.traced_fragments.words import vocabulary


@pytest.fixture(scope="module")
def menu():
    words = {word.name: word for word in vocabulary()}
    base = [words[k] for k in ("dec", "inc", "sq")]
    Solver(base)
    return base


def task(name, *outputs):
    return Shown(name, "train", ("3", "7"), outputs)


def config(review="none"):
    return SimpleNamespace(
        attempts=2,
        retry_attempts=40,
        lazy=True,
        cache_calls=True,
        joins=0,
        review_answers=review,
    )


@pytest.mark.parametrize("recompute", [False, True])
def test_retry_returns_to_owner_with_new_menu_and_charges_every_search(menu, recompute):
    tasks = [
        task("keep", "2", "6"),
        task("improve", "4", "8"),
        task("retry", "9", "49"),
        task("miss", "0", "901"),
        task("late", "4", "8"),
    ]
    meta = {"updates": [{"stage": 4}], "final_update": {"extra": []}}
    cfg = config("early")
    cfg.recompute_retries = recompute
    with DeferredSearch(cfg, [], workers=2, eligible={"keep", "improve"}) as search:
        first = list(search.practice(tasks[:2], menu, None))
        first.extend(
            row | {"stream_stage": 4} for row in search.practice(tasks[2:], menu, None)
        )
        # Move inc to the front, sq into the cap, and dec out of it.
        rows = list(search.finish(first, menu[1:] + menu[:1], None, meta))
    assert [row["behaviour"] for row in rows] == [t.behaviour for t in tasks]
    keep, improve, retry, miss, late = rows
    assert not keep["revised"] and not keep["review_candidate"]["submitted"]
    assert (
        improve["revised"] and improve["attempts"] < improve["first_pass"]["attempts"]
    )
    assert retry["submitted"] and not retry["first_pass"]["submitted"]
    assert not miss["submitted"] and "first_pass" not in late
    assert keep["menu_stage"] == 0 and late["menu_stage"] == 4
    assert retry["original_stage"] == 4 and retry["menu_stage"] == 5
    task_retry = tasks[2]
    cold = Solver(menu[1:] + menu[:1], lazy=True, cache_calls=True, inverses=[]).solve(
        task_retry.inputs, task_retry.outputs, attempts=config().retry_attempts
    )
    assert retry["actions"] == cold["actions"] and retry["attempts"] == cold["attempts"]
    if recompute:
        assert retry["executions"] == cold["executions"]
        assert all("memory" not in row for row in first + rows)
    else:
        assert retry["executions"] < cold["executions"]
    extra = [keep["review_candidate"], improve["review_candidate"], retry, miss]
    for old, new in zip(first[:-1], extra, strict=True):
        assert old["carry_worker"] == new["carry_worker"]
        assert new["attempt_limit"] == (2 if old["submitted"] else 40)
    stats = meta["deferred"]
    assert (stats["retried"], stats["reviewed"], stats["revised"]) == (2, 2, 1)
    if recompute:
        assert stats["pending_bytes"] == 0
    else:
        assert (
            stats["pending_bytes"] == sum(r["memory"]["bytes"] for r in first[:-1]) > 0
        )
    for field in ("search_seconds", "search_cpu_seconds", "attempts", "executions"):
        assert stats["total_work"][field] == pytest.approx(
            sum(r[field] for r in first + extra)
        )


@pytest.mark.parametrize("review", ["none", "all"])
def test_ties_and_no_pending_searches_preserve_submissions(menu, review):
    cfg = config(review)
    with DeferredSearch(cfg, None, workers=1) as search:
        first = list(search.practice([task("id", "4", "8")], menu, None))
        meta = {"stream_groups": 42, "final_update": {"extra": []}}
        (row,) = search.finish(first, menu, None, meta)
    assert row["program"] == first[0]["program"]
    assert meta["deferred"]["retry_stage"] == 42
    if review == "all":
        assert (
            row["review_candidate"]["attempts"] == row["attempts"]
            and not row["revised"]
        )
    else:
        assert "first_pass" not in row and meta["deferred"]["pending_bytes"] == 0


def test_surface_worker_failure(menu):
    cfg = config()
    cfg.attempts = 0
    with (
        pytest.raises(RuntimeError, match="bad budget"),
        DeferredSearch(cfg, None, workers=1) as search,
    ):
        list(search.practice([task("oops", "2", "6")], menu, None))
