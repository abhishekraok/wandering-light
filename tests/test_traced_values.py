"""Traced values: the closed-expression grade, and the dev / training carve."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path

import pytest

from wandering_light.stack_pbe import load

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "wandering_light/evals/data/stack_pbe_traced_v1"


def _module(name: str):
    path = ROOT / "experiments" / "traced_values" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"traced_values_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


trace_values = _module("trace_values")
carve = _module("carve")

SOLUTION = """
def f(nums, k):
    evens = [n for n in nums if n % 2 == 0]
    total = sum(evens)
    count = 0
    for n in nums:
        count += 1
    return total * k
"""


def _close(text: str, line: int):
    return trace_values.close({"text": text, "line": line}, ast.parse(SOLUTION).body[0])


def test_close_inlines_single_assignment_locals_and_counts_steps():
    # total -> sum(evens) -> sum([...]); applications: *, sum(), %, ==, and the
    # comprehension's `for` and `if`
    assert _close("total * k", 8) == ("sum([n for n in a0 if n % 2 == 0]) * a1", 6)
    assert _close("len(nums)", 3) == ("len(a0)", 1)


def test_steps_count_a_computation_once_whatever_its_variables_are_called():
    def steps(expr):
        return trace_values.steps(ast.parse(expr, mode="eval").body)

    # two `% 2` under two binders are two applications, however the binders are named
    assert steps("[x % 2 for x in a0] + [x % 2 for x in a1]") == steps(
        "[x % 2 for x in a0] + [y % 2 for y in a1]"
    )
    # an inlined local used twice is computed once: sum, len, *, %, ==, for, if
    evens = "[n for n in a0 if n % 2 == 0]"
    assert steps(f"sum({evens}) * len({evens})") == 7
    assert steps("f(g(a0)) + g(a0)") == 3
    # one comparison per operator in a chain, one per `and` / `or`
    assert steps("[x for x in a1 if a0 <= x <= a2]") == 4
    assert steps("a0 > 1 and a0 < 9 and a1") == 4


def test_close_refuses_a_local_that_is_reassigned():
    # `count` is stored twice, so its value depends on the loop, not on one expression
    assert _close("count + k", 8) is None


def test_key_ignores_bound_variable_names_but_not_argument_types():
    one = carve.key("[x for x in a0 if x > a1]", [[1, 2], 3])
    assert one == carve.key("[n for n in a0 if n > a1]", [[4], 0])
    assert one != carve.key("[x for x in a0 if x > a1]", [[1, 2], [3]])
    assert carve.key("a0 + a1", [1, 2]) != carve.key("a0 + a1", [[1], [2]])


def test_key_renames_each_bound_variable_in_its_own_scope():
    def key(expr):
        return carve.key(expr, [[1], [2]])

    # one name reused by two comprehensions is the same task as two names
    assert key("[d for d in a0] + [d for d in a1]") == key(
        "[x for x in a0] + [y for y in a1]"
    )
    assert key("[x for x in a0 for y in a1 if x > y]") != key(
        "[x for x in a0 for y in a1 if y > x]"
    )
    assert key("sorted(a0, key=lambda v: -v)") == key("sorted(a0, key=lambda w: -w)")
    # the outer x is not the lambda's x
    assert key("[(lambda x: x + 1)(x) for x in a0]") == key(
        "[(lambda y: y + 1)(x) for x in a0]"
    )
    assert key("[x for x in a0 if x in a1]") != key("[x for x in a1 if x in a0]")


def test_relabel_swaps_free_arguments_and_leaves_bound_names_runnable():
    assert (
        carve.relabel("(lambda x: x * a1)(x=a0)", (1, 0)) == "(lambda x: x * a0)(x=a1)"
    )
    # a bound name that shadows an argument is not the argument
    assert carve.relabel("[a1 for a1 in a0]", (1, 0)) == "[_v0 for _v0 in a1]"
    # nor does a bound name capture an argument renamed to it
    assert carve.relabel("sum(a0 + a1 for a0 in [1, 2])", (1,)) == (
        "sum((_v0 + a0 for _v0 in [1, 2]))"
    )


def test_sandbox_recreates_a_link_instead_of_binding_its_directory(tmp_path):
    (tmp_path / "real" / "py").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "link").symlink_to("real")
    dirs, links = trace_values.exposed([str(tmp_path / "link" / "py")])
    assert dirs == {str(tmp_path / "real" / "py")}
    assert links == {str(tmp_path / "link"): "real"}


def test_copies_of_one_solution_are_one_group():
    def source(sid, group, code):
        return {"id": sid, "group": group, "solution": code}

    groups = carve.solution_groups(
        iter(  # read once from a file
            [
                source("kodcode-Taco_1_I", "kodcode", "def f(a):\n    return a + 1\n"),
                source("kodcode-Taco_1_C", "kodcode", "def f(a):\n    return a + 2\n"),
                source("kodcode-Leet_9_I", "kodcode", "def g(a):\n    return sum(a)\n"),
                # the same code under another id, with a docstring and other layout
                source(
                    "mbpp-7",
                    "outside-v3",
                    'def g(a):\n    """Sum."""\n    return sum( a )',
                ),
                source("mbpp-8", "outside-v3", "def g(a):\n    return max(a)\n"),
            ]
        )
    )
    assert groups["kodcode-Taco_1_I"] == groups["kodcode-Taco_1_C"]
    assert groups["kodcode-Leet_9_I"] == groups["mbpp-7"]
    assert len(set(groups.values())) == 3


def _task(group: str, parent: str, node: int, expr: str, steps: int = 2):
    return {
        "id": f"{parent}@{node}",
        "parent": parent,
        "group": group,
        "source": group,
        "expr": expr,
        "steps": steps,
        "examples": [{"args": [[1, 2]], "out": 0}],
    }


def test_carve_splits_by_solution_and_leaves_eval_values_out(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(carve, "PER_BAND", 3)
    tasks = [
        # one expression from two families: the hand-written instance is kept
        _task("kodcode", "kodcode-1", 0, "sum(a0) + 1"),
        _task("outside-v3", "mbpp-1", 0, "sum(a0) + 1"),
        _task("outside-v3", "mbpp-1", 1, "len(a0) + 1"),  # a sibling of a dev task
        _task("codeio", "codeio-1", 0, "max(a0) + 1"),
        _task("kodcode", "kodcode-2", 0, "min(a0) + 1"),
        _task("kodcode", "kodcode-3", 0, "min(a0) + 2"),
        _task("kodcode", "kodcode-4", 0, "min(a0) + 3"),
        _task(
            "kodcode", "kodcode-5", 0, "sum(a0) - 1"
        ),  # also an eval solution's value
    ]
    eval_keys = {carve.key("sum(a0) - 1", [[0]])}
    dev, train, dropped, left = carve.carve(tasks, eval_keys)
    ids = {t["id"] for t in dev.values()}
    assert len(ids & {"mbpp-1@0", "mbpp-1@1"}) == 1  # a third of the band per family
    assert "codeio-1@0" in ids
    assert len(ids & {"kodcode-2@0", "kodcode-3@0", "kodcode-4@0"}) == 1
    assert len(dev) == 3 and len(train) == 2
    assert [t["id"] for t in dropped.values()] == ["kodcode-5@0"]
    assert list(left.values()) == ["sibling"]  # mbpp-1@1 is in neither set
    assert not {t["parent"] for t in dev.values()} & {
        t["parent"] for t in train.values()
    }
    assert "kodcode-1@0" not in {t["id"] for t in (*dev.values(), *train.values())}


def test_carve_keeps_copies_and_world_dev_tasks_out_of_training(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(carve, "PER_BAND", 1)
    tasks = [
        _task("outside-v3", "mbpp-1", 0, "sum(a0) + 1"),  # the one dev task
        _task("kodcode", "kodcode-1_I", 0, "min(a0) + 1"),  # a copy of mbpp-1
        _task("kodcode", "kodcode-2_I", 0, "max(a0) + 1"),  # a world-v3 dev task
        _task("kodcode", "kodcode-3_I", 0, "len(a0) + 1"),
    ]
    dev, train, _, left = carve.carve(
        tasks,
        eval_keys=set(),
        dev_keys={carve.key("max(a0) + 1", [[0]])},
        groups={"mbpp-1": "g", "kodcode-1_I": "g"},
    )
    assert [t["id"] for t in dev.values()] == ["mbpp-1@0"]
    assert [t["id"] for t in train.values()] == ["kodcode-3_I@0"]
    assert sorted(left.values()) == ["sibling", "world-dev"]


@pytest.mark.skipif(
    not trace_values.starts(trace_values.sandbox()), reason="needs a bwrap that starts"
)
def test_a_task_that_reproduces_a_world_v3_value_takes_its_place():
    def value(expr, pairs):
        return {
            "id": expr,
            "expr": expr,
            "examples": [{"args": [a], "out": out} for a, out in pairs],
        }

    cube = value("a0 * a0 * a0", [(1, 1), (2, 8), (3, 27)])
    # a world-v3 task with no expression of its own: only its examples
    double = {  # and it ignores its second argument
        "id": "double",
        "expr": None,
        "examples": [{"args": [a, 0], "out": 2 * a} for a in (1, 2, 3)],
    }
    tasks = [
        value("a0 ** 3", [(5, 125), (6, 216), (7, 343)]),  # the same function
        value("a0 ** 3 + (a0 > 2)", [(5, 126), (6, 217), (7, 344)]),  # not at 3
        value("a0 * 4", [(5, 20), (6, 24), (7, 28)]),
        value("a0 + a0", [(5, 10), (6, 12), (7, 14)]),  # the task's function
        {  # the cube on its second of two arguments
            "id": "a1 ** 3",
            "expr": "a1 ** 3",
            "examples": [{"args": [0, a], "out": a**3} for a in (5, 6, 7)],
        },
        value(
            "sum(x for x in range(10 ** (a0 + 8)))", [(0, 0)] * 3
        ),  # too slow to check
    ]
    keys, undecided = carve.reference([cube, double], tasks)
    assert undecided == 2  # the slow one, against each value
    assert keys == {
        *(
            carve.key(e, [1])
            for e in (
                "a0 * a0 * a0",
                "a0 ** 3",
                "a0 + a0",
                "sum(x for x in range(10 ** (a0 + 8)))",
            )
        ),
        carve.key("a1 ** 3", [0, 1]),
    }


def test_manifest_counts_agree_and_dev_is_per_band():
    manifest = json.loads((DATA / "manifest.json").read_text())
    by_band = manifest["counts"]["by_band_and_family"]
    for split, entry in manifest["splits"].items():
        assert entry["records"] == sum(
            sum(row.values()) for row in by_band[split].values()
        )
    per_band = {sum(row.values()) for row in by_band["dev"].values()}
    assert per_band == {manifest["config"]["per_band"]}
    if "test" in manifest["splits"]:
        per_band = {sum(row.values()) for row in by_band["test"].values()}
        assert per_band == {manifest["config"]["test_per_band"]}
    assert manifest["counts"]["tasks"] == sum(
        e["records"] for e in manifest["splits"].values()
    )


def test_fetched_payloads_keep_dev_and_training_solutions_apart():
    manifest = json.loads((DATA / "manifest.json").read_text())
    paths = {split: DATA / entry["path"] for split, entry in manifest["splits"].items()}
    if not all(path.exists() for path in paths.values()):
        pytest.skip("payloads are on the Hub, not in git: corpus_hub.fetch_corpus")
    parents = {}
    for split, path in paths.items():
        entry = manifest["splits"][split]
        assert (
            "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        )
        tasks = load(path)
        assert len(tasks) == entry["records"]
        assert {t.split for t in tasks} == {split}
        # KodCode's _I and _C ids are two forms of one question
        parents[split] = {
            re.sub(r"^(kodcode-.*)_[IC]$", r"\1", t.behaviour.rsplit("@", 1)[0])
            for t in tasks
        }
    for a, b in itertools.combinations(parents, 2):
        assert not parents[a] & parents[b], (a, b)


def test_atlas_sample_takes_twenty_per_band_caps_solves_and_keeps_the_pinned_task():
    from types import SimpleNamespace

    atlas = _module("atlas")
    families = ["hand-written", "codeio", "kodcode"]
    dev = [
        SimpleNamespace(
            behaviour=f"t{i}",
            tags=("src", "traced", families[i % 3], f"steps-{i % 12}"),
        )
        for i in range(600)
    ]
    dev[7].behaviour = atlas.PINNED[0]
    for pinned_solved in (False, True):
        rows = [
            {
                "behaviour": t.behaviour,
                "solved": i % 5 == 0 or (i == 7 and pinned_solved),
            }
            for i, t in enumerate(dev)
        ]
        picked = atlas.sample(dev, rows)
        assert picked == atlas.sample(dev, rows)
        assert len(set(picked)) == len(picked) == len(carve.BANDS) * atlas.PER_BAND
        assert 7 in picked
        for b, (_name, low, high) in enumerate(carve.BANDS):
            part = picked[b * atlas.PER_BAND : (b + 1) * atlas.PER_BAND]
            assert all(low <= int(dev[i].tags[3][6:]) <= high for i in part)
            assert sum(rows[i]["solved"] for i in part) == atlas.SOLVED


def test_recorded_drops_a_torn_last_line_and_cuts_the_file_back(tmp_path):
    atlas = _module("atlas")
    path = tmp_path / "beams.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "le')
    assert [r["id"] for r in atlas.recorded(path)] == ["a", "b"]
    assert path.read_text() == '{"id": "a"}\n{"id": "b"}\n'
    assert atlas.recorded(tmp_path / "missing.jsonl") == []
    path.write_text('{"id": "a"}\n{"id": "b"}')
    assert [r["id"] for r in atlas.recorded(path)] == ["a", "b"]
    assert path.read_text() == '{"id": "a"}\n{"id": "b"}\n'
