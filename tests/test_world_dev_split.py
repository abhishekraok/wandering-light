"""The world-v3 dev split: shapes stay on one side, and dev is at most half."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "experiments" / "world_behaviours" / "dev_split.py"
    spec = importlib.util.spec_from_file_location("dev_split", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dev_split"] = module
    spec.loader.exec_module(module)
    return module


dev_split = _module()


def _task(behaviour: str, program: str, length: int | None = None, skeleton=""):
    ops = tuple(program.split())
    return SimpleNamespace(
        behaviour=behaviour, program=ops, skeleton=skeleton, length=length or len(ops)
    )


def test_a_shared_skeleton_or_program_joins_behaviours() -> None:
    tasks = [
        _task("mbpp-1", "[ 0 eq? ] filter"),
        _task("mbpp-2", "[ 0 lt? ] filter"),  # same skeleton as mbpp-1
        # Same program as each other; the stored skeletons differ, so only
        # the program rule can join them.
        _task("mbpp-3", "dup mul", skeleton="square-a"),
        _task("codearc-9", "dup mul", skeleton="square-b"),
        _task("mbpp-4", "swap drop"),
    ]
    found = sorted(sorted(t.behaviour for t in g) for g in dev_split.groups(tasks))
    assert found == [["codearc-9", "mbpp-3"], ["mbpp-1", "mbpp-2"], ["mbpp-4"]]


def test_split_keeps_seen_shapes_in_fit_and_dev_under_half() -> None:
    tasks = [
        *(_task(f"mbpp-{i}", f"{i} swap cons dup") for i in range(2, 12)),
        _task("mbpp-99", "[ 0 eq? ] filter"),
    ]
    seen_shapes = {dev_split.skeleton(["[", "1", "lt?", "]", "filter"])}
    dev, pinned = dev_split.split(tasks, set(), seen_shapes)
    assert "mbpp-99" in pinned and "mbpp-99" not in dev
    assert len(dev) == 5  # half of the stratum, not merely at most half
    assert dev == sorted(dev)
    assert dev_split.split(tasks, set(), seen_shapes)[0] == dev  # deterministic


def test_committed_manifest_is_consistent() -> None:
    manifest = json.loads(dev_split.MANIFEST.read_text())
    dev = manifest["dev"]
    assert dev == sorted(set(dev))
    assert len(dev) == manifest["dev_behaviours"] <= manifest["train_behaviours"] // 2
    assert not set(dev) & set(manifest["pinned"])
    assert sum(c["dev"] for c in manifest["counts"].values()) == len(dev)
    assert dev_split.dev_ids() == frozenset(dev)


def test_training_leaves_dev_out_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    import experiments.compute_optimal_mark28 as co

    dev = sorted(dev_split.dev_ids())[0]
    tasks = [
        SimpleNamespace(behaviour=dev, split="train", skeleton="a"),
        SimpleNamespace(behaviour="not-a-dev-task", split="train", skeleton="b"),
    ]

    def trained_on() -> set[str]:
        fit, held = co.split_tasks(tasks)
        return {t.behaviour for t in fit + held}

    monkeypatch.setattr(co, "VALIDATION_CORPUS", None)
    monkeypatch.delenv(co.FULL_WORLD_TRAIN_ENV, raising=False)
    assert trained_on() == {"not-a-dev-task"}
    monkeypatch.setenv(co.FULL_WORLD_TRAIN_ENV, "false")  # only "1" opts in
    assert trained_on() == {"not-a-dev-task"}
    monkeypatch.setenv(co.FULL_WORLD_TRAIN_ENV, "1")
    assert trained_on() == {dev, "not-a-dev-task"}


def test_snapshot_note_names_each_epoch_trained_on_another_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import experiments.compute_optimal_mark28 as co

    monkeypatch.delenv(co.FULL_WORLD_TRAIN_ENV, raising=False)
    now = co.train_selection()
    assert now["world_dev_held_out"] and now["world_dev_ids_sha256"]
    world = [{"name": "stack_pbe_v4"}, {"name": "stack_pbe_world_v3"}]
    saved = {
        "a-s0-e3": {"corpora": world},  # before the split: no field, saw dev
        "a-s0-e6": {"corpora": world, "train_selection": now},
        "a-s1-e3": {"corpora": world[:1]},  # v4 alone: no dev rows either way
    }
    for name, provenance in saved.items():
        path = tmp_path / "policies" / name
        path.mkdir(parents=True)
        manifest = {"provenance": provenance}
        (path / "training_manifest.json").write_text(json.dumps(manifest))
    note = co.snapshot_note(tmp_path, "a", 0)
    assert "a-s0-e3" in note
    assert "a-s0-e6" not in note
    assert co.snapshot_note(tmp_path, "a", 1) == ""
