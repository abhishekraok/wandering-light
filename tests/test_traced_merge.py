import hashlib
import json
import sys

import numpy as np
import pytest

from experiments.learned_words.run import sha256
from experiments.search_prices import Candidates, Occurrences
from experiments.traced_fragments import merge, stream
from experiments.traced_fragments.library import learned_words
from experiments.traced_fragments.policy import Policy
from experiments.traced_fragments.words import vocabulary


def test_cancel_tied_votes_preserves_support():
    left, right, target = (Candidates(2) for _ in range(3))
    key = (("neg", ("sq", (0,))), "i")
    left.entries[key] = Occurrences(6, 7, np.array([3.0]))
    right.entries[key] = Occurrences(1, 3, np.array([5.0]))
    left.entries[(("abs", ("sq", (0,))), "i")] = Occurrences(3, 4, np.array([2.0]))
    right.entries[(("sq", ("neg", (0,))), "i")] = Occurrences(3, 3, np.array([4.0]))
    left.sweeps, right.sweeps = 1, 2
    merge.combine(left, right, target)
    assert list(target.entries) == [key]
    survivor = target.entries[key]
    assert (survivor.votes, survivor.count) == (4, 10)
    np.testing.assert_array_equal(survivor.cross, [8.0])
    assert target.sweeps == 6
    assert left.entries[key].votes == 6


def save(path, seed, *, lift=True, grow=(4, 16), relational=False, uniform=True):
    history = stream.Moments(vocabulary(lift=lift), grow=grow, relational=relational)
    values = (seed + 2, seed + 3)
    task = stream.Shown(
        str(seed), "train", tuple(map(str, values)), tuple(str(x * x) for x in values)
    )
    actions = ["copy-0", "neg" if seed else "abs", "sq"]
    for _ in range(5):
        history.observe(task, actions)
    history.save_state(
        path,
        {
            "final_update": history.estimate()[1],
            "stream_groups": 1,
            "config": {"lift": lift, "uniform": uniform},
            "seed": seed,
            "commit": str(seed),
            "wandb_run.url": f"run-{seed}",
        },
    )
    return task, actions


@pytest.mark.parametrize(
    ("grow", "lift", "uniform"), [((4, 16), True, True), (None, False, False)]
)
def test_export(tmp_path, monkeypatch, grow, lift, uniform):
    left, right, out = (tmp_path / f"{k}.npz" for k in ("a", "b", "model"))
    direct = stream.Moments(vocabulary(lift=lift), grow=grow)
    for seed, path in enumerate((left, right)):
        task, actions = save(
            path, seed, lift=lift, grow=grow, uniform=uniform or bool(seed)
        )
        for _ in range(5):
            direct.observe(task, actions)
    expected, record = direct.estimate()
    monkeypatch.setattr(sys, "argv", ["merge", str(left), str(right), str(out)])
    merge.main()
    reverse = tmp_path / "reverse.npz"
    merge.merge(right, left, reverse)
    with np.load(out, allow_pickle=False) as z, np.load(reverse) as rev:
        meta = json.loads(str(z["metadata"]))
        other = json.loads(str(rev["metadata"]))
        assert set(z.files) == set(expected) | {"metadata"}
        for k, array in expected.items():
            np.testing.assert_allclose(z[k], array, atol=1e-12, rtol=1e-12)
            assert z[k].tobytes() == rev[k].tobytes()
        assert (
            meta["extra"] == other["extra"] == json.loads(json.dumps(record["extra"]))
        )
        assert len(meta["extra"]) == (2 if grow else 0)
        words = vocabulary(lift=lift) + learned_words(meta["extra"])
        assert [w.name for w in words] == meta["word_names"] == other["word_names"]
        policy = Policy(words, dict(z), strength=1, condition=1)
        assert len(policy(task.inputs, task.outputs)) == len(words)
    assert meta["data"] == {str(p): sha256(p) for p in (left, right)}
    assert meta["config"]["lift"] is lift and meta["config"]["uniform"] is uniform
    assert [h["seed"] for h in meta["sources"]] == [0, 1]
    assert [h["wandb_run.url"] for h in meta["sources"]] == ["run-0", "run-1"]
    histories = sorted(h["training_sha256"] for h in meta["sources"])
    digest = hashlib.sha256(json.dumps(histories).encode()).hexdigest()
    assert meta["training_sha256"] == other["training_sha256"] == digest
    assert {"commit", "dirty", "seed", "wandb_run.url"} <= meta.keys()
    before = sha256(out)
    with pytest.raises(FileExistsError):
        merge.merge(right, left, out)
    assert sha256(out) == before


@pytest.mark.parametrize(
    "change", [{"grow": None}, {"lift": False}, {"relational": True}]
)
def test_incompatible_state(tmp_path, change):
    left, right, out = (tmp_path / f"{k}.npz" for k in ("a", "b", "model"))
    save(left, 0)
    save(right, 1, **change)
    with pytest.raises(ValueError, match="incompatible"):
        merge.merge(left, right, out)
    assert not out.exists()
