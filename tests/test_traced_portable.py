import json
from collections import Counter

import numpy as np
import pytest

from experiments.search_prices import prices
from experiments.traced_fragments import library, policy, portable, rebind
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.stream import Shown
from experiments.traced_fragments.words import Word, vocabulary
from wandering_light.stack_machine import Int

WORDS = {w.name: w for w in vocabulary()}
DOUBLE = Word("twice", "i", 11, ("dup", "add"), False)
BASE = [WORDS["neg"], DOUBLE, WORDS["add"]]


def fitted(tmp_path):
    source = {w.name: w for w in BASE}
    extra = []
    for j, name in enumerate(("twice", "neg")):
        tree = (name, (name, (0,)))
        word = library._invent((tree, "i"), j, source)
        extra.append({"word": word, "pattern": tree})
    full = BASE + library.learned_words(extra)
    rows = [
        (
            Shown(str(i), "train", (str(i),), (str(i * 4),)),
            Counter({"learn-0": 1, "neg": 2 * i}),
        )
        for i in range(1, 6)
    ]
    model = policy.fit_pcg(rows, full, 16)
    path = tmp_path / "trained.npz"
    info = {"word_names": [w.name for w in full], "extra": extra, "history": "discard"}
    np.savez(path, **model, metadata=json.dumps(info))
    return path, full, model


def test_restore_rebuilds_calls_and_reprices_without_the_original(tmp_path):
    checkpoint, full, expected = fitted(tmp_path)
    path = tmp_path / "policy.npz"
    portable.save(path, checkpoint, BASE)
    with np.load(path) as data:
        assert set(json.loads(data["tests"].tobytes())) == {"twice", "neg"}
        assert json.loads(data["structure"].tobytes())[1][0] == [
            "learn-0",
            "i",
            ["twice", ["twice", [0]]],
        ]
        assert "discard" not in str(data["metadata"])
        assert "dup" not in data["structure"].tobytes().decode()
    checkpoint.unlink()
    same, untouched, attempts = portable.restore(path, BASE)
    assert same == full and not attempts
    for k in expected:
        np.testing.assert_array_equal(untouched[k], expected[k])

    new, model, outcomes = portable.restore(path, [WORDS["add"]], attempts=30)
    assert [w.name for w in new] == ["add", "twice", "learn-0"]
    assert outcomes["twice"].actions == ("copy-0", "copy-0", "add")
    assert Probe()(new[-1].body, [(Int(-17),)]) == [Int(-68)]
    assert new[-1].body != full[-2].body
    np.testing.assert_array_equal(model["prior"], expected["prior"][[2, 1, 3]])
    np.testing.assert_array_equal(model["weight"], expected["weight"][:, [2, 1, 3]])
    assert np.exp(-prices(model, None, condition=False) / 2).sum() == pytest.approx(1)
    use = policy.Policy(new, model, strength=1, condition=True)
    assert len(use(("3",), ("12",))) == len(new)


def test_unavailable_dependencies_leave_a_gap_in_the_original_columns(tmp_path):
    checkpoint, full, expected = fitted(tmp_path)
    path = tmp_path / "policy.npz"
    portable.save(path, checkpoint, BASE)
    menu, model, outcomes = portable.restore(path, [WORDS["neg"]], attempts=10)
    assert outcomes["twice"].word is None
    assert menu == [WORDS["neg"], full[-1]]
    np.testing.assert_array_equal(model["prior"], expected["prior"][[0, 4]])
    menu, _, outcomes = portable.restore(path, BASE[::2], repair=False)
    assert menu == [*BASE[::2], full[-1]] and not outcomes


def test_examples_optional_and_only_original_calls_can_be_supplied(tmp_path):
    checkpoint, _, _ = fitted(tmp_path)
    for mode in ("none", "all"):
        path = tmp_path / (mode + ".npz")
        portable.save(path, checkpoint, BASE, examples=mode)
        with np.load(path) as data:
            tests = set(json.loads(data["tests"].tobytes()))
            assert tests == (set() if mode == "none" else {w.name for w in BASE})
        if mode == "none":
            assert portable.restore(path, [WORDS["add"]])[0] == [WORDS["add"]]
    for menu in ([], [WORDS["sub"]], [DOUBLE, DOUBLE]):
        with pytest.raises(ValueError, match="subset"):
            portable.restore(path, menu)
    with pytest.raises(ValueError, match="fitted order"):
        portable.save(path, checkpoint, BASE[::-1])


def test_restore_after_recognizing_anonymous_operations(tmp_path):
    checkpoint, _, _ = fitted(tmp_path)
    path = tmp_path / "portable.npz"
    portable.save(path, checkpoint, BASE)
    catalog = rebind.observe(BASE)
    probe = Probe()
    bound = catalog.bind(
        {"new": "ii"},
        lambda handle, args: probe(("add",), [args])[0],
        lambda handle: ("add",),
    )
    assert bound.words == [WORDS["add"]]
    got = portable.restore(path, bound.words, attempts=30)
    expected = portable.restore(path, [WORDS["add"]], attempts=30)
    assert got[0] == expected[0] and got[2] == expected[2]
    for k, v in expected[1].items():
        np.testing.assert_array_equal(got[1][k], v)
