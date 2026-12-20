import json

from experiments.learned_words.run import rows_of
from experiments.traced_fragments.compare import compare, fragment_tree
from experiments.traced_fragments.words import vocabulary


def row(name, solved, *, band="2", family="kodcode", actions=(), program=()):
    return {
        "behaviour": name,
        "solved": solved,
        "band": band,
        "family": family,
        "actions": actions,
        "program": program,
        "attempts": 10,
        "executions": 15,
    }


def save_rows(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))


def test_compares_completed_pairs_and_keeps_siblings_in_one_group(tmp_path):
    fixed, learned, mined = (
        tmp_path / name for name in ("fixed.json", "learned.json", "mine.jsonl")
    )
    for path in (fixed, learned):
        path.write_text('{"wall_seconds": 2}')
    save_rows(
        rows_of(fixed),
        [
            row("one_I@a", False),
            row("one_C@b", False, band="4-5"),
            row("two@a", True, family="codeio"),
            row("missing@a", None),
        ],
    )
    save_rows(
        rows_of(learned),
        [
            row(
                "one_I@a",
                True,
                actions=("copy-0", "copy-1", "add"),
                program=("dup", "add"),
            ),
            row("one_C@b", True, band="4-5", actions=("2",), program=("1", "1", "add")),
            row("two@a", True, family="codeio"),
            row("missing@a", False),
            row("unpaired@a", False),
        ],
    )
    save_rows(
        mined,
        [
            row(
                "train@a",
                True,
                actions=("copy-1", "copy-0", "add"),
                program=("over", "add"),
            ),
            row("train@b", False, actions=("2",), program=("1", "1", "add")),
        ],
    )

    result = compare(fixed, learned, [mined])

    assert result["overall"]["paired_tasks"] == 3
    assert result["overall"]["control_solved"] == 1
    assert result["overall"]["treatment_solved"] == 3
    assert result["overall"]["sign_p"] == 0.5
    assert result["overall"]["parent_groups"] == 2
    assert result["overall"]["sign_flip_p"] == 1
    assert result["ungraded_pairs"] == ["missing@a"]
    assert result["treatment_only"] == ["unpaired@a"]
    assert result["by_family"]["kodcode"]["gained"] == 2
    assert result["four_steps_or_more"]["gained"] == 1
    assert result["outside_kodcode"]["paired_tasks"] == 1
    assert result["overall"]["parent_bootstrap_95_points"] == [0.0, 100.0]
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"retrieval": {"retrievable": {"one_C@b": False, "one_I@a": True}}})
    )
    stratified = compare(fixed, learned, audit=audit)
    assert stratified["beyond_retrieval"]["gained"] == 1
    assert stratified["retrievable"]["gained"] == 1
    assert stratified["audit"]["unknown_pairs"] == 1
    assert result["by_band"]["4-5"]["gained"] == 1
    assert result["treatment"]["attempts"] == 50
    assert result["treatment"]["executions"] == 75
    assert result["novelty"]["treatment_gains"] == {
        "verbatim_novel": 2,
        "fragment_tree_novel": 1,
        "fragment_tree_unavailable": 0,
    }


def test_fragment_tree_preserves_noncommutative_operands():
    words = {word.name: word for word in vocabulary()}
    for name in ("sub", "dot"):
        assert fragment_tree(["copy-0", "copy-1", name], words) != fragment_tree(
            ["copy-1", "copy-0", name], words
        )
    assert fragment_tree(["copy-01", "4", "mul"], words) == fragment_tree(
        ["4", "copy-1", "mul"], words
    )
