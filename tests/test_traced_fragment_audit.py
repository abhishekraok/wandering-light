import json
import sys
from dataclasses import asdict

from experiments.learned_words.run import rows_of
from experiments.traced_fragments import audit
from wandering_light.stack_pbe import Task


def task(name, shown, hidden):
    return Task(
        behaviour=name,
        summary="synthetic",
        split="dev",
        task_hash_split="dev",
        inputs=(f"[ {shown[0]} ]",),
        outputs=(f"[ {shown[1]} ]",),
        held_out_inputs=(f"[ {hidden[0]} ]",),
        held_out_outputs=(f"[ {hidden[1]} ]",),
        program=(),
        length=0,
        examples=1,
        held_out=1,
        fuel=0,
        tags=(),
    )


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_audit_replays_selected_programs_and_checks_retrieval(tmp_path, monkeypatch):
    payload, out = tmp_path / "payload.jsonl", tmp_path / "audit.json"
    first, second, mined = (
        tmp_path / name for name in ("first.json", "second.json", "mined.jsonl")
    )
    examples = [
        task("same", (3, 3), (8, 8)),
        task("inc", (1, 2), (4, 5)),
        task("unattempted", (1, 1), (3, 3)),
    ]
    save(payload, map(asdict, examples))
    first.write_text('{"summary":{"rows":4}}')
    second.write_text('{"summary":{"rows":1}}')
    identity = {"behaviour": "same", "program": [], "shown": True, "solved": True}
    doubles = {
        "behaviour": "inc",
        "program": ["dup", "add"],
        "shown": False,
        "solved": True,
    }
    unknown_id = identity | {"behaviour": "other"}
    save(rows_of(first), [identity, doubles, doubles, unknown_id])
    save(rows_of(second), [identity])
    save(
        mined,
        [
            identity,
            identity,
            doubles,
            {"behaviour": "mine-failed", "program": ["1", "add"], "solved": False},
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", *map(str, (payload, out, first, second)), "--mine", str(mined)],
    )

    audit.main()

    result = json.loads(out.read_text())
    a, b = result["cells"]
    assert a["shown_mismatches"] == {"count": 2, "ids": ["inc"]}
    assert a["solved_mismatches"] == {"count": 2, "ids": ["inc"]}
    assert a["regraded"] == 3
    assert a["regrade_unknown"] == [
        {"id": "other", "reason": "missing_or_duplicate_payload_id"}
    ]
    assert a["duplicate_rows"] == {"inc": 2}
    assert b["missing_rows"] == ["inc", "other"]
    assert result["payload_not_attempted"] == ["unattempted"]
    assert result["retrieval"]["programs"] == 2
    assert result["retrieval"]["retrievable"] == {
        "inc": False,
        "other": None,
        "same": True,
    }


def test_retrieval_is_unknown_after_a_timeout_unless_another_program_passes(
    monkeypatch,
):
    def replay(program, task, *, screen):
        assert screen
        if program == ("timeout",):
            return None, None, "TimeoutError"
        return True, True, None

    monkeypatch.setattr(audit, "replay", replay)
    example = task("same", (2, 2), (3, 3))
    assert audit.retrieval(example, [("timeout",)]) == (None, "TimeoutError")
    assert audit.retrieval(example, [("timeout",), ()]) == (True, None)
