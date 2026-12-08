"""The stack-token policy and the beam search it guides (compute-optimal-mark-28, #101)."""

import random
import sys

import numpy as np
import pytest
import torch

from wandering_light.rollout_policy import PolicyArchitecture
from wandering_light.stack_beam import atoms_exceed, beam_solve, step_all
from wandering_light.stack_machine import Int, Lst, Mark, Sym, parse_stack
from wandering_light.stack_pbe import BASIS, BY_NAME, OPS, build_task, draw_task
from wandering_light.stack_pbe_eval import grade
from wandering_light.stack_policy import (
    BIG,
    CLOSE,
    DIGIT_BASE,
    INT_BASE,
    NEG,
    OP_NAMES,
    PAD,
    SEP,
    SMALL_INT,
    STATE_CAP,
    TARGET_CAP,
    VOCAB,
    PolicyScorer,
    StackPairPolicy,
    encode_item,
    encode_stack,
    load_policy,
    save_policy,
    train_policy,
    witness_rows,
)

TINY = PolicyArchitecture(8, 16, 32)


def task_for(name: str, seed: int = 4):
    rng = random.Random(seed)
    return build_task(BY_NAME[name], draw_task(BY_NAME[name], rng, 4, held_out=6))


def test_tokens_are_one_per_symbol_and_stay_in_vocab():
    stack = (Int(3), Lst((Int(-100), Int(1))), Mark(), Sym("add"), Int(7))
    tokens = encode_stack(stack, STATE_CAP)
    # 3 · ( BIG NEG 1 0 0 1 ) · MARK · add · 7
    assert len(tokens) == 1 + 8 + 1 + 1 + 1
    assert all(0 < t < VOCAB for t in tokens)
    assert PAD not in tokens
    assert len({encode_stack((Int(v),), 8)[0] for v in range(-64, 65)}) == 129


def test_overflow_keeps_the_top_of_the_stack():
    stack = tuple(Int(i % 50) for i in range(STATE_CAP + 40))
    tokens = encode_stack(stack, STATE_CAP)
    assert len(tokens) == STATE_CAP
    assert tokens == encode_stack(stack[40:], STATE_CAP)


@pytest.fixture
def default_int_str_limit():
    """CPython's default, whatever ``PYTHONINTMAXSTRDIGITS`` the caller exported."""
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(previous)


def test_an_integer_past_the_str_limit_encodes_as_its_low_digits(default_int_str_limit):
    # huge-int-encode-crash (#208): CPython refuses `str` of an integer over
    # 4,300 digits, and one such beam state used to end a whole solve run.
    huge = 10**5000 + 987654321
    low = [DIGIT_BASE] * (STATE_CAP - 9) + [DIGIT_BASE + int(d) for d in "987654321"]
    assert encode_stack((Int(huge),), STATE_CAP) == low
    assert encode_stack((Int(-huge),), STATE_CAP) == low
    assert encode_stack((Int(huge),), TARGET_CAP) == low[-TARGET_CAP:]
    # Inside a list and under another value, as in the crash.
    assert encode_stack((Lst((Int(-huge),)), Int(3)), STATE_CAP) == [
        *low[2:],
        CLOSE,
        INT_BASE + 3 + SMALL_INT,
    ]


def test_low_digits_are_what_the_whole_integer_would_leave_under_the_cap(
    default_int_str_limit,
):
    def spelled(n):  # the encoding before #208: every digit, then the cap
        sign = [NEG] if n < 0 else []
        return [BIG, *sign, *(DIGIT_BASE + int(d) for d in str(abs(n)))]

    rng = random.Random(0)
    sizes = (3, STATE_CAP - 1, STATE_CAP, STATE_CAP + 1, 192, 193, 194, 1000, 4300)
    numbers = [rng.randrange(10 ** (size - 1), 10**size) for size in sizes]
    numbers += [2 ** (4 * STATE_CAP) - 1, 2 ** (4 * STATE_CAP), 10**STATE_CAP]
    seven = INT_BASE + 7 + SMALL_INT
    for n in (*numbers, *(-n for n in numbers)):
        for cap in (STATE_CAP, TARGET_CAP):
            assert encode_stack((Int(n),), cap) == spelled(n)[-cap:]
            assert encode_stack((Int(n), Int(7)), cap) == [*spelled(n), seven][-cap:]
        # No cap to cut at: every digit, as before.
        assert encode_stack((Int(n),), 0) == spelled(n)


def test_item_is_state_sep_target():
    item = encode_item((Int(1),), [5, 6])
    assert item == [encode_stack((Int(1),), STATE_CAP)[0], SEP, 5, 6]


def test_witness_rows_label_the_next_op():
    task = task_for("sum")
    rows = witness_rows([task])
    assert [OP_NAMES[r.label] for r in rows] == list(task.program)
    assert [r.remaining for r in rows] == list(range(task.length, 0, -1))
    assert all(r.items.shape[0] == task.examples for r in rows)


def test_beam_finds_a_one_op_witness_under_any_policy():
    """Depth 1 is exhaustive at beam 64, so the hit does not depend on scores."""
    task = task_for("add_pair", 6)
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    result = beam_solve(task, scorer, beam_width=64, max_depth=4, guard="both")
    assert result.termination == "fit"
    assert result.program == ("add",)
    assert grade(result.program, task).solved
    assert result.expansions == 1
    assert 0 < result.executions <= len(OP_NAMES) * task.examples
    assert result.depth == 1


def test_budget_is_checked_before_every_attempt():
    """Codex review: a zero budget must not return a program."""
    task = task_for("add_pair", 6)
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    none = beam_solve(task, scorer, beam_width=64, max_depth=4, budget=0)
    assert none.program is None
    assert none.termination == "budget"
    assert none.executions == 0
    # One attempt at a time: the budget trips as soon as the running count
    # reaches it, after however many stacks the first legal op stepped.
    product = tuple(parse_stack(text, basis=BASIS) for text in task.inputs)
    expected = 0
    for op in OPS:
        expected += step_all(product, op)[2]
        if expected >= 1:
            break
    one = beam_solve(task, scorer, beam_width=64, max_depth=4, budget=1)
    assert one.termination == "budget"
    assert one.executions == expected


def test_state_size_guard_refuses_big_successors_and_leaves_small_searches_alone():
    """beam-state-size-unbounded (#157): a cap far above the states a search visits changes nothing."""
    assert not atoms_exceed(((Lst((Int(1), Lst((Int(2),)))),),), 4)
    assert atoms_exceed(((Lst((Int(1), Lst((Int(2),)))),),), 3)  # list, 1, list, 2
    assert atoms_exceed(((Int(1),), (Int(2),)), 1)  # counts every example's stack
    task = task_for("sum")
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    free = beam_solve(task, scorer, beam_width=8, max_depth=3)
    capped = beam_solve(
        task, scorer, beam_width=8, max_depth=3, max_state_atoms=1 << 12
    )
    assert (capped.program, capped.termination, capped.executions, capped.depth) == (
        free.program,
        free.termination,
        free.executions,
        free.depth,
    )
    # The inputs are lists, so at depth 1 only `drop` survives (every example's
    # stack empty, 0 atoms); from there each op pushes one atom per example, so
    # depth 2 refuses everything and the frontier is exhausted.
    starved = beam_solve(task, scorer, beam_width=8, max_depth=3, max_state_atoms=1)
    assert starved.program is None
    assert starved.termination == "frontier_exhausted"
    assert (starved.expansions, starved.depth) == (2, 2)


def test_executions_and_fuel_charge_executed_work_not_the_retained_beam():
    """Codex review: successors the beam discards were still executed."""
    task = task_for("sum")
    product = tuple(parse_stack(text, basis=BASIS) for text in task.inputs)
    expected_executions = expected_fuel = 0
    for op in OPS:
        _moved, fuel, stepped = step_all(product, op)
        expected_executions += stepped
        expected_fuel += fuel
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    result = beam_solve(task, scorer, beam_width=1, max_depth=1)
    assert result.program is None
    assert result.expansions == 1
    assert result.executions == expected_executions
    assert result.fuel == expected_fuel


def test_trained_policy_guides_a_narrow_beam_to_the_witness():
    """A policy fit to a task's own prefixes should carry beam 4 down its witness."""
    task = task_for("sum")
    rows = witness_rows([task, task_for("sum", 5)])
    model, _ = train_policy(
        rows,
        rows,
        TINY,
        epochs=40,
        learning_rate=1e-2,
        batch_size=8,
        validation_batch_size=8,
        seed=0,
        device="cpu",
    )
    result = beam_solve(
        task, PolicyScorer(model, "cpu"), beam_width=4, max_depth=task.length
    )
    assert result.termination == "fit", result
    assert grade(result.program, task).solved
    assert result.depth == len(result.program) <= task.length


def test_beam_reports_max_depth_when_the_witness_is_out_of_reach():
    task = task_for("sum")
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    result = beam_solve(task, scorer, beam_width=4, max_depth=1)
    assert result.program is None
    assert result.termination in ("max_depth", "frontier_exhausted")


def test_train_then_round_trip_checkpoint(tmp_path):
    rows = witness_rows([task_for("sum"), task_for("sum", 5)])
    model, state = train_policy(
        rows,
        rows,
        TINY,
        epochs=2,
        learning_rate=1e-2,
        batch_size=4,
        validation_batch_size=8,
        seed=0,
        device="cpu",
    )
    assert state["best_epoch"] in (1, 2)
    path = save_policy(
        tmp_path / "policy",
        model,
        trainer_state=state,
        manifest={"arm": "tiny"},
        wandb_url=None,
    )
    loaded = load_policy(path)
    block = np.array(
        [encode_item(parse_stack("[ (1 2) ]", basis=BASIS), [1])], dtype=np.int16
    )
    logits = PolicyScorer(loaded).log_probs([block], np.ones((1, len(OP_NAMES)), bool))
    assert logits.shape == (1, len(OP_NAMES))
    assert np.isclose(np.exp(logits).sum(), 1.0)
    with pytest.raises(FileExistsError):
        save_policy(path, model, trainer_state=state, manifest={}, wandb_url=None)


def test_scorer_masks_illegal_ops():
    scorer = PolicyScorer(StackPairPolicy(TINY), "cpu")
    legal = np.zeros((1, len(OP_NAMES)), bool)
    legal[0, :2] = True
    block = np.array([[SEP, 3]], dtype=np.int16)
    out = scorer.log_probs([block], legal)
    assert np.isneginf(out[0, 2:]).all()
    assert np.isclose(np.exp(out[0, :2]).sum(), 1.0)
    assert torch.isfinite(torch.tensor(out[0, :2])).all()
