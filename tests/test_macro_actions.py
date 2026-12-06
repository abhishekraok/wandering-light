"""Macros as actions: the expansion is run at top level and written into a body (#162)."""

import dataclasses
import random

from wandering_light import macro_actions as ma
from wandering_light.rollout_policy import PolicyArchitecture
from wandering_light.stack_beam import beam_solve, step_all
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, BY_NAME, OP_BY_NAME, build_task, draw_task
from wandering_light.stack_pbe_eval import grade
from wandering_light.stack_policy import (
    OP_NAMES,
    PolicyScorer,
    StackPairPolicy,
    load_policy,
    save_policy,
    train_policy,
)

TINY = PolicyArchitecture(8, 16, 32)
ACTIONS = {op.name: op for op in ma.actions()}


def run(program, text):
    product = (parse_stack(text, basis=BASIS),)
    fuel = 0
    for name in program:
        product, spent, _ = step_all(product, ACTIONS[name])
        assert product is not None, name
        fuel += spent
    return product[0], fuel


def task_for(name: str, seed: int = 4):
    rng = random.Random(seed)
    return build_task(BY_NAME[name], draw_task(BY_NAME[name], rng, 4, held_out=6))


def test_the_base_ops_are_a_prefix_of_the_action_space():
    names = ma.action_names()
    assert names[: len(OP_NAMES)] == OP_NAMES
    assert len(names) == len(OP_NAMES) + len(ma.read_library())
    assert len(set(names)) == len(names)


def test_a_macro_costs_and_does_what_its_expansion_does():
    for program, stack in (
        (["max2"], "3 9"),
        (["sum"], "(1 2 3)"),
        (["[", "inc", "]", "map"], "(1 2 3)"),
        (["[", "[", "max2", "]", "dip", "]", "i"], "3 9 4"),
    ):
        written_out = ma.expand_program(program)
        assert all(name in OP_BY_NAME for name in written_out)
        assert run(program, stack) == run(written_out, stack)


def test_a_macro_under_an_open_mark_leaves_no_macro_name_in_the_state():
    state, _ = run(["[", "max2"], "3 9")
    assert state == run(["[", *ma.expand_program(["max2"])], "3 9")[0]


def test_retokenising_a_program_expands_back_to_it():
    library = ma.read_library()
    for name in library:
        body = ma.expand(name, library)
        assert ma.expand_program(ma.to_macro_form(body)) == body
    program = ["1", "add", "nil", "swap", "cons", "swap", "cons", "dup"]
    assert ma.to_macro_form(program) == ["inc", "pack2", "dup"]


def test_rows_label_macro_actions_and_replay_the_witness():
    task = task_for("sum")
    names = ma.action_names()
    rows = ma.witness_rows([task])
    assert [names[r.label] for r in rows] == ma.to_macro_form(task.program)
    authored = dataclasses.replace(task, macro_program="sum")
    (row,) = ma.witness_rows([authored])
    assert names[row.label] == "sum" and row.remaining == 1
    assert ma.replay(["sum"], task.inputs)[-1] == tuple(
        parse_stack(text, basis=BASIS) for text in task.outputs
    )


def test_the_beam_searches_the_macro_space_and_the_grader_runs_the_expansion():
    """Depth 1 is exhaustive at beam 64, so the hit does not depend on scores."""
    task = task_for("sum")
    scorer = PolicyScorer(StackPairPolicy(TINY, ma.action_names()), "cpu")
    result = beam_solve(task, scorer, max_depth=2, ops=ma.actions())
    assert result.termination == "fit"
    assert result.program == ("sum",)
    assert grade(ma.expand_program(result.program), task).solved


def test_a_macro_policy_trains_and_round_trips(tmp_path):
    rows = ma.witness_rows([task_for("sum"), task_for("add_pair", 6)])
    model, state = train_policy(
        rows,
        rows,
        TINY,
        epochs=1,
        learning_rate=1e-3,
        batch_size=8,
        validation_batch_size=8,
        seed=0,
        device="cpu",
        actions=ma.action_names(),
    )
    assert state["actions"] == len(ma.action_names())
    saved = save_policy(
        tmp_path / "p", model, trainer_state=state, manifest={}, wandb_url=None
    )
    assert load_policy(saved).actions == ma.action_names()


def test_a_capped_action_refuses_past_its_fuel_and_still_writes_into_a_body():
    limited = {op.name: op for op in ma.capped(ma.actions(), 5)}
    stack = (parse_stack("(1 2 3 4 5 6 7 8)", basis=BASIS),)
    assert step_all(stack, ACTIONS["sum"])[0] is not None
    assert step_all(stack, limited["sum"])[0] is None
    assert step_all(stack, limited["dup"])[0] is not None
    opened = step_all(stack, limited["["])[0]
    assert step_all(opened, limited["max2"])[0] == step_all(opened, ACTIONS["max2"])[0]
