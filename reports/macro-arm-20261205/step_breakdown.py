"""Where the macro policy loses nats: one row per witness step (not registered).

    uv run python reports/macro-arm-20261205/step_breakdown.py SEED EPOCH

Writes ``steps-s{SEED}-e{EPOCH}.json`` into the run directory: for every step of
every world-v3 eval witness in macro form, the action, its deficit, its rank
among the legal actions, and how many training witnesses use that action.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import experiments.compute_optimal_mark28 as co  # noqa: E402
import experiments.hindsight_subtargets as hs  # noqa: E402
import experiments.macro_arm as arm  # noqa: E402
import experiments.world_arm as wa  # noqa: E402
from wandering_light import macro_actions as ma  # noqa: E402
from wandering_light.stack_beam import block_encoder, step_all_quiet  # noqa: E402
from wandering_light.stack_pbe import OPS  # noqa: E402
from wandering_light.stack_policy import PolicyScorer, load_policy  # noqa: E402

RUN = Path("/home/abhishekrao/repos/wandering-light/checkpoints/macro-arm-20261205")


def main(seed: int, epoch: int) -> None:
    fit, _ = co.split_tasks(wa.configure())
    forms = [ma.macro_form(task) for task in fit]
    uses = Counter(name for form in forms for name in form)
    witnesses = Counter(name for form in forms for name in set(form))
    model = load_policy(hs.policy_dir(RUN, arm.ARM, seed, epoch))
    ops, scorer = arm.action_space(model), PolicyScorer(model, "cpu")
    index = {op.name: i for i, op in enumerate(ops)}
    steps = []
    for task in wa.world_eval():
        program = ma.macro_form(task)
        states = ma.replay(program, task.inputs)
        encode = block_encoder(scorer, states[-1])
        for step, name in enumerate(program):
            legal = np.array(
                [step_all_quiet(states[step], op)[0] is not None for op in ops]
            )
            row = scorer.log_probs([encode(states[step])], legal[None])[0]
            steps.append(
                {
                    "behaviour": task.behaviour,
                    "step": step,
                    "length": len(program),
                    "action": name,
                    "macro": index[name] >= len(OPS),
                    "deficit": float(row[legal].max() - row[index[name]]),
                    "rank": int((row[legal] > row[index[name]]).sum()) + 1,
                    "legal": int(legal.sum()),
                    "train_uses": uses[name],
                    "train_witnesses": witnesses[name],
                }
            )
        print(task.behaviour, len(program), flush=True)
    out = RUN / f"steps-s{seed}-e{epoch}.json"
    out.write_text(json.dumps({"fit_witnesses": len(fit), "steps": steps}) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
