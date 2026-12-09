# Given the same library words, does a policy-guided beam match enumerative search on traced dev?

**Registered December 8; nothing below is a result yet.**

**Why.** A Codex auto-research run reached **59.0%** of the 600 `stack_pbe_traced_v1` dev tasks in 778 s end to end, against `BEST`'s 14.8% in 1,692 s (branch `codex/traced-stack-dsl`, commit `0302e3a`, unpushed; its record is `hypotheses/traced-native-stack-search.md` on that branch, its outputs `checkpoints/traced-stack-dsl-20261208/` in the main checkout). Its search vocabulary is the 28 `mark-28` ops plus the 133 authoring words of `experiments/world_behaviours/macros.txt`; `BEST` searches the 28 ops alone. That comparison mixes three things: the vocabulary, the search engine and the learned parts. The run's own ablations separate the first for a search with no model: a C++ breadth-first search over the 28 ops solves 14.8% in 62 s, and the same engine over ops and words solves 30.8% in 47 s.

**Owner's ruling (2026-12-08).** Searching library words counts as searching the stack language, as [macro-action-space (#162)](https://github.com/abhishekraok/wandering-light/issues/162) already did, provided the comparison has a control with the same words. This record is that control.

**Question.** With the same 133 words as actions and the same wall clock, how much of traced dev does `BEST`'s policy-guided beam solve?

**Arm.** `BEST`'s beam (64 × depth 48, guard `both`, state cap 16,384) over 161 actions, scored by the macro-action policy of [world-macros-as-policy-actions](world-macros-as-policy-actions.md): `checkpoints/macro-arm-20261205/policies/1m-s0-e5` (seed 0, epoch 5, the epoch that record compared at matched updates). No training. Eight single-thread worker processes on CPUs 8–15, under the 12 GB cap, with **20 s of wall clock per task**: 600 × 20 / 8 = 1,500 s if every task hits its cap, inside `BEST`'s 1,692 s. A found program is written out to base ops and graded on held-out examples by `stack_pbe_eval.grade`. A task whose search outlives three caps is killed and recorded `not_run` (one macro action can outlive any deadline, stack-machine-quotation-growth (#172)); it counts as unsolved in the percentage and is listed. Driver: `experiments/traced_values/macro_beam_control.py`. Output: `checkpoints/traced-macro-control-20261208/` in the main checkout.

**Amended before running (December 8, 9:50 pm PT).** The Codex run's paired rerun finished: `BEST` 14.8% in 1,272 s end to end (6,103 CPU-seconds), straight after the frozen native command's 59.0% in 778 s (6,077 CPU-seconds), on CPUs 0–7. The ceiling is therefore 1,272 s, not 1,692 s, so the cap is **16 s per task** (600 × 16 / 8 = 1,200 s). The run is pinned to CPUs 0–7, the native run's CPUs, because two other jobs are on 8–15. Nothing else changes.

**Known bias, in the control's favour.** That policy trained on `stack_pbe_v4` and all of world-v3 train, before the dev split. 75 traced dev tasks match a world-v3 train task by expression or behaviour (33 dev-half, 42 fit-half), so it may have seen them with a witness. `BEST` and the Codex run trained on neither. The authoring words themselves were written alongside world-v3, eval included; that is common to this arm and to the Codex run.

**Comparison.** Against three numbers on the same 600 tasks: `BEST` 14.8% (28 ops, policy beam), the Codex single-arm word search 30.8% (words, no model, 47 s) and the Codex frozen system 59.0% (words, 21-routine portfolio and small learned parts, 778 s).

**Prediction.** 12–22%. The words put short tasks within a few actions, but [world-macros-as-policy-actions](world-macros-as-policy-actions.md) measured a word choice at about 4 nats (the beam absorbs ln 64 = 4.16) and the macro search at 35–73 times `BEST`'s clock, so most tasks should end on the cap at a shallow depth.

**Registered reading.**
- **Under 25%:** at the same vocabulary and wall clock the policy beam is behind even a search with no model. The Codex gain over `BEST` is then vocabulary plus engine, and the policy is what holds `BEST` back. Since the bias favours the control, no clean retrain is needed to say so.
- **25–45%:** comparable to the no-model word search. The policy neither helps nor hurts much; one seed cannot rank them, so seeds 1 and 2 run before anything is said.
- **Over 45%:** the vocabulary explains most of the Codex result. Then the bias matters: retrain the macro-action recipe on `stack_pbe_v4` alone, three seeds, before concluding.

**One seed unless the reading depends on it.** The retrained `BEST` control's seed spread on this dev set is 10 tasks, 1.7 points ([traced-search-then-train](traced-search-then-train.md)). Seeds 1 and 2 run only if seed 0 lands within 5 points of a boundary above.

**Limits known before running.** A time-capped search is load-sensitive, and this machine is shared: the run records the load average before and after. Dev was used to choose the Codex system's routines and not this arm's settings, which are `BEST`'s. Test is not read.
