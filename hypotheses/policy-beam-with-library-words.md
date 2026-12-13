# Given the same library words, does a policy-guided beam match enumerative search on traced dev?

**No (December 8, one seed).** `BEST`'s beam over the 28 ops and the 133 words solves **17.8%** of traced dev in 1,007 s. A C++ search with no model over the same words solves 30.8% in 47 s, and the Codex frozen system 59.0% in 778 s. The words buy the policy beam 3 points over `BEST`'s 14.8%, because 16 s per task takes it only four actions deep. The Codex gain is vocabulary plus a fast engine; what holds `BEST` back on this set is the cost of a beam step, which this run cannot separate from how well the policy ranks. Registration and result follow.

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

## Result (December 8)

Ran at clean `7c86867`, 9:50–10:07 pm PT, eight workers on CPUs 0–7 under the 12 GB cap: **107 of 600 solved (17.8%)**, 1,007 s end to end, 7,920 CPU-seconds. Load average 5.7 before and 8.8 after; the workers still got 786% of 800% CPU. No task was killed.

| traced dev, tasks solved per 100 by Python steps | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all 600 | wall clock |
|---|---|---|---|---|---|---|---|---|
| `BEST`: 28 ops, policy beam (paired rerun) | 39 | 25 | 12 | 8 | 4 | 1 | 14.8% | 1,272 s |
| C++ search, 28 ops, no model (`native0`) | 48 | 24 | 12 | 4 | 0 | 1 | 14.8% | 62 s |
| **This control: 161 actions, policy beam, 16 s a task** | 41 | 32 | 21 | 7 | 6 | 0 | **17.8%** | 1,007 s |
| C++ search, ops and words, no model, one routine (`author0`) | 73 | 52 | 27 | 16 | 16 | 1 | 30.8% | 47 s |
| Codex frozen system (`paired-0302e3a/native`) | 96 | 89 | 78 | 46 | 35 | 10 | 59.0% | 778 s |

- **Reading: under 25%, as registered**, 7 points clear of the boundary, so seeds 1 and 2 were not run. The prediction (12–22%) held.
- **The cap decides it.** 456 of 600 searches stopped on the 16 s cap, at a median depth of 4 actions (quartiles 3 and 4, maximum 5). The 144 that fit took a median 1.4 s. Every solved program is 4 actions or fewer (median 2), and 98 of the 107 use a word.
- **Words help and the cap takes back.** Against `BEST` the control gains 54 tasks and loses 36: tasks `BEST` reaches with a longer base-op program in a few seconds are out of reach at depth 4.
- **It is nearly a subset of the enumerative searches.** 106 of its 107 solves are also solved by the Codex frozen system, which solves 248 more. The one-routine word search solves 99 the control does not, and misses 21 it does.
- **Memorised.** 37 more programs fit the six shown examples and fail held-out. One of them was illegal when graded (the beam gives each action its own fuel; the grader charges the whole program against one).

**What this does and does not show.** At equal vocabulary and inside `BEST`'s wall clock, a policy-guided beam in Python is far behind enumeration in C++, with the bias in the beam's favour. It does not show that a learned policy cannot guide search here: the beam spends its time executing 161 actions on 64 states in Python, and it was stopped at depth 4, so the policy's ranking was barely tested. On the Codex branch a learned action prior added about 3 points to one fast routine (35.3% to 38.2%). Neither run has a fast engine guided by a policy trained on this data, which is the arm still missing.

**Limits.** One seed. The policy saw world-v3 train (see the bias above). A time-capped search depends on machine load. The Codex rows are from an unpushed branch; `native0`, `author0` and the frozen run's programs were regraded here with the unmodified grader and agree with what that branch recorded. Its system's routines were chosen on this dev set, so 59.0% is in-sample; test has not been read.

**Review of the Codex branch (December 13).** A Claude review of that branch at `343b4cc` is in [reports/traced-stack-dsl-review-20261213](../reports/traced-stack-dsl-review-20261213/README.md). Two of its findings bear on the numbers quoted here. The 59.0% is the best of 16 configurations scored on dev (4 portfolio plans × 4 ways of choosing among candidate programs, 56.2% to 59.0%), so it is optimistic by an unknown amount. The 30.8% run's programs were regraded and are real, but it ran on a dirty tree whose engine files match no commit, so that number cannot be reproduced from git. The review found no leakage and no way for the engine to accept a wrong program.

**Evidence.** `checkpoints/traced-macro-control-20261208/` in the main checkout: `s0-e5-dev.json` (rows, provenance), `.time`, `.log`, `launch.sh`, and `figure.png` with `figure.py`. Command: `launch.sh 0`.
