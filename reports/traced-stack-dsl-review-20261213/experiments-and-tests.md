# Claude review of `codex/traced-stack-dsl` at `343b4cc`: experiments, tests and records

Opus 5.5 subagent, 2026-12-13, read-only. Kept as received.

Written by Claude

## Findings

**P1. The 59.00% is the best of 16 cells chosen on dev, and the records call it "held-out" and "fixed".**
- `replay-two.json` (from `experiments/traced_values/stack_portfolio_replay.py:298-370`, using stored dev grades) scored 4 plans (all, staged1, staged2, staged3) × 4 selectors (first, vote, clean, augmented) on dev. The scores ranged from 337 to 354 tasks. The frozen config is the maximum cell, staged2 + augmented, at 354/600. It was committed 5 minutes after the replay (21:08 → 0302e3a at 21:13).
- Before that, dev chose which arms are in (native, policy, grammar, goalviews, loops, views, reduce, constant were dropped), the arm order and the 12/14 primary/fallback split. The split tracks per-arm dev solves and seconds in `fullcollect0`/`expansion0`. Budgets also moved after the dev single-arm runs (author width/depth 360/4 → 400/6).
- The direct run's 354 equals the replay's 354, as a deterministic search should, so it is not independent confirmation.
- The records disclose this only as "Dev informed portfolio selection." `hypotheses/traced-native-stack-search.md:39` says "a fixed two-vote fallback rule", but that rule was picked from agreement 1/2/3 on dev. `docs/RESULTS.md:7` and `docs/STATUS.md:9` say "59.00% held-out solved", which reads as an unbiased estimate.
- The beat-BEST conclusion holds: the registered bar was 21.7%, and BEST scored 14.83%. The exact 59.00 is optimistic by an unknown amount. The other plan cells span 56.2–59.0.

**P2. Most ladder numbers ran on code that no commit contains.** I hashed each run's recorded `files_sha256` against all 5 branch commits:
- `author0` (30.83%): `traced_stack_solve.py`, `traced_stack_native.py` and `traced_stack_native.cpp` match no commit.
- `portfolio0`, `learned1`, `fullcollect0` (56.17%) and `expansion0` also contain unmatched files: solve, meet, guidance, state_guidance, select.
- The selector was fitted from a collection with `traced_stack_select.py` hash `5821c6ad`, which is in no commit (`frozen_native/selector-aug.npz.json:143`). Inference uses `c4638b13`. Whether the features drifted between fit and use can't be checked.
- Only the paired run (`0302e3a`, clean) is reproducible. The record admits "code changed during some initial runs" but still cites these numbers as a ladder.

**P2. The first-fit baseline depends on arm order.** The record (`hypotheses/...md:31`) contrasts first-fit 54.17% (325) with 56.17%. Replay in the plan's reordered arm list gives first-fit = 337 = 56.17% (`replay-two.json` "all"). So most of the apparent selection gain comes from ordering, and the ordering was chosen on dev. The learned selector adds 1–17 tasks depending on the cell, all from a single seed with no noise floor.

**P2. CI skips every native test.** Six files skip when `build/traced_stack_native.so` is absent, and `.github/workflows/python-package.yml:36` has no build step:
- `tests/test_traced_stack_native.py`, `tests/test_traced_stack_meet.py:10`, `tests/test_traced_stack_join.py`, `tests/test_traced_stack_frame.py`, `tests/test_traced_stack_reduce.py`, `tests/test_traced_stack_integer_meet.py`
- So CI stays green with the C++ engine broken.

**P2. Headline paths with no test.**
- Fallback with `fallback_agreement=2`, the frozen value. `tests/test_traced_stack_solve.py:69` only exercises the default of 1, so a run where one primary fit should still trigger fallback is never tested.
- Learned selector scoring (`choose` with weights and decoder features).
- `traced_frozen_entry.py` config loading and path resolution.
- `stack_portfolio_replay.py`, which chose the system.
- Arms with no direct test: blend, quotation, mutate, construct, inverse, state, fixed, accumulator, bidir, routing, sequence and decoder.
- 6 of the 15 test files (423 lines) cover components the frozen system doesn't use: counterexample, integer_meet, integer_policy, pair_prior, reduce, simplify (simplify_budget is 0).

**P3. The two clocks disagree.** The internal monotonic clock exceeds the GNU time wall in every run: native 799.34 vs 778.47 s, BEST 1285.4 vs 1271.5, fullcollect0 696.6 vs 678.7. That is impossible for nested intervals, so real time was probably stepped on WSL2. The records quote the lower GNU figure; the margin over BEST survives under either clock. The wall excludes C++ compilation, because the `.so` was prebuilt and `native.log` shows no compile.

**P3. Provenance gaps.**
- `replay-two.json` records no commit, dirty flag or code hashes.
- `frozen_native/dev-timing.json:30` "measured" is stale text copied from #158's 300-task v4 cohort.
- `wandb_url` is null in all training metadata.
- The training sets come from the dirty commits `1f1d94c` and `28d4860`.

**P3. Hard checks contradict "record, don't enforce".** Several scripts refuse to run on a digest or row-count mismatch: `experiments/traced_values/stack_expert_labels.py:128`, `stack_synthetic.py:396`, `stack_residual.py:44` and `:154`, plus `stack_portfolio_replay` through `_bound_report`. These double as split-leak guards, so they are defensible, but they are enforcement.

**P3. Library modules import from experiments.** `traced_stack_solve.py`, `traced_stack_select.py`, `traced_stack_sequence_guidance.py`, `traced_stack_state_guidance.py` and `traced_stack_pair_prior.py` all import from `experiments/` (stack_decoder, supervised_stack).

**Spot checks that held:** 30.83% (185), 56.17% (337), first 325, oracle 359 and 59.83%, 55.00%, 62.17% (373), 41.83% deeprich, 22.00%, 38.33% blend, 21.50%, 4.41 GiB, and the 3.18 MB artifact total.

## Minimal landing

**(a) author0**
- `wandering_light/traced_stack_native.py` (831), `traced_stack_native.cpp` (1,444) and `traced_stack_vm.py` (141).
- The 6 `.inc` files (1,671) are needed only because the `.cpp` `#include`s them. Cutting those includes is the real reduction.
- A driver: `traced_stack_solve.py` (903) or a roughly 100-line trimmed one with only the authoring arm and grading.
- Tests: `test_traced_stack_vm.py` (187), the authoring parts of `test_traced_stack_native.py` (370), `test_traced_stack_solve.py` (84), and a CI build step.
- No experiments files and no weights; `macros.txt` is already on main.
- Total is about 2,500–4,000 code lines plus about 640 test lines. **author0 must be re-measured at the landed commit**, because its code no longer exists.

**(b) Frozen 59% system**
- Library: native + VM + solve (5,000) and 22 arm/selector modules (about 6,330 after dropping the lazily imported pair_prior), about 11,300 lines.
- Runtime experiments: `stack_decoder.py` (320), `supervised_stack.py` (373), `traced_frozen_entry.py` (124) and the two 4-line scripts.
- `frozen_native/` (about 1,300 JSON lines and 3.2 MB of binaries).
- Weight provenance: `stack_expert_labels.py` (400), `stack_synthetic.py` (568), `stack_select_fit.py` (280), `stack_rechoose.py` (316), plus `stack_portfolio_replay.py` (388) because it documents the dev selection.
- Leave on the branch: `stack_residual.py` (its merge never ran); `conditional`, `counterexample`, `goal_views`, `grammar`, `integer_policy`, Python `reduce`, `simplify`, `views` and `pair_prior` (2,687 lines) with their 423 test lines; and the dead arms in `traced_stack_solve.py` (quick, widebest, deepmutate, pair, tree, words, ...).
- No driver is larger than its module.

## Verdict

The arithmetic in the records matches the saved JSON. The paired run is clean, reproducible and fairly timed against BEST. The 59.00% is a dev-selected maximum presented as a held-out figure. Most intermediate rungs ran on uncommitted code. The selector's contribution is mostly arm ordering chosen on dev. Trust "far above BEST within its wall"; do not trust 59.00 or the ladder deltas as unbiased until the records say plainly what dev chose, and the locked test is scored.

## Not read

- The C++ engine and the internals of `wandering_light/traced_stack_*.py` (other reviewers' slices).
- `stack_synthetic.py`, `stack_expert_labels.py`, `stack_select_fit.py` and `stack_decoder.py` beyond their imports and guards.
- Most test bodies: test_native, integer_*, pair_prior, reduce, simplify.
- `figure.py` and `validated.json`; the BEST rows; the training logs.
- I didn't check whether `dev-choice-aug` iterated the selector config on dev.
- Nothing was run, built or opened under the test split.
