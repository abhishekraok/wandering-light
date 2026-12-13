# Claude review of `codex/traced-stack-dsl` at `343b4cc`: library modules

Opus 5.5 subagent, 2026-12-13, read-only. Kept as received.

Written by Claude. Read-only review of the Python library on `codex/traced-stack-dsl` at `343b4cc`. I ran no tests or searches.

## Module map
Path is traced from `traced_stack_solve._search` using each run's recorded `system` block. A = author0 (arm `authoring`). F = frozen config. "Tested" means a test file names the module.

| module | lines | path | tested |
|---|---:|---|---|
| solve | 903 | A, F | yes |
| native | 831 | A, F | yes |
| vm | 141 | A, F | yes |
| meet | 443 | F | yes |
| join / frame / projected_meet | 297 / 265 / 253 | F | yes |
| folds | 292 | F (fallback) | yes |
| select_structure | 265 | F | yes |
| select | 303 | F | **no** |
| guidance | 80 | F | no |
| prior (inference plus `fit`) | 470 | F | no |
| tree_prior | 367 | F (blend arm) | no |
| quotation / mutate / construct | 453 / 202 / 288 | F | no |
| bidir | 362 | F (arm, plus helpers for meet) | no |
| search | 397 | F only for `_probe_indices` via bidir; `words` arm superseded | no |
| loops | 301 | F (helpers) | no |
| routing | 474 | F (arm, plus helpers) | import only |
| state_guidance / sequence_guidance / fixed_push / accumulator | 242 / 218 / 152 / 208 | F (fallback) | no |
| grammar / views / goal_views | 402 / 370 / 91 | neither: used only in dev collections | no |
| reduce | 320 | neither (expansion0 only) | yes |
| conditional | 338 | neither (train collection only) | no |
| counterexample / integer_policy / pair_prior | 215 / 459 / 294 | neither (after the freeze) | yes |
| simplify | 198 | neither (`simplify_budget: 0`) | yes |

## P1
1. **The 59.00% was picked on dev.** `replay-two.json` in the main checkout (`checkpoints/traced-stack-dsl-20261208/`) scores 4 plans × 4 selection rules (first, vote, clean, augmented) on dev. The 16 cells range from 56.17% to 59.00%. The frozen `staged2` + augmented selector is the maximum. Which arms are primary and which are fallback was also chosen after the per-arm dev runs (`fullcollect0`, `expansion0`), as was dropping policy, native, grammar and views. The direct rerun (354/600) shows the result reproduces, not that it generalises. The README discloses "Dev informed portfolio selection", but `experiments/traced_values/frozen_native/config.json` records none of it, and `receipt.json` only names the field `dev_reselection_percent`. Expect a lower held-out number. Only the locked test or a fresh split can say how much lower.

## P2
1. **The selector was trained on a different set of arms.** `selector-aug.npz` was fitted on train candidates from 15 arms at `1f1d94c` (policy, native, grammar, reduce, conditional, loops, constant, …). Eight of the 12 frozen primary arms never appear in that collection: meet, richmeet, blend, bestfirst, mutate, join, frame and projected. At inference they borrow family one-hots (`wandering_light/traced_stack_select.py:39-69`). The count features (log of proposal count, family count, :219-231) also shift, because the fallback stage only sometimes runs. So its train-validation 83.8% does not transfer, and its only support is the dev data it was selected on.
2. **Unmapped arms silently fall back to "canonical".** `traced_stack_select.py:161` defaults any arm missing from `_FAMILIES` to "canonical". The frozen fallback arm `fixed` is missing.
3. **Hand-set selector constants with no recorded origin.** `_PRIORS` and the feature-0 coefficients (`traced_stack_select.py:73-84`, :202-210) arrived in `28d4860`, the same commit as the dev run `fullcollect0`. Feature 0 is an input to the learned selector.
4. **author0 cannot be rebuilt from git.** `author0.json` ran on a dirty `601fef7` with `traced_stack_native.py` sha `9fb94859…` and `.cpp` sha `9140d566…`. No commit contains either file. HEAD has `001cdc92…` and `32b6264c…`. Whether HEAD's `authoring` arm at author0's budgets (depth 4, width 360, states 30k, attempts 140k) still scores 185/600 is unverified.
5. **The library imports from `experiments/`.** See `traced_stack_solve.py:404,451`, `traced_stack_select.py:257`, `traced_stack_state_guidance.py:34`, `traced_stack_sequence_guidance.py:51` and `traced_stack_pair_prior.py:114`. There is also an import cycle: `pair_prior.py:201` imports `traced_stack_solve`, and guidance imports `pair_prior`. The frozen path needs `experiments/traced_values/stack_decoder.py` and `supervised_stack.py`.
6. **The parts that decide the number are untested.** Nothing tests `select.choose`, `fallback_agreement=2`, or the selector with decoder features. `tests/test_traced_stack_solve.py` covers only agreement 1. 14 of the 24 frozen-path modules are named in no test.

## P3
- **Silent degradation.**
  - `prior.rank` and `tree_prior.rank` return `{}` on any `ValueError` (`traced_stack_prior.py:213-216`), for example on a stack holding symbols or more than 16 pairs. Callers then use a flat 0.05 (`guidance.py:61`, `meet.py:308`, `mutate.py:94`), so the arm runs unguided without notice.
  - `state_guidance.py:227` returns `None` on `KeyError`. A mismatch between the checkpoint and the vocabulary would zero that arm on every task with no error.
- **Decoder features can be dropped silently.** `traced_stack_select.py:279-282` truncates them when the selector is narrower, after the decoder has already run.
- **Dead dispatch code.** `_search` handles about 45 arm names, and about 25 are unreachable from the frozen config.
- **Weights trained from dirty trees.** Every frozen weight was trained from a dirty tree. The provenance is recorded, so this is a caveat only.
- **Training and inference share modules.** `prior` and `tree_prior` hold both `fit` (torch) and inference.

## Verified clean
- Workers receive only the shown pairs. Held-out data enters only at grading (`solve.py:466-471`, 764-791), and a test checks this.
- Every candidate is replayed on all shown pairs by both VMs before selection (`solve.py:492-505`). Arm bugs can therefore only lose coverage, never add solves.
- The priors fit only on `split=="train"` labels, validate by source-solution hash, and train for fixed epochs with no early stopping (`prior.py:287-298`, `tree_prior.py:216-220`). Their augmented views use train held-out pairs only.
- Selector features use only the shown inputs/outputs and the program text.
- No library path reads a test payload.
- The native build cache is keyed on a fingerprint of sources and compiler (`native.py:94-178`), not on a file name.
- There are no wall-clock budgets (`max_task_seconds: 0`). RNGs are seeded, and probe ordering breaks ties deterministically.
- The frozen config matches the `staged2` plan's arms, checkpoints and budgets, and its direct score equals the replay.

## Smallest reproducing sets
- **author0:** solve, native and vm, 1,875 Python lines plus the C++. A stripped driver would be about 1,000 lines. Whether HEAD still scores 185/600 is unverified (P2.4).
- **Frozen system:** the 24 F modules, 8,207 lines, plus `stack_decoder.py` (320) and `supervised_stack.py` (373), about 8,900 lines plus the C++. Dropping `fit` from the priors and the unused arms in `_search` would save roughly 600 lines.
- **Not on either path:** 9 modules, 2,687 lines.

## Not read
- The C++ and `.inc` files.
- The experiment scripts, except the selection logic in `stack_portfolio_replay.py`.
- Skimmed rather than read line by line: bidir, search, quotation, routing, join, frame, projected_meet, folds, accumulator, sequence_guidance, and the tree builder in tree_prior.
- Read only for their imports: grammar, reduce, conditional, views, goal_views, counterexample, integer_policy, pair_prior, simplify.
