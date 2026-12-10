# Do a strong search's witnesses teach BEST's policy more than its own harvest?

**Yes, as registered (December 9).** Retraining BEST's recipe on 1,337 witnesses from the Codex native search (those within BEST's depth of 48) lifts traced dev to **23.3%** (139.7 of 600; seeds 0–2: 138 / 141 / 140), from the control's 14.1%. The 366-task own-search harvest reached 17.3% and round two's 501 tasks 19.3%. The witness arm is ahead of all three in every seed pair: mean net **+55.3** against the control, +36.0 against round one clean and **+23.7** against round two, each against a bar of 10. Its gain over the control is 2.9× the 366-task harvest's and 1.7× round two's. It comes at BEST's search settings and 0.81–0.88× BEST's search executions. 44% of the net gain over round two is in bands 3 and above. Per label it yields less than the harvest did, and label count and label source are confounded (see **Limits**).

[traced-search-then-train](traced-search-then-train.md) retrained BEST's recipe with programs BEST's own search found on the traced training split, and traced dev rose from the control's 14.1% to 17.3% (round one clean, 366 labels) and 19.3% (round two, 501 labels). On 2026-12-08 a Codex auto-research run (branch `codex/traced-stack-dsl`, commit `0302e3a`, unpushed; record `hypotheses/traced-native-stack-search.md` on that branch) reached 59.0% of dev with a native C++ search over `mark-28` plus the 133-word authoring library. A by-product is the first witness set for traced train: a verified base-op program for 1,911 of the 2,344 clean training tasks. This record asks whether training BEST's recipe on those witnesses raises traced dev coverage at BEST's own search settings, and by how much more than the own-search harvest did. The witnesses are offline training labels only. The readout search is BEST's, unchanged, so the open ruling on searching library words at solve time does not bear on it.

## Registration (December 8, before any training)

**Witnesses.** `checkpoints/traced-stack-dsl-20261208/expert-labels/stack_pbe_traced_expert_v1_train.jsonl.gz` (sha256 `a93fe430…`, 1,911 rows; generator `experiments.traced_values.stack_expert_labels` on the Codex branch, selection "canonical macro word count, then raw `mark-28` token count"). [witnesses.py](../experiments/traced_expert_train/witnesses.py) replays every one with the unmodified grader (`stack_pbe_eval.grade`, sha256 `81114072…`, the same file the Codex manifest records) on the shown and held-out examples of the task's copy in the clean training split (`payloads-test-carve/stack_pbe_traced_v1_train.jsonl.gz`, sha256 `f605bfc0…`, 2,344 tasks).

- **All 1,911 pass.** Each names a distinct task in the clean training split, its examples equal that split's, and none is a dev task. No witness was dropped. The test split was not opened.
- **Lengths, in base ops** (`witnesses/witnesses.json`):

| step band | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all |
|---|---|---|---|---|---|---|---|
| clean train tasks | 423 | 666 | 430 | 596 | 220 | 9 | 2,344 |
| with a witness | 394 | 605 | 370 | 429 | 110 | 3 | **1,911** |
| median length | 14 | 15 | 23 | 34 | 70.5 | 79 | 21 |
| 90th percentile | 73 | 117 | 153 | 166 | 253 | 137 | 141 |
| longer than 48 (BEST's depth) | 68 | 138 | 121 | 173 | 72 | 2 | **574** (30%) |
| within 48: **trained** | 326 | 467 | 249 | 256 | 38 | 1 | **1,337** |
| round two's union, for scale | 126 | 201 | 91 | 71 | 12 | 0 | 501 |

- **Overlap with round two's labels.** 496 of round two's 501 tasks have a witness here, and 478 of those are within depth. On the 496 the median length is 8 ops for the witness and 9 for round two's program. 859 of the 1,337 trained tasks have no own-search label.

**Decision: train only on the 1,337 witnesses within depth 48.** The readout search cannot reproduce a longer program, and every own-search label it is compared with is within 48 by construction, so this keeps the label lengths comparable. Including the 574 long ones would also draw 11.1% more tokens per epoch than the control (`rows-check/all.out`; long programs pass through large stacks), against −2.49% for the 1,337. The 18 tasks where round two has a short program but the witness is long are left out, so the arm is the witness set alone, not a union with the harvest. Training on all 1,911 is a follow-up, not part of this record.

**Arms.** Both from scratch with [staged_arms.py](../experiments/staged_arms.py): the 1m policy, epoch 3 fixed in advance, 313,560 rows per epoch drawn task-uniform, batch 256, constant LR 1.25e-4, seeds 0–2, CUDA.

- **Control `staged`:** reused from traced-search-then-train (`traced-search-train-20261207/train-r1/policies/staged-s{0,1,2}-e3`, trained at clean `096d139`). It trains on v4 tasks only (6,360 fit tasks, no traced rows), so it is valid for the current training split. The training path (`stack_policy.py`, `stack_pbe.py`, `stack_machine.py`, `staged_arms.py`, `compute_optimal_mark28.py`, `hindsight_subtargets.py`, `uv.lock`) is unchanged between `096d139` and this record's commit. `solve.py` gained an optional per-task wall-clock cap (off under BEST) before the control's dev rows were read at `5ce6055`. Since `5ce6055` only the stack debugger and the traced data manifest have changed under `wandering_light/`, so every dev readout here runs the same search code.
- **Treatment `staged_new_fixed --new-tasks witnesses/tasks-depth48.jsonl`:** the same plus each of the 1,337 witness tasks as a task group of its own, at the control's rows per epoch. The draw is task-uniform, so witness tasks take 1,337 / 7,697 = 17.4% of the rows (round two: 7.3%), and each v4 task is drawn 17% less often.
- **Matched:** rows per update (256), updates (3 × 1,225) and the LR schedule. **Token gap, reported and not corrected:** the treatment draws 26,275,131 tokens per epoch against the control's 26,946,378, **−2.49%** (`rows-check/depth48.out`). traced-search-then-train corrected gaps above 2% by scaling rows per update; this record keeps rows per update matched instead, as its brief asks. The gap runs against the treatment.

**Readout.** Traced dev of the final carve (600 tasks, sha256 `c2ff6e0a…`, solve `tasks_sha256` `519cb0e9…`), graded on held-out examples, `python -m wandering_light.solve` (BEST: beam 64 × depth 48, guard both, library on, CPU, no wall-clock cap) with each treatment seed's epoch-3 checkpoint, one process per cell, under the 12 GB cap. Output goes to `checkpoints/traced-expert-train-20261208/` in the main checkout. Compared seed for seed with the existing dev rows of the control (`dev-r1/control-s*`), round one clean (`dev-r2/r1clean-s*`, 366 labels) and round two (`dev-r2/union-s*`, 501 labels), overall and by step band, with [readout.py](../experiments/traced_search_train/readout.py).

**Noise bar.** The control's spread over seeds on this dev, read before the earlier treatment trained: 90 / 83 / 80, so R = 10 and the bar is max(R, 6) = **10** for every contrast below (round two's own range is 5, round one clean's 8).

**Registered reading.** For each contrast, treatment seed s against the other arm's seed s:
- **Helps:** ahead in all three seed pairs, with a mean net gain of at least 10.
- **Null:** a mean net within ±10.
- **Hurts:** behind in all three pairs, with a mean net of −10 or less.
- **Mixed:** anything else.

Primary contrast: **treatment against control** (does it raise coverage?). The question "by how much more than the own harvest" is answered by **treatment against round one clean** (the 366-task harvest) and **treatment against round two** (501 labels, the stronger of the two), both read the same way, and by the ratio of mean net gains over the control (round one clean: +19.3; round two: +31.7).

**Prediction.** Coverage has grown roughly in step with label count so far (+19.3 at 366 labels, +28.3 at 476, +31.7 at 501), but the new labels are on tasks BEST's search could not find, the policy is small, and the rows shift is larger. I expect diminishing returns:
- Against control: **helps**, mean about +55 (range +35 to +75), about 23% of dev.
- Against round one clean: **helps**, mean about +36. The gain over control is about 2.5–3× round one clean's.
- Against round two: **helps**, mean about +24 (range +5 to +45). I give this about 65%; null is the main alternative.
- **Bands.** The witness set adds most, relative to round two, in bands 3 and 4–5 (2.7× and 3.6× the labels). At least a third of the net gain over round two is in bands 3 and above (round two over round one clean: 28% of gained tasks).

**Secondary readings (reported, not gated).**
- Verbatim gains: of the dev tasks the treatment gains, how many use a program that is verbatim among the 1,337 witnesses.
- Per-label yield: mean net gain over control per training label, against round one clean's and round two's.
- Not run: world-v3 dev (dilution check) and test. These checkpoints train only on the clean training split, so the owner may score them on test.

**What would change the plan.**
- **Helps against round two:** labels from a stronger search teach the policy more than its own harvest. Next: train on all 1,911 (long witnesses included, token gap corrected), and offer the policy to the stronger searcher as its learned arm.
- **Null against round two:** past about 500 labels, more labels from a stronger search are not what limits BEST at beam 64. The extra tasks may need programs the 1m policy cannot learn to reach, or the dilution of v4 rows cancels the gain. Next: an exposure-matched arm (`staged_new`), or a larger policy.
- **Hurts against round two:** the witnesses' style hurts imitation, or the 17% rows shift dilutes what v4 taught. Check v4 validation CE and world-v3 dev before anything else.

## Result (December 9)

**Training** at clean `6493e3a`, CUDA, 313–355 s a seed: W&B [g70v7fi6](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/g70v7fi6), [74ymo5ui](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/74ymo5ui), [ev0s487y](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/ev0s487y). Rows and tokens were as registered: 1,337 tasks, file sha256 `e6442bc5…`, 26,275,131 tokens per epoch. Validation CE at epoch 3 on the held-out v4 skeletons is 2.61 / 2.37 / 2.21, against the control's 2.61 / 2.59 / 2.66 and round two's 2.61 / 2.64 / 2.51. Moving 17% of the rows to witness tasks did not cost v4 loss.

**Dev** (600 tasks, held-out graded, `tasks_sha256` `519cb0e9…`, BEST's search at clean `6493e3a`, three cells in parallel under the 12 GB cap, no cell killed):

| arm | labels | s0 | s1 | s2 | mean | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert witnesses** | 1,337 | 138 | 141 | 140 | **139.7 (23.3%)** | 58.3 | 40.7 | 22.0 | 11.3 | 6.7 | 0.7 |
| round two (own search) | 501 | 118 | 113 | 117 | 116.0 (19.3%) | 50.3 | 35.3 | 14.3 | 8.7 | 6.3 | 1.0 |
| round one clean (own search) | 366 | 108 | 103 | 100 | 103.7 (17.3%) | 45.3 | 31.3 | 14.3 | 7.7 | 4.3 | 0.7 |
| control | 0 | 90 | 83 | 80 | 84.3 (14.1%) | 37.3 | 26.7 | 11.0 | 5.3 | 3.7 | 0.3 |

| expert witnesses against | gained / lost by seed | net by seed | mean net | reading (bar 10) | prediction |
|---|---|---|---|---|---|
| control | 57/9, 60/2, 61/1 | +48, +58, +60 | **+55.3** | **helps** | +55 (+35 to +75) |
| round one clean | 39/9, 47/9, 41/1 | +30, +38, +40 | **+36.0** | **helps** | +36 |
| round two | 33/13, 34/6, 31/8 | +20, +28, +23 | **+23.7** | **helps** | +24 (+5 to +45) |

- **Readings: helps, all three**, as predicted, and within a task of each predicted mean. The seed range is 3 (138–141), against 5–10 for the other arms.
- **How much more than the own harvest.** The gain over the control is +55.3 tasks (9.2 points), against +19.3 (3.2 points) for the 366-task harvest and +31.7 (5.3 points) for round two: 2.9× and 1.7×.
- **Bands.** Summed over seeds, the net against round two is +24 / +16 / +23 / +8 / +1 / −1 in bands 0–1 / 2 / 3 / 4–5 / 6–8 / 9+. Bands 3 and above hold 31 of 71 (44%), so the registered "at least a third" holds. The extra gain is mostly in band 3 (+7.7 tasks per seed); bands 6–8 and 9+ do not move. Against the control the split is +63 / +42 / +33 / +18 / +9 / +1.
- **Verbatim.** 9, 12 and 14 of the 57, 60 and 61 tasks gained over the control (16–23%) use a program verbatim among the 1,337 witnesses. Against round two the figure is 7, 7 and 6 of 33, 34 and 31. That is more than the harvest's 5–7%, but most gains are still new programs.
- **Per label.** The mean gain over the control per training label is 0.041 tasks, against 0.053 for round one clean and 0.063 for round two. More labels still buy coverage, at a falling rate.
- **Cost.** 152–165 million search executions a cell, 0.81–0.88× BEST's 188 million (round two: 171–183 million). Wall clock was 1,888–2,136 s a cell, on a shared CPU with three cells running.
- **For scale.** On the same dev, BEST with an 8× wider beam (b512) solves 20.7% at 7.2× the executions ([settled-ladders-on-graded-dev](settled-ladders-on-graded-dev.md)). BEST's beam over the 28 ops plus the 133 library words solves 17.8% (one seed, capped at 16 s a task; [policy-beam-with-library-words](policy-beam-with-library-words.md)). A C++ search with no model over the same words solves 30.8%, and the Codex branch's frozen system 59.0%.

**Limits.**
- **Count and source are confounded.** The arm has 2.7× round two's labels, and 859 of its 1,337 tasks have no own-search label. So this record shows that the witness set teaches more than the harvest did. It does not show that a label from the stronger search is worth more than one from BEST's own search: per label it yielded less. A count-matched arm (501 witnesses on round two's tasks, against round two) would separate the two.
- The 574 witnesses longer than 48 ops, and 18 tasks round two found within depth, are not trained on.
- Three seeds, and one witness set from one search run.
- Dev is the tuning split: nothing was tuned here, but every later choice made on it spends it.
- Not run: world-v3 dev and test. The checkpoints saw only the clean training split, so the owner may score them on test.

**Answer.** Witnesses from a strong search teach BEST's policy more than its own harvest did. Retrained on 1,337 verified base-op witnesses from the Codex native search, BEST's unchanged beam solves 23.3% of traced dev, against 17.3% for the 366-task own-search harvest and 19.3% for round two's 501 tasks. That is a mean net +36.0 and +23.7 tasks, ahead in every seed pair, against a bar of 10. The gain over the untrained-on-traced control is 9.2 points, 2.9× the harvest's 3.2. It is spread more evenly than the harvest's, with 44% of the extra gain over round two in bands 3 and above. The search spends fewer executions than BEST's, so the coverage comes from the policy, not from more search. Per label the witnesses yield less than the harvest did (0.041 against 0.053–0.063 dev tasks), and this arm had 2.7× the labels. So what the record shows is that a stronger searcher's larger label set is worth training on. Whether its labels are better one for one is not settled.

**Next (not started; the session that asked for this decides).**
- As registered for **helps**: train on all 1,911 witnesses, the long ones included, with the 11.1% token gap corrected before training.
- Offer this policy (`train/policies/staged_new_fixed-s0-e3`) to the native search as its learned arm.
- Optional: the count-matched arm, which would settle whether a label from the stronger search is better one for one.

Readout: `checkpoints/traced-expert-train-20261208/{figure.png,readout-vs-control,readout-vs-r1clean,readout-vs-union}/` and `readout-vs-*.out`; dev rows `dev/expert-s{0,1,2}-dev.json`; training `train/`, `train.out`; driver `run.sh` and `run.log`. The driver ran from the detached worktree `~/repos/worktrees/wandering-light/traced-expert-train` at `6493e3a`.

## Code and evidence

- [witnesses.py](../experiments/traced_expert_train/witnesses.py): replay check, lengths by band, task files.
- `experiments/staged_arms.py rows|train --arms staged_new_fixed --new-tasks`: token check and training.
- [readout.py](../experiments/traced_search_train/readout.py): dev by band and the paired contrasts.
- [figure.py](../experiments/traced_expert_train/figure.py): the result figure.
- Run output: `checkpoints/traced-expert-train-20261208/` in the main checkout: `witnesses/`, `rows-check/`, `train/`, `dev/`, `readout-vs-*/`, `figure.png`, `run.sh`, `run.log`.
