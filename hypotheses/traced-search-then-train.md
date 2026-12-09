# Does training on the programs search finds on traced tasks raise coverage?

**Round one helps, as registered (December 8).** Retraining on the programs BEST's search found on traced training tasks takes traced dev from 14.1% to 18.8% (control 90/83/80, treatment 109/118/111 of 600 on seeds 0–2): a mean net gain of +28.3 tasks against a bar of 10, ahead in all three seed pairs. 80% of the gain is in bands 0–1, 2 and 3, and only 5–7% of gained tasks reuse a harvested program verbatim. Reusing the harvested programs as a library without retraining gains 10 over BEST. On world-v3 dev it neither helps nor dilutes (mean 13.0 against 11.7 of 258). **Round two helps too, as registered (December 8).** On the new 2,344-task training split, round two solves 118/113/117 against round one clean's 108/103/100: net +10/+10/+17, mean +12.3 against the bar of 10, ahead in every seed pair (19.3% against 17.3%). The prediction (mean +5, likely null) missed high. The loop stops here (owner, December 8: "Stop here"): round three is not run.

BEST solves 89 of the 600 traced dev tasks of the final carve ([traced-library-data](traced-library-data.md)). This record asks whether the programs it finds on the traced training tasks, added to its policy's training data, make the retrained policy solve more dev tasks, in which step bands, and whether repeating the loop adds more. Nothing below is a result yet.

## Round one: registration

**Carve.** The registration was first written against the second carve (train gz sha256 `2423a1af…`, dev `ab5dd41e…`). Reviews of traced-values-dev-set (#207) then changed it five times. The third carve removed 82 training tasks, some of them the same function as a world-v3 dev value under other syntax, added 18, and swapped 12 dev tasks. The fourth carve marks a task as a world-v3 value when its expression reproduces that value on every input the value was traced on. It removed 147 more training tasks, mostly world-v3 dev or eval duplicates, added 28, and swapped 1 dev task. The fifth carve also ran every expression on world-v3's own tasks. It removed 35 more training tasks, among them two that reproduce world-v3 dev task `mbpp-632` on all of its examples, added 1, and swapped 3 dev tasks. The sixth carve added a stricter world-v3 rule. The final carve (December 8) follows the owner's "tasks only" rule. A traced task is left out when it matches a world-v3 eval task (both splits) or a world-v3 dev task (training split only), by expression or by behaviour on the task's examples. Values a world-v3 solution only passes through, such as `len(arr)`, are kept. **The final carve is the one used below:** train gz sha256 `d70135b3…` (2,867 tasks: 498/780/516/689/316/68 by band), dev `c2ff6e0a…` (600 tasks, solve `tasks_sha256` `519cb0e9…`). It is in `checkpoints/traced-values-20261207/payloads-final-carve/`, on main at `7972e57`, Hub revision `50a239f4`. BEST's baseline there is 89/600, which is 39/25/12/8/4/1 by band (`traced-values-20261207/best-dev.json`). Every switch came before any treatment training or dev readout.

**Harvest.** `python -m wandering_light.solve` (BEST: beam 64 × depth 48, guard both, library on, CPU) ran at clean `8985837`, under the 12 GB cap, over the second carve's training file. The tasks later carves added were solved in runs of their own: 18 from the third carve, then 1 from the fifth. Each of those runs' libraries held only its own programs. Together the runs cover every training task of the third to sixth carves. The final carve's tasks not in any of them are solved the same way first (`on-final.sh`). `harvest.py` joins the runs to the final carve's training file by `behaviour`. A library fit counts only when the program came from a search on a final-carve training task, so nothing from a removed task reaches training. Every task whose program passes its held-out examples becomes a training task with that program (`experiments/traced_search_train/harvest.py`). Programs that fit only the shown examples are left out. Library fits that pass held-out are kept, and counted apart. At the dev rates by band, about 500 are expected.

**Arms.** Both are trained from scratch with `experiments/staged_arms.py`: the 1m policy, epoch 3 fixed in advance, 313,560 rows per epoch drawn task-uniform, batch 256, constant LR 1.25e-4, seeds 0–2, CUDA. The arms see the same rows per update, updates and LR schedule.

- **Control `staged`:** BEST's own recipe, retrained in this harness (`train-r1/`, W&B `abhishekraok-na/wandering-light-rollout-policy`). Seed 0 was expected to reproduce BEST's weights byte for byte, as model-size-at-fixed-epoch (#159) did in September, and it did not. Train CE agrees to three decimals at every epoch: 1.1366, 0.5847 and 0.4503 against BEST's 1.1360, 0.5843 and 0.4504. Validation CE at epoch 3 is 2.605 against 2.676. The cause is not isolated. Code that the training path imports changed between `d55ed89` and `096d139`, including the encoder and the action head, and library versions are not recorded. The control is therefore the retrained seeds, not BEST.
- **Treatment `staged_new_fixed --new-tasks <harvest>/tasks.jsonl`:** the same, plus each harvested task as a task group of its own. The draw is task-uniform, so a harvest of N tasks takes N/(6,360+N) of the rows, about 7% at N = 500, and v4 tasks are drawn that much less often.
- **Tokens:** both arms record `tokens_per_epoch`. A gap is reported. If it exceeds 2%, it is corrected before training by scaling the treatment's rows per update and per epoch together. The control draws 26,946,378 tokens per epoch. On the sixth carve's harvest (253 tasks) the treatment draws 26,792,844, which is 0.57% fewer (`rows-check/sixth.out`). The final carve's harvest is checked the same way before training.
- **Retrieval control, CPU only:** BEST with its library seeded with the harvested programs (`solve --library`), no retraining. It shows what reusing the found programs verbatim buys without any learning.

**Readout.** Traced dev of the final carve (see **Carve**), 600 tasks graded on held-out examples, BEST's search with each arm's epoch-3 checkpoint, one process per cell. Results go to `checkpoints/traced-search-train-20261207/` in the main checkout. The primary number is dev tasks solved, compared treatment seed s against control seed s.

**Noise floor.** The noise floor is the retrained control's spread between its three seeds on traced dev (`dev-r1/control-s{0,1,2}-dev.json`), read before the treatment trains. Same-seed reruns of this trainer were bitwise identical in September ([staged-policy-size](staged-policy-size.md)). They carry no noise, so the floor comes from different seeds. The plan was to take the floor from the September `staged-s{1,2}-e3` checkpoints next to BEST. Those runs were stopped part-way, when the dev split changed and when the retrained control turned out to differ from BEST, and none of them is a result (`noise-floor/stopped-*`).

**Floor, read December 8 before the treatment trained.** The retrained control solves **90, 83 and 80** of the final dev's 600 on seeds 0–2 (mean 84.3; `dev-r1/control-s{0,1,2}-dev.json`). So R = 10 and the bar is max(R, 6) = **10**. BEST, which is September's seed 0, solves 89.

**Registered reading.**
- **Helps:** treatment above control in all three seed pairs, and a mean gain of at least max(R, 6) tasks, where R is the control's range over seeds.
- **Null:** a mean gain within ±max(R, 6).
- **Hurts:** treatment below control in all three pairs by more than max(R, 6) on the mean.

**Prediction.** Helps, by +12 on the mean (anywhere from +6 to +25), with at least three quarters of the gain in bands 0–1, 2 and 3. Bands 6–8 and 9+ move by 2 or fewer each, because found programs are short (dev medians of 5–18 ops) and #161 moved nothing on long tasks.

**Secondary readings (reported, not gated):**
- **Verbatim gains:** of the dev tasks the treatment gains over its same-seed control, how many use a program that is verbatim among the harvested ones. Dev and train share no expression text, so a verbatim gain is a different expression with the same values on these inputs.
- **Retrieval control:** BEST plus the seeded library, against BEST alone on the same dev. Suppose the retrained gain is no larger than this, and mostly verbatim. Then the loop is acting as a cache, and training is not generalising.
- **World-v3 dev half (258 tasks):** the retrained control seeds score 11/12/12 (`world-dev/`), against 11/11/11 for the September seeds ([world-v3-dev-split](world-v3-dev-split.md)). The prediction is that each treatment seed stays within 2 of 11. A mean below 9 means the traced rows dilute what v4 taught.

**What would change the plan.**
- **Null:** the found programs teach nothing the v4 policy lacks. Round two is then worth running only if round one's harvest is a different mix from dev's baseline solves.
- **Helps, mostly in bands 3 and above:** the loop teaches composition, which is item 2's question.
- **Helps, but mostly verbatim and matched by the retrieval control:** the next step is a library, not training.

**Round two.** Treatment seed 0 (fixed now, not picked by dev) searches the training split again under BEST's search settings. The union of the two rounds' harvests trains a round-two treatment, with seeds and control as above. The round-two readout is registered here before it trains.

## Round one: harvest (December 8)

BEST ran on the second carve's 2,927 training tasks at clean `8985837`, in 9,165 s of task clock on a contended CPU. The JSON's `dirty: false` was taken at the end, against a later HEAD; `round1/commit.txt` and `dirty.txt` record the tree at launch. 468 tasks pass held out, and 132 more fit only the shown examples.

| band (Python steps) | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all |
|---|---|---|---|---|---|---|---|
| found / tasks | 112/494 | 180/786 | 86/532 | 73/698 | 13/333 | 4/84 | **468/2,927** |
| % (dev baseline, second carve) | 23 (38) | 23 (23) | 16 (12) | 10 (8) | 4 (4) | 5 (1) | 16 (14) |
| median program length, ops | 5 | 7.5 | 11.5 | 12 | 10 | 11.5 | |

- **By family:** hand-written 22/95, CodeI/O 83/484, KodCode 363/2,348. Train's 0–1 band is half KodCode. Dev's band takes a third from each family, and hand-written tasks are the easiest, which is why train's 0–1 rate sits below dev's.
- **Chains:** 536 solutions give several tasks (1,370 tasks). 131 of those solutions have at least one task found: 103 give one program, 22 give two, 4 give three and 2 give four. 15 have every task found. Among nested pairs, both members are found in 17, only the smaller in 107, only the larger in 23, and neither in 663. The 107 are [chain-extension-search](chain-extension-search.md)'s targets.
- **Library:** 157 of the 468 are library fits, programs found earlier in the run that also pass a later task's held-out examples. They give 321 distinct programs.
- **Carves:** joined by `behaviour`, round one and two small top-up runs (`added-*-carve.jsonl`; 18, 1 and 5 tasks, 1 found) cover every task of the third to sixth carves. On the sixth carve 253 of 2,321 are found. The 0–1 band falls from 112 to 29 found, because the rule removes simple values such as `len(a1)` that some world-v3 solution also computes. 6 library fits there drop out because their program was first found on a removed task. Whether that rule stands is the owner's call (traced-values-dev-set (#207)). The treatment trains on the final carve's harvest.

Figure: `round1/harvest-full/harvest.png`. Counts: `round1/harvest-full/harvest.json` and `round1/harvest-sixth/harvest.json`.

## Round one: result (December 8)

The final carve's harvest found **476 of 2,867** training tasks (16.6%): 326 from search and 150 library fits, 321 distinct programs (`round1/harvest-final/`). Two library fits whose program was first found outside the final carve were dropped. Treatment tokens per epoch: 26,628,503, 1.18% below the control's, under the 2% limit (`rows-check/final.out`). The treatment trained at `a0ed9d2` (W&B runs `aciwyrd4`, `j8kmncst`, `tptpt3ox` in `abhishekraok-na/wandering-light-rollout-policy`).

| traced dev, 600 tasks | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| control (retrained BEST recipe) | 90 (15.0%) | 83 (13.8%) | 80 (13.3%) | 84.3 (14.1%) |
| treatment (+ harvested programs) | 109 (18.2%) | 118 (19.7%) | 111 (18.5%) | 112.7 (18.8%) |
| gained / lost / net | 27 / 8 / **+19** | 45 / 10 / **+35** | 36 / 5 / **+31** | **+28.3** |

- **Reading: helps**, as registered: the treatment is ahead in every seed pair, and the mean net, +28.3, clears max(R, 6) = 10. The predicted +12 (range +6 to +25) was too low.
- **Bands.** Summed over seeds, the net is +32 / +26 / +10 / +13 / +5 / −1 in bands 0–1 / 2 / 3 / 4–5 / 6–8 / 9+. The first three bands hold 68 of 85 (80%), as predicted (at least three quarters). Bands 6–8 and 9+ move by +1.7 and −0.3 per seed, inside the predicted 2. So the loop mostly teaches short programs, not composition, and item 2's question stays with [chain-extension-search](chain-extension-search.md).
- **Verbatim.** 2, 3 and 2 of the 27, 45 and 36 gained tasks use a program verbatim among the harvested ones.
- **Retrieval control.** BEST with its library seeded with the 476 harvested programs, without retraining, solves **99 (16.5%)**: 11 gained over BEST, all verbatim, and 1 lost, net +10 (`dev-r1/retrieval-dev.json`, `readout-retrieval-final/`). The retrained gain is about three times that and mostly not verbatim, so by the registered test the loop is not acting as a cache. The two were not combined.
- **World-v3 dev half: no dilution.** The treatment solves 14 / 12 / 13 of 258 (mean 13.0, 5.0%) against the control's 11 / 12 / 12 (4.5%). Paired by seed that is net +3, 0 and +1, within the one-or-two-task disagreement between seeds. The registered warning (a mean below 9) does not fire. The prediction (each seed within 2 of 11) misses on seed 0, upward. The tasks that move (`mbpp-35`, `mbpp-66`, `mbpp-171`, `mbpp-234`, `mbpp-664`, `mbpp-697`) are the short ones that wider beams also gain or lose (`world-dev/treatment-s{0,1,2}-world-dev.json`).
- **Limits.** One harvest at beam 64; three seeds. Dev is the split this project tunes on: nothing here was tuned, but every later choice made on it spends it. The control is the retrained recipe, not BEST (see **Arms**); against BEST's 89 the treatment's mean is +23.7.

Figure: `readout-r1-final/readout.png`. Counts and task lists: `readout-r1-final/readout.json`; dev rows `dev-r1/{control,treatment}-s{0,1,2}-dev.json`; log `on-final-final.log`.

## Round two: registration (December 8, before retraining)

**Search.** As registered under **Round two**: round one's treatment seed 0 (`train-r1-treatment-final/policies/staged_new_fixed-s0-e3`) searches the final carve's 2,867 training tasks under BEST's search settings (beam 64 × depth 48, guard both, library on), CPU, under the 12 GB cap, at clean `e6d55a3` (`round2/run-search.sh`, started 15:08 PT). It was started before this readout was registered. That is allowed, since the search reads no dev.

**Harvest.** `harvest.py` on round two's rows. The union keeps round one's program for every task round one found and adds round two's program for tasks only round two found, so round one's labels are unchanged and the new tasks are the only difference. Programs that fit only the shown examples are left out, as before.

**Arms.** Round-two treatment `staged_new_fixed --new-tasks <union>`, seeds 0–2, from scratch, the same recipe as round one. Token gap against the control is checked as before: above 2% it is corrected before training.

**Readout.** Traced dev, as in round one. The primary contrast is round-two treatment seed s against round-one treatment seed s. Round-two against control seed s is reported.

**Floor and reading.** R is 10: the larger of the control's range over seeds (10) and round one's treatment range (9). The bar is max(R, 6) = 10.
- **Adds:** round two above round one in all three seed pairs, with a mean net of at least 10.
- **Null:** a mean net within ±10.
- **Hurts:** below in all three pairs, with a mean net of −10 or less.
- **Mixed:** anything else.

**Prediction.** Round two finds 560–650 of the 2,867 training tasks, most of round one's 476 among them. The union is about 600, the new tasks mostly in bands 2–4-5. On dev, round two against round one has a mean net of +5 (−3 to +12): most likely **null**. The new tasks add about 2 points of the rows (7% to about 9%), and round one already took the easy gains.

**Amended December 8, before any round-two training: the locked test split.** The owner carved a test split out of training ([traced-library-data](traced-library-data.md)). The 300 test tasks and 223 that share a solution with one leave training, which drops to 2,344 tasks (`payloads-test-carve/`, train `f605bfc0…`). 73 of round one's 476 labels fall in those tasks (41 test, 32 siblings), so the registered contrast changes:
- **Both arms train only on the new training split.** `harvest.py` joins each round's rows to the new train file. Library fits first found on a removed task drop out, as before.
- **Baseline arm: round one clean.** Round one's rows joined to the new train file, retrained with seeds 0–2: **366 tasks**. 403 of round one's 476 are in the new split, and 37 of those drop out as library fits whose program was first found on a removed task. So round one clean loses 23% of round one's labels.
- **Round two:** round one clean's labels, plus programs for tasks only round two found, on the new train file.
- **Primary contrast:** round two against round one clean, seed by seed, with the reading and bar (10) unchanged. Round one clean against round one is reported.
- **Prediction for round one clean:** 104 to 113 on dev (round one: 112.7), a little lower for the lost labels. The round-two prediction stands, against round one clean. (Both stated before any round-two training; the 366 count was corrected after an independent check of the script.)
- Round one's own checkpoints trained on 41 test tasks' programs and are never read on test.

**What would change the plan.**
- **Adds:** run round three from round two's seed 0.
- **Null:** the loop saturates at beam 64 after one round. The next harvest uses a wider beam, if the traced-dev width cells of [settled-ladders-on-graded-dev](settled-ladders-on-graded-dev.md) move, or chain extension for the long bands.
- **Hurts:** stop the loop and keep round one.

**RL follow-up, parked (December 8):** [rl-versus-expert-iteration](rl-versus-expert-iteration.md) drafted a 1–2 h CPU gate asking whether groups of programs sampled from BEST get mixed rewards on enough training tasks for plain RL to learn from. The owner put RL on hold ("I agree we need beam"). Nothing ran.

## Round two: result (December 8)

**Search.** Round one's treatment seed 0 verified programs for 641 of the 2,867 training tasks (22.4%; round one's BEST search: 476, 16.6%), in 9,877 s of CPU on a contended machine, inside the predicted 560–650. 219 came from the in-run library. Joined to the new 2,344-task training split, round two has labels for 455 tasks, round one clean for 366, and the union for 501 (+135 tasks, +37%):

| labels | 0-1 | 2 | 3 | 4-5 | 6-8 | 9+ | total |
|---|---|---|---|---|---|---|---|
| round one clean | 92 | 146 | 63 | 55 | 10 | 0 | 366 |
| round two's search alone | 120 | 182 | 80 | 61 | 12 | 0 | 455 |
| union (trained) | 126 | 201 | 91 | 71 | 12 | 0 | 501 |

**Training.** Token gaps against the control: round one clean −0.88%, union −1.47%, both under 2%. Seeds 0–2, CUDA, about 5.5 min each. W&B, seeds 0/1/2: round one clean [1q50xbah](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/1q50xbah), [to4836gl](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/to4836gl), [21uwvm97](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/21uwvm97); union [lysq3v7t](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/lysq3v7t), [5y29tw0n](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/5y29tw0n), [xjg7unpd](https://wandb.ai/abhishekraok-na/wandering-light-rollout-policy/runs/xjg7unpd).

**Dev (600 tasks, held-out graded).**

| arm | s0 | s1 | s2 | mean | 0-1 | 2 | 3 | 4-5 | 6-8 | 9+ |
|---|---|---|---|---|---|---|---|---|---|---|
| **round two (union)** | 118 | 113 | 117 | **116.0** (19.3%) | 50.3 | 35.3 | 14.3 | 8.7 | 6.3 | 1.0 |
| round one clean | 108 | 103 | 100 | 103.7 (17.3%) | 45.3 | 31.3 | 14.3 | 7.7 | 4.3 | 0.7 |
| round one (2,867-task split) | 109 | 118 | 111 | 112.7 (18.8%) | 48.0 | 35.3 | 14.3 | 9.7 | 5.3 | 0.0 |
| control | 90 | 83 | 80 | 84.3 (14.1%) | 37.3 | 26.7 | 11.0 | 5.3 | 3.7 | 0.3 |

- **Registered reading: helps.** Seed pairs gain 20/20/27 tasks and lose 10/10/10: net +10, +10, +17, mean +12.3 against the bar of 10 and ahead in every pair. `readout.py` printed a bar of 8 (round one clean's own range); the registered bar is 10, and the reading is the same under either. The prediction (+5, from −3 to +12) missed high: the second round was not saturated.
- **Where.** Summed over seeds, the gained tasks are 22 in 0–1, 19 in 2, 7 in 3, 8 in 4–5, 9 in 6–8 and 2 in 9+. 19 of the 67 gains (28%) are in 4–5 and above, though each of those bands' means moves by only 1–2 tasks. 2–3 gained tasks per seed reuse a harvested program verbatim.
- **Round one clean missed its prediction low.** 103.7 against 104–113. Losing 23% of round one's labels cost about 9 tasks on dev (112.7 to 103.7), so labels still buy coverage at this scale.
- **Round two against round one as trained** is +3.3, but round one trained on 110 more labels, 41 of them on test tasks, so the clean contrast is the registered one.
- **Cost.** Each round costs about 2.7 h of CPU search on the training split plus 17 min of GPU training; dev search stays at BEST's cost (0.91–0.97× BEST's executions).
- **Not run on world-v3 dev or test.** Round two's checkpoints trained only on the new split, so they may be read on test; the owner scores test.

**Next (held for the owner, December 8).** The registered next step is round three from round two's seed 0. Two things changed since it was registered. The Codex auto-research branch `codex/traced-stack-dsl` solves 49.5% of dev at 0.16× BEST's wall clock with a portfolio of native stack searches (independently re-graded: 297/600), and it already runs its own clean expert iteration with that stronger searcher (63.5% of clean train found). A round three with BEST's beam would also share the CPU with that session for about 3 h. The open choice: round three as registered, or stop here and leave expert iteration to the stronger searcher, offering it round two's 501 labels.

**Decision (2026-12-08): "Stop here".** Expert iteration with BEST's beam ends after round two. Revisit if a stronger searcher's harvest is to be retrained into a policy with this recipe. Round two's labels (501 tasks, all in the 2,344-task training split, each verified on its held-out examples) are at `checkpoints/traced-search-train-20261207/round2/union/tasks.jsonl` for any arm that trains on the training split; its checkpoints `train-r2-union/policies/staged_new_fixed-s{0,1,2}-e3` saw no test task.

Readout: `checkpoints/traced-search-train-20261207/readout-r2/{readout.json,readout.png}`, `readout-r2.out`; dev rows `dev-r2/`; harvests `round2/{harvest-r1clean,harvest-r2,union}/`; driver `round2/on-round2.sh` and its log.

## Code and evidence

- [harvest.py](../experiments/traced_search_train/harvest.py): harvest, counts, figure.
- [readout.py](../experiments/traced_search_train/readout.py): dev by band, paired contrast, verbatim check, figure.
- `experiments/staged_arms.py --new-tasks/--wandb`: the arms.
- `python -m wandering_light.solve --library`: the retrieval control.
- Run output: `checkpoints/traced-search-train-20261207/` in the main checkout: `round1/`, `noise-floor/`, `train-r1/`, `dev-r1/`.
