# Does training on the programs search finds on traced tasks raise coverage?

**Round one harvested December 8; the retrain waits for the final carve.** BEST found programs that pass held-out examples for **468 of 2,927** traced training tasks (16%). 311 came from search and 157 from the in-run library, and 321 are distinct. The sixth carve's stricter world-v3 rule keeps 253 of its 2,321 training tasks. No retrained policy has been read yet.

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

**Follow-up drafted (not registered):** [rl-versus-expert-iteration](rl-versus-expert-iteration.md) asks whether groups of programs sampled from BEST, as plain RL would collect them, get mixed rewards on enough training tasks to learn from, compared with the labels the beam yields. It is a 1–2 h CPU gate that runs before any RL training arm.

## Code and evidence

- [harvest.py](../experiments/traced_search_train/harvest.py): harvest, counts, figure.
- [readout.py](../experiments/traced_search_train/readout.py): dev by band, paired contrast, verbatim check, figure.
- `experiments/staged_arms.py --new-tasks/--wandb`: the arms.
- `python -m wandering_light.solve --library`: the retrieval control.
- Run output: `checkpoints/traced-search-train-20261207/` in the main checkout: `round1/`, `noise-floor/`, `train-r1/`, `dev-r1/`.
