# Does training on the programs search finds on traced tasks raise coverage?

**Registered December 7; round one is running.** BEST solves 86 of the 600 traced dev tasks of the second carve ([traced-library-data](traced-library-data.md)). This record asks whether the programs it finds on the traced training tasks (2,710 in the fifth carve), added to its policy's training data, make the retrained policy solve more dev tasks, in which step bands, and whether repeating the loop adds more. Nothing below is a result yet.

## Round one: registration

**Carve.** The registration was first written against the second carve (train gz sha256 `2423a1af…`, dev `ab5dd41e…`). Reviews of traced-values-dev-set (#207) then changed it three times. The third carve removed 82 training tasks, some of them the same function as a world-v3 dev value under other syntax, added 18, and swapped 12 dev tasks. The fourth carve marks a task as a world-v3 value when its expression reproduces that value on every input the value was traced on. It removed 147 more training tasks, mostly world-v3 dev or eval duplicates, added 28, and swapped 1 dev task. The fifth carve also ran every expression on world-v3's own tasks. It removed 35 more training tasks, among them two that reproduce world-v3 dev task `mbpp-632` on all of its examples, added 1, and swapped 3 dev tasks. The fifth carve (train gz sha256 `a88ccf1d…`, 2,710 tasks; dev `7ecee5eb…`, 600 tasks; `checkpoints/traced-values-20261207/payloads-fifth-carve/`, branch commit `f069711`) is the one used below. Every switch came before any treatment training or dev readout.

**Harvest.** `python -m wandering_light.solve` (BEST: beam 64 × depth 48, guard both, library on, CPU) ran at clean `8985837`, under the 12 GB cap, over the second carve's training file. The tasks later carves added were solved in runs of their own: 18 from the third carve, then 1 from the fifth. Each of those runs' libraries held only its own programs. Together the three runs cover every fifth-carve training task. `harvest.py` joins them to the fifth carve's training file by `behaviour`. A library fit counts only when the program came from a search on a fifth-carve training task, so nothing from a removed task reaches training. Every task whose program passes its held-out examples becomes a training task with that program (`experiments/traced_search_train/harvest.py`). Programs that fit only the shown examples are left out. Library fits that pass held-out are kept, and counted apart. At the dev rates by band, about 500 are expected.

**Arms.** Both are trained from scratch with `experiments/staged_arms.py`: the 1m policy, epoch 3 fixed in advance, 313,560 rows per epoch drawn task-uniform, batch 256, constant LR 1.25e-4, seeds 0–2, CUDA. The arms see the same rows per update, updates and LR schedule.

- **Control `staged`:** BEST's own recipe, retrained in this harness (`train-r1/`, W&B `abhishekraok-na/wandering-light-rollout-policy`). Seed 0 was expected to reproduce BEST's weights byte for byte, as model-size-at-fixed-epoch (#159) did in September, and it did not. Train CE agrees to three decimals at every epoch: 1.1366, 0.5847 and 0.4503 against BEST's 1.1360, 0.5843 and 0.4504. Validation CE at epoch 3 is 2.605 against 2.676. The cause is not isolated. Code that the training path imports changed between `d55ed89` and `096d139`, including the encoder and the action head, and library versions are not recorded. The control is therefore the retrained seeds, not BEST.
- **Treatment `staged_new_fixed --new-tasks <harvest>/tasks.jsonl`:** the same, plus each harvested task as a task group of its own. The draw is task-uniform, so a harvest of N tasks takes N/(6,360+N) of the rows, about 7% at N = 500, and v4 tasks are drawn that much less often.
- **Tokens:** both arms record `tokens_per_epoch`. A gap is reported. If it exceeds 2%, it is corrected before training by scaling the treatment's rows per update and per epoch together.
- **Retrieval control, CPU only:** BEST with its library seeded with the harvested programs (`solve --library`), no retraining. It shows what reusing the found programs verbatim buys without any learning.

**Readout.** Traced dev (fifth carve), 600 tasks graded on held-out examples, BEST's search with each arm's epoch-3 checkpoint, one process per cell. Results go to `checkpoints/traced-search-train-20261207/` in the main checkout. The primary number is dev tasks solved, compared treatment seed s against control seed s.

**Noise floor.** The noise floor is the retrained control's spread between its three seeds on traced dev (`dev-r1/control-s{0,1,2}-dev.json`), read before the treatment trains. Same-seed reruns of this trainer were bitwise identical in September ([staged-policy-size](staged-policy-size.md)). They carry no noise, so the floor comes from different seeds. The plan was to take the floor from the September `staged-s{1,2}-e3` checkpoints next to BEST. Those runs were stopped part-way, when the dev split changed and when the retrained control turned out to differ from BEST, and none of them is a result (`noise-floor/stopped-*`).

**Registered reading.**
- **Helps:** treatment above control in all three seed pairs, and a mean gain of at least max(R, 6) tasks, where R is the control's range over seeds.
- **Null:** a mean gain within ±max(R, 6).
- **Hurts:** treatment below control in all three pairs by more than max(R, 6) on the mean.

**Prediction.** Helps, by +12 on the mean (anywhere from +6 to +25), with at least three quarters of the gain in bands 0–1, 2 and 3. Bands 6–8 and 9+ move by 2 or fewer each, because found programs are short (dev medians of 5–18 ops) and #161 moved nothing on long tasks.

**Secondary readings (reported, not gated):**
- **Verbatim gains:** of the dev tasks the treatment gains over its same-seed control, how many use a program that is verbatim among the harvested ones. Dev and train share no expression text, so a verbatim gain is a different expression with the same values on these inputs.
- **Retrieval control:** BEST plus the seeded library, against BEST alone on the same dev. Suppose the retrained gain is no larger than this, and mostly verbatim. Then the loop is acting as a cache, and training is not generalising.
- **World-v3 dev half (258 tasks):** the control seeds score 11/11/11 ([world-v3-dev-split](world-v3-dev-split.md)). The prediction is that each treatment seed stays within 2 of 11. A mean below 9 means the traced rows dilute what v4 taught.

**What would change the plan.**
- **Null:** the found programs teach nothing the v4 policy lacks. Round two is then worth running only if round one's harvest is a different mix from dev's baseline solves.
- **Helps, mostly in bands 3 and above:** the loop teaches composition, which is item 2's question.
- **Helps, but mostly verbatim and matched by the retrieval control:** the next step is a library, not training.

**Round two.** Treatment seed 0 (fixed now, not picked by dev) searches the training split again under BEST's search settings. The union of the two rounds' harvests trains a round-two treatment, with seeds and control as above. The round-two readout is registered here before it trains.

## Code and evidence

- [harvest.py](../experiments/traced_search_train/harvest.py): harvest, counts, figure.
- [readout.py](../experiments/traced_search_train/readout.py): dev by band, paired contrast, verbatim check, figure.
- `experiments/staged_arms.py --new-tasks/--wandb`: the arms.
- `python -m wandering_light.solve --library`: the retrieval control.
- Run output: `checkpoints/traced-search-train-20261207/` in the main checkout: `round1/`, `noise-floor/`, `train-r1/`, `dev-r1/`.
