# Do the settled search and policy ladders stay flat on graded dev sets?

**Registered December 8; nothing run yet.** Beam width, depth, policy size and world training data were each called flat ([v4-beam-width-and-cost](v4-beam-width-and-cost.md), [world-v3-depth-and-training-data](world-v3-depth-and-training-data.md), [staged-policy-size](staged-policy-size.md)). That reading came from 44 world-v3 eval tasks, where the baseline solves 1, and from the 300-task v4 cohort. Two dev sets now have graded difficulty and baselines well above zero. On the world-v3 dev half (258 tasks), BEST solves 11, 9 of them in the 43 tasks at 20 ops or fewer ([world-v3-dev-split](world-v3-dev-split.md)). On traced dev it solves about 15% of 600 tasks across six step bands ([traced-library-data](traced-library-data.md)). This record re-reads the ladders there. Item 3 of the traced search-then-train brief.

## Registration

**Cells.** Each cell is one setting away from BEST, run with `python -m wandering_light.solve` or `experiments/best_system_cells.py run --cells <cell>`, one process per cell, under the 12 GB cap, held-out graded:
- width b128 and b256 (b512 costs about 9× BEST and is left out unless b256 moves);
- depth d96 and d192;
- policy size 2m-s0-e3 and 10m-s0-e3 (`checkpoints/size-20260922/`, the same September recipe as BEST, which is 1m-s0-e3);
- world data, on traced dev only. The existing world arms trained on all of world-v3 train, dev half included, so they are not read on world-v3 dev, and a fit-only world arm would need a new training run.

**Reference.** BEST and the staged seeds score 11/11/11 on world-v3 dev. Their pairwise disagreement is one or two tasks each way. The retrained staged seeds of [traced-search-then-train](traced-search-then-train.md) score 11/12/12. On traced dev the reference is BEST on the final carve, and the floor is that record's control range R.

**Reading.** A rung moves when its net gain over BEST, gains minus losses task by task, is at least 3 on world-v3 dev, or at least max(R, 6) on traced dev. Anything smaller is flat. Each band is reported too: on world-v3 dev, ≤20, 21–100 and >100 witness ops; on traced dev, the six step bands.

**Prediction.** Every rung is flat on both dev sets. Width is the most likely to move, by at most +2 net on world-v3 dev, and it adds memorised fits, as on the v4 cohort (#99). Depth adds nothing, because the world-v3 solves sit at 8 ops or fewer and the traced ones are short. A rung that moves would reopen that ladder for the recipe.

## Code and evidence

Run output: `checkpoints/traced-search-train-20261207/ladders/` in the main checkout.
