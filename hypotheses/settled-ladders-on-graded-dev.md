# Do the settled search and policy ladders stay flat on graded dev sets?

**World-v3 dev, December 8: beam 256 moves (+3 net); beam 128, both depths and both larger policies are flat.** Beam 512 is running. Traced dev waits for the final carve.

Beam width, depth, policy size and world training data were each called flat ([v4-beam-width-and-cost](v4-beam-width-and-cost.md), [world-v3-depth-and-training-data](world-v3-depth-and-training-data.md), [staged-policy-size](staged-policy-size.md)). That reading came from 44 world-v3 eval tasks, where the baseline solves 1, and from the 300-task v4 cohort. Two dev sets now have graded difficulty and baselines well above zero. On the world-v3 dev half (258 tasks), BEST solves 11, 9 of them in the 43 tasks at 20 ops or fewer ([world-v3-dev-split](world-v3-dev-split.md)). On traced dev it solves about 15% of 600 tasks across six step bands ([traced-library-data](traced-library-data.md)). This record re-reads the ladders there. Item 3 of the traced search-then-train brief.

## Registration

**Cells.** Each cell is one setting away from BEST, run with `python -m wandering_light.solve` or `experiments/best_system_cells.py run --cells <cell>`, one process per cell, under the 12 GB cap, held-out graded:
- width b128 and b256 (b512 costs about 9× BEST and is left out unless b256 moves);
- depth d96 and d192;
- policy size 2m-s0-e3 and 10m-s0-e3 (`checkpoints/size-20260922/`, the same September recipe as BEST, which is 1m-s0-e3);
- world data, on traced dev only. The existing world arms trained on all of world-v3 train, dev half included, so they are not read on world-v3 dev, and a fit-only world arm would need a new training run.

**Reference.** BEST and the staged seeds score 11/11/11 on world-v3 dev. Their pairwise disagreement is one or two tasks each way. The retrained staged seeds of [traced-search-then-train](traced-search-then-train.md) score 11/12/12. On traced dev the reference is BEST on the final carve, and the floor is that record's control range R.

**Reading.** A rung moves when its net gain over BEST, gains minus losses task by task, is at least 3 on world-v3 dev, or at least max(R, 6) on traced dev. Anything smaller is flat. Each band is reported too: on world-v3 dev, ≤20, 21–100 and >100 witness ops; on traced dev, the six step bands.

**Prediction.** Every rung is flat on both dev sets. Width is the most likely to move, by at most +2 net on world-v3 dev, and it adds memorised fits, as on the v4 cohort (#99). Depth adds nothing, because the world-v3 solves sit at 8 ops or fewer and the traced ones are short. A rung that moves would reopen that ladder for the recipe.

## World-v3 dev half (December 8)

Each cell ran under `best_system_cells.py`, one after another, in clean trees. The commit recorded in a cell's JSON is HEAD when its rows were written: `6874747` for b128 and `58a7db8` for the rest. Between the two only the records and the scripts under `experiments/traced_search_train/` changed, and no cell imports them. BEST's own row is `world-dev-split-20261206/best-dev.json`.

| cell | solved /258 | gained | lost | net | ≤20 ops (43) | 21–100 (54) | >100 (161) |
|---|---|---|---|---|---|---|---|
| BEST (b64, d48, 1m) | 11 | | | | 9 | 2 | 0 |
| b128 | 11 | 1 | 1 | 0 | 8 | 3 | 0 |
| **b256** | **14** | 3 | 0 | **+3** | 11 | 3 | 0 |
| d96 | 11 | 0 | 0 | 0 | 9 | 2 | 0 |
| d192 (600 s cap per task) | 11 | 0 | 0 | 0 | 9 | 2 | 0 |
| 2m-s0-e3 | 11 | 2 | 2 | 0 | 8 | 3 | 0 |
| 10m-s0-e3 | 10 | 0 | 1 | −1 | 8 | 2 | 0 |

- **b256 meets the bar exactly.** It gains `mbpp-35`, `mbpp-66` and `mbpp-171`, all from search, and loses nothing. The prediction (width moves by at most +2) misses by one task. The search is deterministic for a fixed checkpoint, so this is not seed noise. But +3 is also the size of the seeds' own task-level disagreement (one or two each way). b128 gains `mbpp-66` and loses `mbpp-664`. b256 costs 3.8× BEST's executions (364M against about 95M).
- **As registered, b256 moving puts b512 in**, at about 9× BEST's cost. It runs in its own directory (`ladders/world-dev/search-b512/`).
- **Depth and size are flat**, as predicted. d96 and d192 solve exactly BEST's 11.
- **Integer growth hangs the wider and deeper searches.** The first d192 and b512 runs each sat over 30 minutes at full CPU on one task. The slowest task either had finished took 98 s. d192 stuck on `mbpp-447` (`[ dup sq mul ] map`), b512 on `mbpp-170` (sum of a list between two indices). Fuel and the 12 GB cap do not bound integer size (stack-machine-quotation-growth (#172)). Which op grew on `mbpp-170` is not identified. Both were stopped and parked as not results (`ladders/world-dev/stopped-hang/`). Both were rerun from the start with a 600 s wall-clock cap per task (`best_system_cells.py --seconds-cap`, recorded in the JSON). d192's rerun stopped `mbpp-447` at 627 s. b512's rerun sat on `mbpp-170` for 9,411 s, because the cap is checked between ops and one op ran for hours. Both tasks count as unsolved in the table; BEST does not solve either. A second b512 run without `mbpp-234` was started on a misread task index and stopped. It is not a result.

Read with `experiments/traced_search_train/ladders.py`. Cell rows: `ladders/world-dev/{search,size-2m,size-10m}/timing/*.json`.

## Code and evidence

Run output: `checkpoints/traced-search-train-20261207/ladders/` in the main checkout.
