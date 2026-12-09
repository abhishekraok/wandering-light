# Do the settled search and policy ladders stay flat on graded dev sets?

**World-v3 dev, December 8: beam width is not flat. Beams 64, 128, 256, 512 and 1024 solve 11, 11, 14, 17 and 19 of 258.** b512 is net +6 over BEST, at 7.6× its executions. b1024 is net +8 over BEST at 15× its executions, but only +2 over b512, under the registered bar of 3, so width flattens past b512. Both depths and both larger policies stay within one task of BEST. The prediction (all flat) missed on width. **Traced dev, December 8: b512 solves 124 of 600 (20.7%) against BEST's 89, net +35, at 7.2× BEST's executions.** It moves, well past the bar of 10 and the prediction of +8 to +18. Expert iteration's round one gets 18.8% at 1× ([traced-search-then-train](traced-search-then-train.md)). The other traced cells were dropped (owner, December 8): the open question is accuracy at fixed compute, which width cannot answer.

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

Each cell ran under `best_system_cells.py` in a clean tree. The commit in a cell's JSON is HEAD at launch: `6874747` for b128, `24de47b` for d96, `58a7db8` for b256 and both sizes, and `d1d597e` for the capped d192 and b512. Code the cells import is identical across the first three. `d1d597e` adds only the optional per-task cap (`--seconds-cap`, recorded as `seconds_cap: 600`). BEST's own row is `world-dev-split-20261206/best-dev.json`.

| cell | solved /258 | gained | lost | net | ≤20 ops (43) | 21–100 (54) | >100 (161) |
|---|---|---|---|---|---|---|---|
| BEST (b64, d48, 1m) | 11 | | | | 9 | 2 | 0 |
| b128 | 11 | 1 | 1 | 0 | 8 | 3 | 0 |
| **b256** | **14** | 3 | 0 | **+3** | 11 | 3 | 0 |
| **b512** (600 s cap per task) | **17** | 7 | 1 | **+6** | 14 | 3 | 0 |
| **b1024** (600 s cap; 257 tasks, `mbpp-170` not run) | **19** | 9 | 1 | **+8** | 16 | 3 | 0 |
| d96 | 11 | 0 | 0 | 0 | 9 | 2 | 0 |
| d192 (600 s cap per task) | 11 | 0 | 0 | 0 | 9 | 2 | 0 |
| 2m-s0-e3 | 11 | 2 | 2 | 0 | 8 | 3 | 0 |
| 10m-s0-e3 | 10 | 0 | 1 | −1 | 8 | 2 | 0 |

- **b256 meets the bar exactly.** It gains `mbpp-35`, `mbpp-66` and `mbpp-171`, all from search, and loses nothing. The prediction (width moves by at most +2) misses by one task. The search is deterministic for a fixed checkpoint, so this is not seed noise. But +3 is also the size of the seeds' own task-level disagreement (one or two each way). b128 gains `mbpp-66` and loses `mbpp-664`. b256 costs 3.9× BEST's executions (364M against 93M).
- **b512 moves by +6, as registered once b256 moved.** It keeps b256's three gains and adds `mbpp-205` (invert each element), `mbpp-234` (volume of a cube), `mbpp-697` (count even elements) and `mbpp-710` (first and last element). It loses `mbpp-664`, which b128 and both larger policies also lose. All gains come from search. Re-grading each gained program with `stack_pbe_eval.grade` passes every held-out example. Six of the seven are at 20 witness ops or fewer, `mbpp-66` (23 ops) is the seventh, and the >100 band gains none. Memorised fits are 5 at BEST, 7 at b128, 6 at b256 and 7 at b512. Cost: 7.6× BEST's executions (711M against 93M). Wall clock is 6,597 s of task time against BEST's 641 s, leaving out 9,411 s spent on `mbpp-170` (below).
- **What this changes.** Width was settled flat on 44 eval tasks where BEST solves 1. On v4 it was a gain at 6–7× the cost (#101). On world-v3 dev it climbs at every doubling from b128, by about 3 tasks per doubling at twice the cost each time. This reopens width for world tasks. Whether it is the best use of that compute (a wider beam against, say, restarts or a bigger policy at the same executions) is a separate question this record does not answer.
- **Depth and size are flat**, as predicted. d96 and d192 solve exactly BEST's 11.
- **Integer growth hangs the wider and deeper searches.** The first d192 and b512 runs each sat over 30 minutes at full CPU on one task. The slowest task either had finished took 98 s. d192 stuck on `mbpp-447` (`[ dup sq mul ] map`), b512 on `mbpp-170` (sum of a list between two indices). Fuel and the 12 GB cap do not bound integer size (stack-machine-quotation-growth (#172)). Which op grew on `mbpp-170` is not identified. Both were stopped and parked as not results (`ladders/world-dev/stopped-hang/`). Both were rerun from the start with a 600 s wall-clock cap per task (`best_system_cells.py --seconds-cap`, recorded in the JSON). d192's rerun stopped `mbpp-447` at 627 s. b512's rerun sat on `mbpp-170` for 9,411 s, because the cap is checked between ops and one op ran for hours. Both tasks count as unsolved in the table; BEST does not solve either. A second b512 run without `mbpp-234` was started on a misread task index and stopped. It is not a result.

Read with `experiments/traced_search_train/ladders.py`. Cell rows: `ladders/world-dev/{search,search-d192-cap600,search-b512-cap600,search-b1024-merged,size-2m,size-10m}/timing/*.json`, summed in `ladders/world-dev/ladders-world-dev.json` and drawn in `ladders-world-dev.png`.

## Registration: b1024 on world-v3 dev (December 8, before running)

**Why.** Width climbs at every doubling measured. One more doubling shows whether it saturates before cost rules it out.

**Cell.** `best_system_cells.py run --cells b1024` (a new entry, `beam_width=1024`, otherwise BEST). Run on the 258 world-v3 dev tasks with a 600 s wall-clock cap per task, one process, under the 12 GB cap. It goes in `ladders/world-dev/search-b1024-cap600/`, read with `ladders.py` against BEST and b512. The first launch was stopped after 45 tasks and restarted at `4a69ba3`, which writes each task's ungraded row as it finishes (`timing/b1024.rows.jsonl`). The run sits inside a 12 h outer timeout, and a long single op could otherwise cost every row (`stopped-restart/`).

**Reading.** b1024 moves past b512 when its net gain over b512, task by task, is at least 3. Otherwise width has flattened by b512.

**Prediction.** 19 to 21 solved: net +2 to +4 over b512, so at the bar or just under it. Gains stay at 20 ops or fewer, and the >100 band stays at 0. Executions about 15× BEST. Wall clock 3–5 h of task time, plus any task that stalls inside one op the way `mbpp-170` did at b512.

## Result: b1024 on world-v3 dev (December 8)

**b1024 solves 19 of the 257 tasks it ran: net +2 over b512, under the bar of 3, so on those tasks width has flattened by b512 as registered.** The prediction (19 to 21, net +2 to +4) holds at its low end.
- **Gains over b512:** `codearc-139` from search and `mbpp-447` from the in-run library. No losses.
- **Over BEST:** net +8 (9 gained, 1 lost, `mbpp-664`). Every gain is at 20 ops or fewer except one in 21–100; the >100 band stays at 0.
- **Cost:** 1.40 billion executions, 15.0× BEST's (b512: 7.6×). Mbpp-170 is not counted.
- **Not run: `mbpp-170`, task 240.** One op on it ran past the 600 s cap, which is checked only between ops, as it did at b512 (9,411 s, unsolved there). The run was stopped at 14:43 PT with its first 239 rows kept (`search-b1024-cap600/timing/b1024.rows.jsonl`, graded afterwards). The last 18 tasks ran separately (`search-b1024-tail/`, `run-b1024-tail.sh`), with a library that started empty; b512 solved its two tail tasks by search. `merge-b1024.py` joins the two into `search-b1024-merged/timing/b1024.json`. No cell solves mbpp-170, and b512 spent 9,411 s on it without a fit. Had b1024 solved it, its net over b512 would be +3, exactly at the bar. So "flattened by b512" holds only on the 257 tasks that ran.

## Registration: traced dev cells (December 8, before running)

**Carve.** Final carve dev (`payloads-final-carve/`, 600 tasks, `tasks_sha256` `519cb0e9…`). BEST's reference row is `traced-values-20261207/best-dev.json`, 89/600. The floor R is the range of [traced-search-then-train](traced-search-then-train.md)'s retrained control over its three seeds on this dev split.

**Cells**, each one setting away from BEST, under `best_system_cells.py` with a 600 s cap per task:
- b128, b256 and b512 (b512 joins because width moved on world-v3 dev);
- d96 and d192;
- 2m-s0-e3 and 10m-s0-e3;
- world data: `world-arm-20260922/policies/1m-s0-e3`, the September 1m recipe trained on v4 plus all of world-v3 train, at b64. Caveat: that arm saw the world-v3 dev half, and the final carve keeps traced dev tasks that match world-v3 dev values. Some of any gain may come from that overlap. Matching tasks are reported apart.

**Reading** as above: a rung moves at a net of at least max(R, 6) over BEST, with each step band reported.

**Prediction**, updated after world-v3 dev and before any traced dev cell. Width moves here too: b256 by +4 to +10 and b512 by +8 to +18, mostly in bands 2–4-5. Depth, size and world data stay flat, within ±5. This supersedes the earlier all-flat prediction for the width cells only.

**Deferred (December 8, 17:07 PT).** Lane B's traced dev cells (b256, the world arm `1m-s0-e3`, d192 and b128) were stopped at the owner's word to free CPU for a Codex auto-research session. b256 had searched 197 of 600 tasks; its ungraded rows are parked in `ladders/traced-dev/stopped-for-codex/`, which is not a result. Lane A (b512, 2m, 10m, d96) continues. Lane B reruns once the CPU is free.

**Dropped (December 8, 18:44 PT).** The owner asked whether the ladder lanes were still needed ("IIUC it is a bunch of hyper parameter sweep") and agreed to stop after b512. The open question is now accuracy at fixed compute: a wider beam spends more by construction, and model size belongs to the Codex auto-research session, whose prompt lets it choose the model. Lane A's 2m, 10m and d96 cells never started. Lane B (b256, the world arm, d192, b128) is not rerun, for the same reasons.

## Result: b512 on traced dev (December 8)

| cell | solved | gain | loss | net | 0-1 | 2 | 3 | 4-5 | 6-8 | 9+ | executions | wall clock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BEST | 89 | | | | 39 | 25 | 12 | 8 | 4 | 1 | 188M | 1,911 s |
| **b512** | **124** | 40 | 5 | **+35** | 50 (+11) | 38 (+13) | 17 (+5) | 12 (+4) | 6 (+2) | 1 (+0) | 1,360M (7.2×) | 15,144 s (7.9×) |

- **Width moves on traced dev, by more than predicted.** +35 against a bar of max(R, 6) = 10, and above the registered +8 to +18. As on world-v3 dev, the gains are in the short bands: 0-1, 2 and 3 take 29 of the 35. The 9+ band gains nothing.
- **The gains are search, not recall.** 37 of the 40 gained tasks come from search and 3 from the in-run library. Shown-example fits that fail held-out rise from 28 to 36.
- **Against training.** Round one of expert iteration solves 109/118/111 at 0.97–1.01× BEST's executions (mean 18.8%); b512 solves 20.7% at 7.2×. Training buys about two thirds of what the 8× wider beam buys, at no extra search. The two are not exclusive: the round-one policy at b512 was not run.
- **Cost caveat.** Wall clock ran on a contended CPU, alongside round two's search, so 7.9× overstates it; executions (7.2×) are the cleaner ratio. The 600 s per-task cap never bound: the slowest task took 86 s.
- **Not a clean exit.** After the 600th task, `best_system_cells.py` failed while adding a length bucket to each row, because traced tasks have no witness length. `solve_file` had already written every row to `timing/b512.json` (commit `4d8320b`, clean); only the cell's own metadata block is missing. Fixed for later runs.

Figure: `ladders/traced-dev/width-vs-training.png` (`width-vs-training.py` beside it); the ladder table is `ladders-traced-dev.json` and `.png`, from `ladders.py`.

## Code and evidence

Run output: `checkpoints/traced-search-train-20261207/ladders/` in the main checkout.
