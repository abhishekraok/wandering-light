# Macros as actions on world-v3: coverage moves from 0-1 to 3-4 of 44, and one macro choice costs the beam's whole budget (macro-action-space #162)

![Tasks solved and accumulated deficit, per seed](figure.png)

**Registered reading: MOVES.** The bar, fixed [before training](https://github.com/abhishekraok/wandering-light/issues/162#issuecomment-7452329047), was 4 or more of 44 solved in at least two of three seeds. The macro arm solves **4, 3 and 4**; the 28-op baseline through the same loop solves 1, 1 and 0.

Seed 0's cell is 43 tasks: its search on `codearc-26` never returns from one action (below), so that task is recorded as not run and counted neither way. Its 4 clears the bar without it.

| arm | seed | solved | memorised | witness length | deficit per step | accumulated | within ln 64 | top-1 | summed task s | wall s | workers | stack applications | fuel charged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 ops, epoch 3 | 0 | 1 of 44 | 0 | 149.5 | 0.776 | 124.6 | 2/44 | 0.71 | 290 | 88 | 4 | 19,168,990 | 20,218,363 |
| 28 ops, epoch 3 | 1 | 1 of 44 | 0 | 149.5 | 0.735 | 118.3 | 0/44 | 0.70 | 295 | 89 | 4 | 18,359,943 | 19,253,564 |
| 28 ops, epoch 3 | 2 | 0 of 44 | 0 | 149.5 | 0.657 | 106.6 | 0/44 | 0.71 | 312 | 94 | 4 | 18,581,319 | 19,716,141 |
| 161 actions, epoch 5 | 0 | 4 of 43 | 3 | 28.5 | 2.077 | 56.2 | 2/44 | 0.37 | 10,161 | 1,805 | 6 | 86,643,141 | 5,289,350,577 |
| 161 actions, epoch 5 | 1 | 3 of 44 | 3 | 28.5 | 2.381 | 56.1 | 0/44 | 0.35 | 21,470 | 4,441 | 5 | 96,052,038 | 5,638,230,773 |
| 161 actions, epoch 5 | 2 | 4 of 44 | 3 | 28.5 | 2.184 | 59.5 | 1/44 | 0.34 | 16,350 | 3,511 | 5 | 90,608,900 | 5,431,601,913 |

Deficit is the nats by which the policy ranks the witness's action below its top legal choice, summed along the witness; the beam (width 64) can absorb `ln 64 = 4.16`. Summed task seconds add each task's own search time across worker processes. Stack applications count an action applied to one example's stack without refusal, a macro counting once; fuel charged is the base ops those applications ran. Work done before a refusal or a fuel cap is in neither.

## What was run

`experiments/macro_arm.py`, run dir `checkpoints/macro-arm-20261205`, commit `c41d7a1` (seed 0's search: `01dbb59`). The world arm's recipe (clear-world-v3 (#161): 1m, LR 1.25e-4, batch 256, six epochs, seeds 0-2, v4 + full world-v3 train) with one change: the policy's actions are the 28 ops **plus the 133 authoring macros**. World-v3 witnesses are used as authored; v4's are re-tokenised, longest expansion first. A macro chosen under an open mark writes its expansion into the body and at top level runs it, so no state holds a macro name and run-body-ops-table (#149) was not needed. Search is `BEST`'s beam (64 x 48) over 161 actions, a found program is expanded to base ops and graded on held-out examples. Compared at matched updates: macro epoch 5 (4,590) against baseline epoch 3 (5,031).

## What it shows

- **Coverage moves, by three tasks.** The baseline's one solve, `mbpp-672`, takes 24 ops; the macro arm finds it as `max2 max2`. It adds `codearc-147` (`decimal-digits head`, 2 actions that write out to 101 ops) and `mbpp-221` (12 actions) in all three seeds, and `mbpp-436` (6 actions) in seeds 0 and 2. Every solve is 12 actions or fewer, and nothing longer was found.
- **The budget law still binds.** Witnesses shrink from a median 149.5 to 28.5 actions and the accumulated deficit halves, 107-125 to 56-59 nats, because the per-step deficit triples, 0.66-0.78 to 2.08-2.38. That is still 13.5-14.3x over `ln 64`. Registered prediction: 1.0-2.0 nats per step, about 43 accumulated, 2-4 solved; the deficit came in worse than predicted and coverage at the top of the range.
- **One macro choice costs about the whole budget** (not registered; seeds 0 and 1, `steps.md`). Macro steps are 24% of witness steps and 43% of the nats: 4.0-4.25 nats each, the policy's top choice 2-4% of the time, against 1.65-1.75 nats and 43-44% for base-op steps.
- **More examples per macro help slowly.** A macro in under 5 fit tasks costs 7.8-8.0 nats, in 5-19 tasks 4.9-5.6, in 20-79 tasks 4.2, in 80 or more 3.7-3.9. That is the number that bears on trace-library-data (#204): more usage data of this kind would not bring a named choice near 1 nat.
- **The authored witness undercounts what search can find.** Seed 1 has no witness within budget and solves 3: `codearc-147`'s witness is 12 actions and the program found is 2.
- **It is expensive.** The macro search is charged **262-293x the fuel** (5.3-5.6 billion base-op steps a cell against about 20 million) for 4.5-5.2x the stack applications. Summed task time is 35x the baseline's for seed 0, the one cell run on an otherwise idle machine, and 52-73x for the two run under contention, where waiting for a core is in the number.
- **One search does not terminate, and fuel is why.** Seed 0's beam on `codearc-26` reaches `range [ sq swap sq add ] 0 swap fold` at depth 9. The fold squares its accumulator each iteration, so the integer doubles in size per step: 837 fuel builds an 85-million-bit result in 30 s at n = 28, and the task's next input is 45. This is stack-machine-quotation-growth (#172) through integer size; the state cap counts it as one atom and a deadline is only checked between actions. Reproduction on [the issue](https://github.com/abhishekraok/wandering-light/issues/172#issuecomment-7454433806).

## Caveats

- 44 tasks, and the difference is the same three or four tasks in every seed.
- The macro search refuses a top-level macro application over 5,000 fuel per stack (set on train witnesses; 518 of 522 still replay). No eval witness is refused. The baseline has no such cap.
- Clock is approximate: 5 or 6 worker processes per cell, cells overlapping. Seed 2's first run was stopped at 6 tasks when the machine ran low on memory and rerun whole.
- Seed 0's first run was stopped after two hours inside the action above, before it wrote anything; the cell here is a rerun with `--skip codearc-26` at `01dbb59`. It matches the first run's log on all 32 tasks that had reported, and a separate rerun of the other 11 program for program. Leaving the task out was decided after seeing it hang.
- 6 of 44 eval witnesses and 18 of the 473 world-v3 fit witnesses contain a written-out span equal to a macro body (32 and 94 tokens), where v4's rows label the macro. Their deficit is slightly inflated.
- The macro library was written alongside the whole corpus, eval included. Every macro an eval witness uses appears in at least one fit task.
- The beam gives each top-level macro its own fuel and the grader charges the whole program against one limit: one fitting program (seed 2, `mbpp-203`) was illegal when graded and counts as unsolved.
- Validation cross-entropy is not comparable across the two action spaces and selected nothing.
- The six search cells' `provenance` block lists only the v4 manifest, and the deficit cells have none: those stages did not set the corpus state before recording it. The tasks are world-v3's eval split; `summary.json` gives each search cell's digest, read from the manifest at the cell's recorded commit (all six ran on a clean tree), and marks the deficit cells' unknown; the driver records both in new cells.
- The driver (380 lines) is larger than the module it drives (266) and repeats the world arm's training loop with W&B logging added; folding the two together would change `experiments/world_arm.py` and was left for a second macro arm, if there is one.
- An independent read of the branch (a second Claude session) replayed all 8,800 v4 and 566 world-v3 witnesses in macro form against base ops with no mismatch.

`analyse.py` rebuilds the table, `steps.md` and the figure from the run directory; `step_breakdown.py` writes the per-step rows.
