# Can shallow search pay for learning in a single batch?

## Before running, 2026-12-20 Pacific

[Charging training to a single pass](traced-fragment-search.md#when-training-counts-against-the-budget)
removed the gain even for the 1,024-attempt teacher. Two changes could
reverse this. First, mine just long enough for cheap solutions and use
the matches on shown examples directly as noisy training trajectories.
Second, let training and evaluation share a compiled solver in one
process. Keep the per-problem policy, no library induction. This tests
whether simple questions teach transferable search preferences, related
to the bootstrap training of [Levin tree search with context models](https://arxiv.org/abs/2305.16945).

Use [delayed execution](traced-open-search.md#delaying-execution-on-traced-dev)
for everyone, including the learner's fixed-price mining searches.
Use lifted words and the 10% join reservation. Take only non-tuning
training groups. Try 128 and 512 attempts on a deterministic 25% or
100% of the mining groups. Include 2,048 on the subset. Fit the
same task-conditional log-linear word model using a short NumPy
optimization to avoid another runtime on startup. Try regularization
4 and 16, with 16 as default. Compare to using the hidden training
grader to filter matches, to marginal word counts and to fixed prices.
A model sees only its training split before being frozen. Even weak
labels come from training alone. A graded result always uses hidden
checks. No grade or earlier evaluation problem may update the solver.

Use 10k attempts and 20 ms with a 50k ceiling on tune. Count the full
process from startup through solver compilation, mining, fitting,
checkpoint serialization, solving and grading. Separately record
training time and call times. Pin all cells to the same cores, use
separate fresh processes and a strict 12 GB job limit. No cached
teacher, no previous models. Give the fixed-price solver 15k, 20k,
25k and 30k if needed, and 30, 40 or 60 ms if needed. Use the first
larger budget covering median CPU **and** elapsed time. Repeat
finalists in alternating order to check cost noise. Extend the
control ladder if necessary and report changes of ranking.
A second comparison based on CPU alone can diagnose startup overhead.

I predict that a small cheap teacher captures much of the short-budget
gain and can beat a cold control by 2 percentage points even after
the control spends the cost of learning. Require a positive gain on
tune at equal or lower full cost and a positive 4+ step change at
one matched comparison before dev. Prefer the least training compute
within 1 point of the best gain. Check held-out training groups and
a policy fitted on KodCode only. Measure 4+ steps and generalization
beyond whole-program replay where possible. Freeze the recipe and
control ladder before dev. Use paired source intervals on ordinary
solve rates, and reserve the locked test. Evidence under
`checkpoints/traced-open-20261220/` with code in `launch/` for pilots.

## Shallow training on tune

None of the first recipes wins on CPU after training. The best
10k point estimate from the unverified 128-attempt teacher is
62.89% with 10.11 s of total CPU. The fixed policy at 15k uses
9.20 s for 62.89% and 20k takes 10.28 s for 63.92%. At 20 ms,
128-attempt training reaches 61.51%, costing 9.03 CPU s against
63.23% with 9.08 s at 40 ms fixed. Verifying the 512-attempt labels
improves the 20 ms score from 61.86% to 63.92% but raises CPU
from 11.20 s to 16.67 s. The smaller regularizer does worse.
See `launch/{boot.py,bootstrap-pilot.sh}`, `bp-*.json`,
`bp-*.time`, `bp-*.npz` and `bp-*.mined.jsonl`.

**Clock caveat.** Whole-process elapsed time reported by GNU time
occasionally runs below the sum of sequential intervals measured
with the monotonic clock. For example, the 128-attempt 10k run
above reports 2.75 s elapsed but compilation, learning and the
evaluation loop alone sum to 3.95 s. Treat single-run whole-job
elapsed comparisons here and in the earlier records with caution.
The solve clocks, deadlines, CPU, attempt and grading checks use
independent measurements. For prospective cold comparisons also
wrap each command in monotonic time outside the fresh process.

## Checking the data before fitting

Use extra **training** pairs to avoid fitting easy shortcuts.
Search on the shown pairs and a spread of additional training
examples up to the native input limit. Still compute each training
feature vector on the shown pairs only. This trades a cheap
screen for the cost of full filtering. Compare ordinary weak
and extra-pair teachers. Try using the original unlifted teacher
vocabulary (lifted words keep fixed prices at inference), a
regularizer of 32 and interpolation toward the fixed costs.
Test whether refitting a small library of abstractions from
these programs pays for its induction time. Include marginal
prices. Do not expose any hidden evaluation data to the solver.

Screen on tune with 128 or 512 attempts on all mining groups
or 25%, 10k and 20 ms. Also try a 5k cap, a 10 ms deadline
and 25k attempts to vary the fraction of compute devoted to
fitting. Compare fixed on a ladder at 2.5k or 5k increments
to 40k, or deadlines up to 100 ms. Drop uncompetitive variants
before expanding the grid. Use the same end-to-end criteria.
If the training cost is marginal for the smaller tune batch,
also test in matched batches on the held-out training folds,
which are closer in size to dev. These become a separate
confirmation criterion only if the gain is at least 2 points
on pooled ordinary solve rate and positive at 4+ steps once
both costs are covered. Use a common budget per fold. No
training or mining on the evaluation fold.
