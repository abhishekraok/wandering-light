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
