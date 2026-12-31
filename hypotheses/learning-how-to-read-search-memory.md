# Can a learner recognize a useful past problem?

## Before learning which differences between requests matter

The [earlier memory](traced-episodic-memory.md#memory-compared-with-the-global-fit)
looked for similar requests using a fixed distance
or the global learner's predictions. Instead,
hide each successful program in turn and learn
a distance that makes the others good teachers of
its operations. [Neighbourhood components analysis](https://papers.nips.cc/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf)
learns a metric for stochastic neighbor selection.
Here each solution predicts a distribution over
operations, and different solutions to different
problems can agree on individual steps.

* Use the current 100k practice and 96 inventions.
  Store standardized request features and relative
  operation counts in compressed verified programs,
  omitting input reads. Skip rows with no operations.
  Consider the nearest 64 other keys by squared
  Euclidean distance, breaking ties in archive
  order. Within this list retrieve proportionally
  to the exponential of negative weighted squared
  distance. Fit nonnegative weights on coordinates
  by minimizing leave-one-request-out operation log
  loss, giving half the probability to the usual
  smoothed marginal. The marginal, representation
  and vocabulary still use all practice requests.
* Initialize every coefficient at 0.05 and use
  penalty 8 on squared departures, with a factor
  of one half. Try 40 projected Adam updates at
  0.025. Compare fitting a single common weight,
  permuting fitted weights, and independently
  shuffling teacher programs after fitting. Hold
  everything else fixed. Check gradients by
  finite differences and use direct distances
  to check batched calculations.
* Mix the retrieved distribution with the PCG
  conditional prediction before rounding, first
  at 25% and also at 50%. Compare the original
  PCG model, common and shuffled weights at
  both strengths, and shuffled teachers at 25%.
  Also estimate what happens without PCG by
  averaging retrieval with the marginal. Use
  the same stopping model for everyone. No
  stored training grade or source ID at query time.
* Predict operation log loss and rounded prices
  on independently solved practice requests from
  excluded training sources using each training
  vocabulary. Separately run the combined search
  with compiled loops on training tune at 10k
  and 175k. Freeze before regrading. Check the
  original answers and work, early stopping and
  all grades. Report solve rates, 4+, wrong,
  search work, timing and cost to learn.
* Expect the 25% mix to improve both loss and
  solves. Try live searches on excluded sources
  for a 1% reduction in loss with no more than
  0.35 points lost on average on tune, or a
  mean gain of 0.50 points with better 4+ and
  no loss at 175k. Compare to the common weight
  and shuffled weights on the qualifying metric
  for attribution. Carry a simpler successful
  control too. Require positive lower bound by
  generating program after paying practice, fit
  and deployment at covered cost before dev.
  Seed 0. No locked test. Evidence prefix
  `d28uh` under `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Better predictions fail to identify the best search

![Forecasting excluded practice and solving on training tune](../reports/learning-value-20261221/learning-a-search-distance.png)

**Keep the conditional solver for now.**
Retrieving 25% of the probability mass using
a learned distance reduced operation loss by
0.60% [0.16%, 1.06%] on excluded training
sources, below the 1% target. On training
tune it gained 0.34 points at 10k but lost
0.34 at 175k. The surprise is that the learner
using the marginal instead of the conditional
model passed the solve screen.

| Prediction | Loss change | 10k solve | 10k 4+ | 175k solve | 175k 4+ | 175k wrong |
|---|---:|---:|---:|---:|---:|---:|
| Conditional | — | 73.20% | 61.06% | 77.32% | 69.03% | 17.87% |
| 25% retrieval | −0.60% | 73.54% | 64.60% | 76.98% | 68.14% | 18.90% |
| Common weight | +0.20% | 72.51% | 61.95% | 76.98% | 68.14% | 18.21% |
| Shuffled weights | +0.83% | 72.16% | 61.95% | 77.32% | 69.03% | 17.87% |
| Shuffled teachers | +4.22% | 71.13% | 54.87% | 77.32% | 69.03% | 17.87% |
| 50% retrieval | +1.32% | 73.54% | 62.83% | 77.32% | 69.03% | 18.90% |
| Common weight | +2.28% | 71.82% | 59.29% | 76.29% | 67.26% | 19.24% |
| Shuffled weights | +3.93% | 71.82% | 60.18% | 76.98% | 68.14% | 18.56% |
| 50% with marginal | +9.69% | 73.88% | 61.06% | 78.35% | 69.91% | 17.18% |

* The last row gained 1.03 points at 175k
  [−1.35, +3.50] while paying 4.40% more
  attempts and 7.80% more deployment CPU.
  Its corresponding controls without the
  conditional model still need testing. Fitting
  both distance models, including derivative
  checks, cost another 2.58 CPU seconds.
  Timing uses a single order and the models
  include unused controls. The 25% conditional
  mix changed 54.29% of prices, 7.90% of
  submitted answers and used 7.19% more CPU
  at 175k.
* Recovered original prices and training
  paths, checked batched vs individual prices,
  early decisions, work for the unchanged
  solver and independent regrading. The
  teacher shuffle used seed 1 separately from
  weight permutation with seed 0. Registration
  `7dc3f9b5`, 2026-12-30 Pacific.

See `d28uh-learn.json`, `d28uh-frozen.json`,
`d28uh-results.json`, `launch/d28uhlayer.py`,
`launch/d28uhentry.py`, `launch/d28uhcell.sh`,
`launch/d28uhgrid.py` and `launch/d28uhscore.py`
in `checkpoints/learning-value-20261221/`.

## Before replacing the conditional model on excluded sources

* Use the same training folds and saved memories
  with the practice source of every scored
  request excluded. Repeat the mixture of equal
  parts learned retrieval and marginal. Compare
  to conditional alone, marginal alone, and
  replacing the learned weights with their
  permutation or a common fitted weight in
  the same mixture. Include the original
  25% conditional mix as a diagnostic.
* Keep 10k and 175k, the same practice,
  vocabulary, stopping model, compiler, joins,
  and additional search methods. Verify prices,
  unchanged decisions and grade every submission
  independently after freezing. Pair by source.
  Include solve, 4+, wrong, and work. Inspect
  executed calls on successes shared with
  the conditional policy.
* Predict the marginal mix at 175k gains
  0.50 points and solves more at 4+. Require
  a positive lower bound and at most 0.25
  points lost at 10k. Also check the same
  rule exchanging limits. Compare to all
  simpler controls before giving credit to
  selection of the metric. Charge practice,
  fitting and deployment against longer
  conditional search on either success.
  Preliminary timings here include unused
  parameters. No dev or locked test. Prefix
  `d28ui`, 2026-12-30 Pacific.

## Retrieval loses on excluded program sources

![Solve rates and execution costs for held-out sources](../reports/learning-value-20261221/retrieval-on-excluded-sources.png)

**Keep the conditional model.** The marginal
and retrieval mixture that gained 1.03 points
at 175k on training tune lost 1.02 [−2.06, 0.00]
on excluded training sources. At 10k it lost
1.70 [−2.80, −0.63]. The 25% mix with the
conditional model tied at 175k [−0.56, +0.57]
but lost 0.85 points on longer problems.

| Model | 10k solve | 10k 4+ | 175k solve | 175k 4+ | 175k wrong | 175k executions |
|---|---:|---:|---:|---:|---:|---:|
| Conditional | 73.16% | 56.32% | 77.20% | 64.61% | 18.27% | 100.00% |
| Marginal and retrieval | 71.46% | 53.23% | 76.18% | 62.22% | 18.46% | 111.12% |
| Common weight | 71.94% | 53.23% | 76.13% | 62.08% | 18.46% | 111.08% |
| Shuffled weights | 71.55% | 53.79% | 76.28% | 62.64% | 18.51% | 116.52% |
| Marginal alone | 68.92% | 46.77% | 76.04% | 61.24% | 18.31% | 130.46% |
| Conditional and 25% retrieval | 72.82% | 55.48% | 77.20% | 63.76% | 18.27% | 98.28% |

* With the marginal the learned distance saved
  work against the marginal alone. At 10k the
  gain over the marginal alone was 2.53 points
  [1.33, 3.76]. A common weight sufficed.
  On shared successes at 175k the mix used
  20.46% more calls than the conditional model.
  Overall deployment CPU rose 11.65% and elapsed
  rose 11.27% before charging for practice
  or fitting. Single order. No full-cost test.
* Verified saved keys and counts, served
  prices, disjoint sources, early stopping
  and all grades. Loading the memory and
  disabling retrieval reproduced all ordinary
  decisions and work. No dev. Registration
  `05a25e67`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28ui-frozen.json`, `d28ui-results.json`,
`launch/d28uilayer.py`, `launch/d28uientry.py`,
`launch/d28uicell.sh`, `launch/d28uigrid.py`
and `launch/d28uiscore.py`.

## Before replacing the archive with questions about the inputs

A distance gives every request its own weighted
set of past solutions. Can the learner ask just
a few questions, store the advice per group and
then forget the examples? Test a version of
[Breiman's random forests](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)
with counts from the search. A step can be a good
guess for one group, or belong to a particular
program that will never come up again.

* Use the same programs, features, priors and
  folds. For each node draw 16 standardized
  coordinates without replacement. For each,
  choose a threshold between a random pair
  of different observed values and split
  when both sides have at least four programs.
  Use up to seven splits down any path. Train
  32 trees without resampling rows. At the root
  use the smoothed marginal. At each child add
  the observed action counts to 32 units of the
  parent's distribution and renormalize. Average
  the resulting leaf probabilities at query time.
* Choose the split that best predicts the actions
  of each program from **the others** on its side.
  Score the sum of log probabilities of occurrences,
  removing that whole program from the local
  counts and total, keeping the parent prior
  fixed. Use the best admissible split. The
  prior includes the removed program and the
  splits themselves see the same targets.
  Compare including the program, the first
  admissible random split, and choosing with
  counts shuffled between requests then counting
  the real actions in each group.
* Start with the pure forest and a 50% mixture
  with the conditional predictor. Compare the
  pure controls and 50% of the strongest simpler
  procedure by excluded operation loss. Include
  a single tree and the conditional predictor.
  Check the deleted-program scores directly,
  training counts, and predictions against
  a traversal without original keys. Report
  fit CPU, storage and work as well as prediction.
* Test the same compiled solver on training tune
  at 10k and 175k, then regrade independently.
  Take a rule to excluded-source search for
  1% lower held log loss with no more than
  0.35 points lost on average or a mean gain
  of 0.50 points with better 4+ and no more
  than 0.35 points lost at 175k. Expect removal
  to help the pure forest. Compare to keeping
  self counts and random splits before giving
  it credit. Charge for all learning and checking
  before any dev comparison. No locked test.
  Seed 0. Prefix `d28uj`, 2026-12-30 Pacific.

## A more expensive summary misses the average target

![Learning a tree of search experience](../reports/learning-value-20261221/advice-through-tree-splits.png)

**Keep the linear predictor.** Removing the current
program from the counts when scoring splits
reached 78.01% at 175k, up 0.69 points
[−1.81, +3.16], and lost 0.34 points at 10k.
The change averaged +0.17 points. Even using
all targets for each split and mixing with the
conditional predictor gained just 0.34 points
on average with unchanged 4+ solves.

| Rule | Held loss change | 10k solve | 175k solve | 4+ | Wrong | Executions |
|---|---:|---:|---:|---:|---:|---:|
| Conditional | — | 73.20% | 77.32% | 69.03% | 17.87% | 100.00% |
| Remove each program | +11.23% | 72.85% | 78.01% | 70.80% | 17.18% | 96.78% |
| Include it | +11.55% | 72.51% | 76.98% | 67.26% | 17.87% | 98.87% |
| Random | +18.80% | 69.42% | 75.60% | 65.49% | 19.24% | 106.20% |
| Shuffle for splits | +27.80% | 70.79% | 74.57% | 61.95% | 19.59% | 115.87% |
| Remove and mix | +0.67% | 72.85% | 76.98% | 68.14% | 18.56% | 100.01% |
| Include and mix | +0.92% | 73.54% | 77.66% | 69.03% | 17.53% | 99.29% |
| Single tree | +47.93% | 69.42% | 73.20% | 61.95% | 20.27% | 122.20% |

* Held loss uses the corresponding excluded
  practice sources. The remaining columns use
  training tune. The last three use 175k. At
  that limit the primary rule needed 6.62%
  more attempts but 3.22% fewer actual calls.
  Single deployment timings were 4.28% lower
  CPU and 4.84% lower elapsed. Its additional
  fit took 1.95 CPU seconds before independent
  checks.
* The forest stores no practice keys at query
  time. Compressed prediction parameters with
  dense leaf distributions still took 1,075.83%
  of the conditional predictor's space. The
  first tree alone took 28.68%. These sizes
  omit the common vocabulary and stopping
  model. Timed files included unused conditional
  weights. Verified split scores and counts,
  independent traversal, ordinary solver
  decisions, stopping and regrading.
  No further comparisons. Registration
  `86134cb7`, 2026-12-30 Pacific.

See `d28uj-learn.json`, `d28uj-frozen.json`,
`d28uj-results.json` and `launch/d28ujlaunch.py`,
`launch/d28ujfit.py`, `launch/d28ujgrid.py`,
`launch/d28ujlayer.py`, `launch/d28ujentry.py`,
`launch/d28ujcell.sh` and `launch/d28ujscore.py`
under `checkpoints/learning-value-20261221/`.
