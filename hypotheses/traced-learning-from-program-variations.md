# What can changing one operation teach the solver?

## Before generating variations, 2026-12-26 Pacific

Take a program discovered during search. Replace one
operation and run the program again. For example, change
`sum(reverse(xs))` to `head(reverse(xs))`. An observer who
can tell which task belongs to which program has learned
something about those two operations in a common context.
Can learning to tell the difference guide future search?

[DreamCoder](https://arxiv.org/abs/2006.08381) uses programs
generated from a learned language for practice. The choice
of examples can affect both discrimination and transfer
in [synthetic program generation](https://proceedings.mlr.press/v108/clymo20a.html).
Our nearest comparisons are [changing the inputs](traced-practising-on-new-inputs.md)
and [asking about intermediate results](traced-learning-from-discarded-work.md).
Here change one cause in the computation and observe its
effect on the entire task. This signal needs no answer
to a second search and no external grade for the variant.

* Rebuild the verified training paths of the original
  corrected student, including its learned functions.
  Use the original shown inputs, token weights,
  vocabulary and feature scaling. Check reconstruction
  against the saved labels and fitted prices. Generate
  only from the training side of the split. No tune
  or dev programs can enter the learner.
* First require exact replay on the shown examples.
  Visit the operation sites of each path in random
  order. At each, sample uniformly without replacement
  up to eight other operations with the same argument
  signature. Require legal numeric results of the
  same top-level type on every example, variation
  across examples, a changed panel of outputs and
  no identity or duplicate. Keep the first success
  per site and at most four per program. Replay
  independently and record any exceptions.
* Let `s(a,x)` be the logit of operation a on request x.
  After changing a to b obtain request y. Fit the
  **paired** loss, negative log sigmoid of
  `s(a,x) − s(b,x) + s(b,y) − s(a,y)`. Prior terms and
  unchanged parts of the program cancel. This can
  teach a difference even when one operation is
  generally rare.
* Compare with **separate**, averaging the binary
  logistic losses for choosing a over b on x and b
  over a on y. Compare **whole**, using ordinary
  action prediction on each new program including
  its unchanged operations, and **shuffled**,
  permuting the paired changes in request features
  within replacement signature. Hold the original
  feature scaling and priors fixed. Weight events
  equally within each source path and eligible paths
  equally. Use an auxiliary weight of one quarter
  of the original action mass with the original
  objective and regularization unchanged. Start from
  zero weights, use the existing optimization settings
  and check that removing the auxiliary loss recovers
  the baseline. These are linear models with the same
  evaluation cost per prediction.
* First run seed zero against the original policy on
  tune at 10k and 50k. Rotate launches and independently
  regrade. Expect better discrimination of matched
  programs, but the goal is solving new requests.
  Continue a rule if across the two budgets it gains
  at least half a point over stock on average, neither
  loses more than half a point, mean 4+ improves and
  it beats shuffled on average. Report wrong answers,
  solver CPU, job costs and the cost of generating
  and fitting. Use fresh seeds before any transfer.
  Test the paired mechanism against both supervised
  alternatives, even if another method does better.
  Do not claim a fixed-cost gain before charging all
  preparation and extra search for cheaper controls.
  Evidence prefix `play` in `checkpoints/learning-value-20261221/`.
  No dev or locked test.

## Learning whole variations clears the first screen by a small margin

**The primary prediction failed.** Learning which change
caused a difference improves the training check, from
90.64% to 93.70%. On tune the paired loss *reduces* solve
rate by 1.37 points [−2.80, −0.33] at 10k and 1.03
[−2.28, 0.00] at 50k. Giving each new program the
ordinary action loss passes the screen by just 0.02
points on the average gain. It adds 1.03 points
[−0.35, 2.63] at 10k and 0.00 [−1.66, 1.72] at 50k.

| Auxiliary labels | 10k | 4+ | Wrong | 50k | 4+ | Wrong | Fit CPU s | Fit elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 71.48% | 59.29% | 15.81% | 73.88% | 64.60% | 16.15% | 4.10 | 4.29 |
| Paired | 70.10% | 57.52% | 16.49% | 72.85% | 62.83% | 17.18% | 5.57 | 5.80 |
| Separate | 70.45% | 57.52% | 16.84% | 73.54% | 64.60% | 17.18% | 6.85 | 7.10 |
| Shuffled | 70.45% | 58.41% | 16.15% | 74.23% | 65.49% | 16.49% | 5.31 | 5.51 |
| Whole | 72.51% | 61.06% | 15.81% | 73.88% | 64.60% | 16.84% | 6.10 | 6.32 |

* Native replay was available on 99.32% of original
  training paths. No replayed answer disagreed with
  the original. 95.91% of paths supplied a variation.
  Generation cost 4.97 CPU s and 1.77 elapsed s.
  Verified the altered programs by separate replay.
* Whole supervision changed solver CPU by +9.85% and
  −6.43%, deployment CPU by +8.23% and −5.39% and
  elapsed by −0.02% and −1.35%. One draw, no cost
  claim. The unmodified fit matched the earlier
  answers and work. See `launch/{playmoves.py,playprove.py,playlearn.py,playtrial.py}`,
  `vary-play.log`, `play0-verified.json`,
  `play0-results.json` and `audit-play0*.json` in the
  registered directory. 2026-12-26 Pacific.

### Before drawing new variations

Repeat the screen with generation seeds 1 and 2. Include
seed zero, check its arrays and paths again and rotate
the timings. Include **repeat**, giving the same extra
weight to the original program and panel with the same
normalization, and **mismatch**, pairing new programs
with the wrong new requests within groups of the same
signature and event weight. These retain the same
training budget. On all seeds require the original
thresholds together, gains over refit with both fresh
draws on average across limits, and a pooled lead
over repeat and mismatch before going to excluded
sources. Report paired differences with orders
together and charge all preparation before any
efficiency claim. Prefix `playr`.

## Whole variations tie the controls across draws

The first gain did not replicate. Training on whole
new programs tied extra weight on originals and
mismatching the new problems to their programs.
The more selective contrast between substitutions
again lost accuracy. Keep the simpler refit.

| Supervision | Solve at 10k | At 50k | Mean | 4+ mean | Change vs refit in points |
|---|---:|---:|---:|---:|---:|
| Refit | 71.48% | 73.88% | 72.68% | 61.95% | — |
| Whole | 71.71% | 73.88% | 72.79% | 62.09% | +0.11 [−1.06, 1.36] |
| Repeat | 71.48% | 74.11% | 72.79% | 61.80% | +0.11 [−0.70, 1.08] |
| Mismatch | 71.02% | 74.57% | 72.79% | 61.65% | +0.11 [−0.99, 1.17] |
| Paired | 70.68% | 73.31% | 71.99% | 60.77% | −0.69 [−1.28, −0.18] |
| Separate | 70.56% | 73.77% | 72.16% | 61.80% | −0.52 [−1.56, 0.46] |
| Shuffled | 70.56% | 73.77% | 72.16% | 61.50% | −0.52 [−1.69, 0.56] |

Whole changed solves by +0.52, +0.17 and −0.34 points
over draws in order. Its paired differences vs repeat
and mismatch were 0.00 [−1.32, 1.27] and 0.00 [−0.84,
0.83]. Intervals aggregate draws within generating
source. Whole also increased the wrong answer rate
from 15.81% to 16.27% at 10k and 16.15% to 16.61%
at 50k. Median fit cost 6.06 CPU seconds and 6.30
elapsed vs 4.13 and 4.31, plus 4.81 and 1.69 for
generation. No benefit before charging those costs.

Rechecked the original arrays and decisions and
independently verified altered programs and grading.
See `launch/{playplus.py,playrepeat.py,playpool.py}`,
`vary-again.log`, `playr?-results.json`,
`playr-pool.json` and `audit-playr*.json` in the
same directory. 2026-12-26 Pacific.
