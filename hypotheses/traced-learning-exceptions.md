# Can mistakes teach a small condition for using a skill?

## Before learning conditions on a successful call

A solver gives substantial search time to operations
that look useful but never appear in its solution.
Can it learn a reason to hold **one** of them back
while preserving every earlier success with that
operation? A missed operation might also have worked.
Delay the call, keep it available and measure the
cost of being too confident.

[Mitchell's version spaces](https://ijcai.org/proceedings/1977/68)
motivate generalizing just enough to retain earlier
positive uses. [TF-Coder](https://arxiv.org/abs/2003.09040)
uses predicted operations to guide enumeration.
Here a condition is a correction to learned
probabilities. It selects its own input coordinate
and bounds from search, unlike adding the same
[random features](traced-nonlinear-prices.md)
to every prediction.

* Take the [single verified practice pass](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k),
  including the library and fitted operation scores.
  Use each request as one positive for each distinct
  operation in the compressed solution. Learn only
  with at least eight positive requests. For each
  coordinate the tightest closed interval retaining
  all these requests defines a candidate condition.
* Pick the condition that catches the largest total
  predicted mass on other requests, weighting each
  by its number of operations. Try just one, and a
  greedy sequence of up to four, discounting only
  once on any violation. Compare choosing by frequency
  of violations alone, choosing random informative
  conditions, and shuffling which requests trigger
  the delay at deployment in an offline diagnostic.
  Do not use a shuffled test input in live search.
  Check preservation of training positives.
* Subtract one log unit on violation before pricing
  and renormalize. No intervention on actions without
  a condition. Use the archived practice run
  `sdv0-s100j` on train mine. Read no dev labels.
  On training tune run 10k and 100k, 10% handcrafted
  joins, lift, cache, delay and refinement. Preserve
  original costs and calls with the rule disabled.
  Use independent grading. On the ordinary solver's
  correct tune solutions also estimate which calls
  the rules would have delayed, how much probability
  they reach and the change in predictive loss.
  Include a stronger two-log-unit delay offline.
* Predict improvement on tune from a single selected
  condition. Require a gain of at least half a point
  averaged across the two caps, a 4+ gain, no loss at
  100k and a lead over random to continue. For a
  benefit from predicted mass require beating
  frequency too. Compare widths by the mean solve
  change, simpler first on ties. For confirmation
  refit within excluded sources, charge for learning
  and inference, and buy extra search for the cheaper
  solver to cover median CPU and elapsed. Require a
  paired lower 95% bound above zero and 4+ gain before
  any transfer to dev. No locked test.
  `knf` in `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.

## A single condition passes the first search screen

On tune a single interval chosen by predicted mass
gained **0.69 points overall and 0.44 at 4+** averaged
over both limits. It beat random and frequency
selection on average. The losses on longer programs
at 10k are a warning.

| Delay selected by | 10k solve | 10k 4+ | 100k solve | 100k 4+ | 100k wrong |
|---|---:|---:|---:|---:|---:|
| No delay | 71.82% | 61.06% | 74.91% | 67.26% | 17.87% |
| Mass, single | **72.16%** | 60.18% | **75.95%** | 69.03% | 16.84% |
| Frequency, single | 71.48% | 58.41% | 75.60% | 68.14% | 17.18% |
| Random, single | 71.48% | 60.18% | 74.91% | 67.26% | 17.87% |
| Mass, up to four | 71.13% | 60.18% | 75.95% | 69.91% | 16.49% |
| Frequency, up to four | 71.82% | 60.18% | 75.60% | 69.03% | 16.84% |
| Random, up to four | 71.48% | 59.29% | 75.26% | 67.26% | 17.53% |

* A single condition could be learned for 29.67%
  of the operations. It caught 11.77% of predicted
  mass in practice while delaying 0.00% of actual
  uses there. In the unchanged 100k solver's correct
  tune paths it reached 15.23% of predicted mass and
  **11.28% of actual uses**. The condition overfits.
  Four conditions reached 24.78% of actual uses.
* Predictive log loss on those paths rose 0.26%,
  against 1.82% after shuffling which queries trigger
  delays and 2.37% for the stronger delay. At 10k
  loss fell 0.12%. The rule changed 7.90% of answers
  at 100k. Unchanged results and work when disabled.
  All searches independently graded.
* This compares attempts only. The diagnostic took
  1.25 CPU and 1.31 elapsed seconds just to read
  the training labels again and fit all the variants.
  See `launch/knfmodel.py`, `launch/knffit.py`,
  `launch/knfgrid.py`, `knf-fit.json`,
  `knf-report.json` and `learning-exceptions.log`.
  2026-12-27 Pacific.

### Before checking independent training groups

* Use the single condition by predicted mass as above.
  Compare unchanged learning, frequency and random
  single conditions. Repeat on the same excluded
  sources as the [verified pass with deferred backward requests](traced-refining-examples.md#does-the-same-change-help-a-verified-solver).
  Share the corresponding initial 100k practice
  searches. Pay for fresh fitting, inference,
  deployment and grading. Learn each condition in
  the fit process on its own training complement.
  Check original policy weights and definitions
  against the shared learner. Use each repetition's
  actual costs. Rotate timing, warm native builds.
* Primary at **100k deployment**. Use 10k as a
  sensitivity. Compare solves and 4+ at equal limits.
  If a control costs less on either median clock,
  give it extra deployment up to the first covering
  cap on both. Increase by 10%, 25%, 50%, 75%, 100%
  then double. Freeze limits by cost before grades.
  Report timing variation across repetitions and
  intervals by generating program, keeping repetitions
  paired. Require positive overall lower 95% bound
  and positive 4+ against unchanged learning to
  proceed. Credit the selection method only for
  a lead over random and frequency too. No dev or
  locked test in this comparison. Prefix `kng`.
  2026-12-27 Pacific.

## The single condition does not improve transfer

**Keep the original learner.** After refitting on
the training complements the change at 100k was
−0.10 points [−0.58, 0.39] against ordinary search
at 110k. On 4+ the change was −0.98 [−2.00, 0.00].
Even at equal limits the ordinary solver led by
0.10 overall and 0.84 on 4+. The predictor's
training constraints do not protect unseen uses.

| Solver at covering budget | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Predicted mass 100k | 75.65% | 60.67% | 17.44% | 252.87 | 45.18 |
| Original 110k | 75.74% | 61.66% | 17.49% | 256.67 | 45.78 |
| Frequency 110k | 75.35% | 60.67% | 17.92% | 258.47 | 46.21 |
| Random 110k | 75.55% | 60.81% | 17.68% | 257.91 | 46.09 |

The leads over frequency and random were +0.29
[−0.19, 0.79] and +0.10 [−0.38, 0.58]. At the
shorter limit, 70.92% against 70.87% at 10k became
70.92% against 72.19% at covered cost (15k). The
previous 12.5k control missed elapsed coverage by
less than 0.05%. Timing drives that comparison.

All primary controls covered the learned solver in
each repeat. Shared mining, fresh fits, deployment
and grading included. The random control used the
first of the original four choices to preserve its
seeded sequence. Weights and definitions checked,
all submissions audited. See `launch/kngfit.py`,
`launch/knggrid.py`, `transferring-the-condition.log`,
`kng-frozen.json` and `kng-report.json`. Intervals
pair by source program. No dev or locked test.
2026-12-27 Pacific.
