# Which training problems are worth another try?

## Before splitting discovery from repair, 2026-12-25 Pacific

**A solver signals its own readiness when it can produce
a plausible but wrong answer.** The cost of correcting
that answer buys both a solution and a test that separates
two programs. Long searches with no plausible solution can
still teach rare skills. A system that always stops at
the first sign of difficulty may never acquire them.
Can we tell when extra effort is likely to teach something
reusable?

[Teacher-student curriculum learning](https://arxiv.org/abs/1707.00183)
tracks changes in performance to allocate practice.
[Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)
uses transfer among learners and environments. The
[earlier ordering experiment](traced-self-paced-search.md)
chose when to attempt a problem. The [stopping policy](traced-compute-allocation.md)
tried to predict when to stop at deployment. Here the
question is **how to spend a training budget when the
learner can see its own mistakes**. A useful outcome is
a faster learner with the same deployment solver.

* Start with [forward training with corrections](traced-learning-from-corrections.md)
  and no new search. Forward enumeration is independent
  of the limit until the search stops. Replay the decision
  to continue at 2k, 5k, 10k and 20k attempts, inside the
  existing 50k limit. Separate a first submission by the
  cutoff from a first one after it. For a fixed price
  model and vocabulary, the final training label can
  be kept if the whole teaching sequence ended before
  the cutoff. Compare allocating the remaining trials
  only to guesses seen by the cutoff, only to questions
  with no such guess or to every question. Measure
  recovered correct labels per extra attempt and the
  share of long programs retained. A late proposal
  that exhausts a shortened budget can be graded even
  if there is no time to challenge it. Only the final
  verified program qualifies. Check native prefix
  agreement in a live run before relying on this.
* For a change keeping at least 95% of verified labels
  or 90% of the long ones at 20% fewer attempts, implement
  the rule inside the learner. Count all training and
  deployment work. Include uniform caps matched to
  total attempts or the next higher cost, and the full
  learner. Compare against the opposite choice at the
  same initial limit. Match the available feedback and
  keep the original 50k limit per request. Use order
  zero for screening, then the original remaining
  orders for a candidate that comes within a point at
  both 10k and 50k on tune with 10% savings in either
  clock, or gains one point at a cap, improves 4+ there
  and loses at most half a point on the other cap.
* If mistakes alone are a poor signal, try predicting
  the value of a later answer from earlier batches.
  Candidate targets are recovery, action information
  or evidence that a reusable function exists outside
  the original source. Compare predicting each against
  a fixed rule and shuffled rewards. Use no grade of
  the **current** request before attempting it.
* For an improvement require at least 10% less total
  CPU and elapsed without lost solves, or a paired
  increase in solves at 95% over source groups with
  positive change on 4+ after covering both costs.
  Check on the excluded training folds with freshly
  learned functions. Give cheaper comparisons 25%,
  50%, 100% more deployment attempts, doubling further
  to cover both clocks. A diagnostic using fixed
  histories cannot establish the effect on subsequent
  learning. Use no tune, dev or locked test for fitting.

Pilot and evidence under `checkpoints/learning-value-20261221/`
in the main checkout.

## Extra effort after a first guess, 2026-12-25 Pacific

**A guess in the first 20k marks a useful place to keep
working.** In the existing forward-only search logs, this
rule retains 95.55% of the verified labels, including
92.42% of the labels on longer tasks, with 56.46% of
the original attempts. At the 20k boundary, continuing
on these mistakes accounts for 27.74% of the remaining
successes at 18.49% of the remaining work. Most later
successes still come from continuing a search that
produced no program by the cutoff.

| Initial cap | Then practise | Attempts used | Verified labels kept | Labels at 4+ kept |
|---|---|---:|---:|---:|
| 2k | Early guess | 15.65% | 75.07% | 62.01% |
| 5k | Early guess | 25.26% | 84.54% | 73.97% |
| 10k | Early guess | 37.41% | 90.82% | 83.93% |
| 20k | Stop | 46.58% | 93.84% | 88.68% |
| 20k | Early guess | 56.46% | 95.55% | 92.42% |
| 20k | No early guess | 90.12% | 98.29% | 96.26% |

These percentages are relative to full 50k forward
training with a 72.17% verified yield overall and
51.26% at 4+, pooled over orders. Compare with
`rb0-fwd`, `rd1-fwd`, `rd2-fwd` and their separate
initial submission replays. See `launch/cpdiagnose.py`
and `cp-first.json`. This calculation has **no**
estimate of training speed or transfer.

### Before running live

At order zero, use the first 20k only to find a
candidate, then let the challenger spend the rest
of the original 50k. Reverse the choice for the
opposite control. If a first submission appears
before 20k, this control can challenge it within
the 20k total. Otherwise it keeps going to 50k.
Include the unmodified learner at 20k, 25k, 30k
and 50k. Also randomly allocate the 50k cap with
probability 0.185 and 20k otherwise, by a seeded
hash of the question. This matches the estimated
fraction of the additional work spent by the
proposed rule. Use the next uniform cap covering
the live attempt cost, and compare all clocks.
Hold the other settings of the forward learner
fixed, and deploy with discovered backward rules.
Check initial prefix predictions against the full
run while the policies are still identical. Keep
the accuracy and cost rules above.

## Live allocation with a changing library, 2026-12-25 Pacific

**Repeat both the selective and uniform shorter
schedules.** At order zero, the rule that keeps trying
after an early guess meets the initial screen. It saves
17.77% total CPU and 8.79% elapsed at 50k. The simpler
30k budget also qualifies, and did better at 4+ in this
order. Even though the rule retains a greater fraction
of verified long programs than 25k, it does not score
higher on long requests at 50k. The first uniform
budget covering the selective rule's actual attempts
is 30k. The 25k budget comes very close.

| Training | Attempts vs full | Verified | 4+ verified | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20k | 48.04% | 67.12% | 43.82% | 67.35% | 51.33% | 72.51% | 61.95% |
| 25k | 57.93% | 68.00% | 45.08% | 68.38% | 53.10% | 73.54% | 65.49% |
| Early guess | 58.04% | 68.92% | 46.07% | 69.07% | 53.98% | 74.23% | 65.49% |
| Random | 58.43% | 67.85% | 45.22% | 68.73% | 53.98% | 72.85% | 63.72% |
| 30k | 66.89% | 69.75% | 48.60% | 69.42% | 55.75% | 74.23% | 66.37% |
| No early guess | 91.86% | 70.87% | 49.44% | 69.76% | 56.64% | 73.20% | 64.60% |
| 50k | 100.00% | 72.82% | 51.97% | 69.76% | 56.64% | 74.23% | 66.37% |

The first submission and final label agree with the
appropriate shorter or longer controls in every
comparable prefix before the policies diverge. The
50k control reproduces the earlier forward run.
Deployment always uses the learned backward rules.
Rotate all choices across the other orders. Retain
the same criteria and keep both uniform controls
around the measured attempt cost.

See `launch/{practise-cp.sh,cpbudget.py,cpstat.py}`,
`cp-early.json`, `cp0*.monotonic.json`
and `audit-cp0*.json`.

## Changing the order removes the apparent tie with full practice

At 50k, pursuing wrong early answers reaches **73.42%**,
the same mean as uniform 25k training with similar work.
The paired difference is 0.00 points [−1.00, 1.01].
Against full practice the change is −0.46 [−1.54, 0.57]
and against random it is +0.57 [−0.24, 1.44].
At 10k the advantage over a uniform 25k is +0.69
[−0.33, 1.75]. These are 95% intervals over source
groups with all orders kept together.

| Training rule | Attempts vs full | Tune 10k | 4+ | Tune 50k | 4+ | CPU at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20k | 47.64% | 68.04% | 51.92% | 72.74% | 62.54% | −23.18% | −13.50% |
| 25k | 57.34% | 68.38% | 51.92% | 73.42% | 64.01% | −17.73% | −8.91% |
| Early guess | 57.18% | 69.07% | 53.69% | 73.42% | 63.72% | −17.14% | −9.06% |
| Random | 57.87% | 68.27% | 52.21% | 72.85% | 63.13% | −18.62% | −11.24% |
| 30k | 66.13% | 68.61% | 53.69% | 73.77% | 65.49% | −12.08% | −5.89% |
| No early guess | 91.06% | 69.42% | 54.57% | 73.88% | 65.19% | −0.86% | +0.75% |
| Full 50k | 100.00% | 69.53% | 54.87% | 73.88% | 65.19% | base | base |

All comparable prefix checks agreed before the learners
diverged. All first and final submissions were regraded.
See `launch/{practise-cp-repeat.sh,cpstat.py}`,
`cp-all.json` and `audit-cp*.json`.

### What if we reinvest the savings?

No cheaper learner meets the savings criterion with
unchanged solves. Reinvest savings for the shorter uniform
rules, the selective rule and random selection. Freeze each
order's final policy. Give each 25%, 50%, 100% more deployment
attempts, doubling further to first cover full practice on
both measured clocks at 50k, then 10k. Keep medians of
paired job sums, including all training and rule discovery.
Report both the first covering point and the last point at
which *both* costs remain no larger, when available.

A gain only after spending more on either clock does not
demonstrate improvement at fixed compute. Require the
paired positive lower bound and better 4+ at an affordable
point to nominate a new test. If cheaper training buys a
gain but the selective policy fails to beat the best uniform
training cap at those costs, keep the simple cap. A positive
selection result still needs confirmation on freshly learned
folds. No changes to dev.
