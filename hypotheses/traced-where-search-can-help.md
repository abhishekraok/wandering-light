# Where can learning change the answer?

## Before accounting for unresolved requests

The [conditional](traced-combining-partial-solutions.md#conditional-search-falls-just-short-at-covered-cost)
and [aggregate](traced-learning-from-totals.md)
experiments rely on reaching a particular kind
of unanswered question. Before building another
solver, check how much error and search actually
belong to such cases, and what a change in
learning or computation could plausibly buy.

* On the excluded training sources use the
  100k one-pass learner with 10% indexed reserve.
  Compare its submissions to ordinary search by
  the same model at 100k and 400k, fixed search
  before practice and the staged corrected models
  at 100k, across their saved orders. These
  archives have different bills. Ask which
  mistakes and blanks have a known repair,
  which changes introduce errors, and how
  much depends on just the order of practice.
  Check alignment, verification and exclusions.
  Do not search over the evaluation data or fit
  any predictor.
* Use only displayed inputs and outputs to
  identify groups. Split first by constant
  results, otherwise by integer, flat list or
  structured answers. Record which list answers
  have the length of some input list, which
  vary in length, and which contain only items
  drawn from the inputs. Track the fraction of
  errors that appear before 1%, 10% and half of
  the original attempt limit. Account for
  attempts and execution costs of correct, wrong
  and missing submissions, as well as gains
  within 4+. Grade changes and combine different
  programs only after deciding which groups to
  compare.
* For a measure of ambiguity independent of
  outcome, run every distinct proposed program
  on shared probes formed by holding one input
  role fixed and replacing the others by those
  from another shown example. Use cyclic pairs
  and skip already shown inputs. Record variation
  on common, defined probes and separately where
  execution is undefined. Agreement does not
  imply equivalence. Use neither requests from
  another source nor hidden inputs for probes.
* Predict that more than half the unresolved
  requests already have a visible answer, while
  blanks consume more attempts. Prioritize a
  new plan family for at least one point of
  blanks with common observable structure.
  For repairs, prioritize a signal if the
  alternatives include at least one point of
  correct replacements for existing wrong
  answers on cases with observable disagreement.
  Measure the downside of selecting a different
  program. Training diagnostics only, no dev
  or test. Evidence in the main checkout under
  `checkpoints/learning-value-20261221/`, prefix
  `d28ff`. 2026-12-29 Pacific.

## Errors arrive early and blanks cost the most per request

![Where the attempts went and what other policies found](../reports/learning-value-20261221/remaining-search-errors.png)

**Wrong programs account for 74.85% of
unresolved requests.** Every submission met the displayed
requirements. Among wrong answers, 46.01% were
found within 1% of the budget, 62.26% within
10%, and 73.83% by halfway. A second opinion
might still be affordable if it can quit early.

| Result with 10% reserve | Requests | Attempts | Executions | Search CPU |
|---|---:|---:|---:|---:|
| Correct | 76.38% | 41.40% | 39.97% | 40.79% |
| Wrong | 17.68% | 26.60% | 22.96% | 22.69% |
| No submission | 5.94% | 32.00% | 37.07% | 36.53% |

### What other policies already know

An alternative that gets a request right can
repair a wrong answer or fill a blank. A spoil
changes a correct answer to a wrong program.
All shares are of the whole workload. The bills
differ, so this measures room for improvement.

| Alternative | Solved | Fill | Repair | Spoil |
|---|---:|---:|---:|---:|
| Original fixed search | 69.80% | 0.24% | 2.48% | 3.99% |
| Ordinary 100k | 75.74% | 0.10% | 0.05% | 0.00% |
| Ordinary 400k | 77.30% | 0.78% | 0.73% | 0.19% |
| Corrected practice at 100k | 76.38% | 0.44% | 1.80% | 1.46% |

* The union of alternatives could repair 3.70%
  and fill 0.93%. It could spoil 4.92%.
  Within 4+ the corresponding values are 3.79%,
  1.69% and 7.58%. The archived corrected
  runs rotate **timing order**. They repeat
  the same practice order and give identical
  solve outcomes. An effect of changing the
  order of training is unmeasured here.
* Mixing visible arguments gave new probes on
  62.54% of requests. Programs disagreed on
  shared defined probes on 6.28% of requests.
  A difference in whether execution was defined
  occurred on 1.07%. A choice using a visible
  disagreement on a defined probe could repair
  1.56% or spoil 1.75%. On integer answers
  those opportunities were 1.07% and 0.73%.
  None of the probes identify which answer is
  right.
* As shares of all requests, nonconstant integer
  answers contributed 2.63% blank and 12.66%
  wrong, nonconstant flat lists 3.31% and 4.53%,
  constants 0.00% and 0.49%. Among lists, those matching an input
  length contribute 1.36 points of blanks,
  varying unaligned lengths 1.22 and other
  fixed lengths 0.73. Variable lengths are a
  natural next place to try learning from
  aggregated outputs.
* Checked model and source exclusions, froze
  the probes, replayed each distinct proposal
  per question and reproduced the grades.
  CPU here is recorded search time, excluding
  grading and fitting. See `d28ff-frozen.json`,
  `d28ff-checked.json`, `d28ff-results.json`,
  `launch/d28ffgrid.py` and `launch/d28ffsum.py`.
  Registration `0bfd05a2`. 2026-12-29 Pacific.

## Before giving the original solver a deadline

The [previous comparison](traced-agreement-across-searches.md#learning-which-answer-to-trust-does-not-pay-for-splitting-the-search)
charged for two independent budgets. A rule
that prefers an earlier arrival already knows
when the second solver can give up. Does this
save enough to afford a second opinion?
The first search uses the trained policy, so
the useful test is where to preserve a result
that learning would have damaged.

* Replay 100k with the reserve as the first
  solver. For a submission found in m attempts,
  let the original solver before learning use
  fewer than m. Only accept a strict improvement
  in attempts. Stop as soon as a solution
  arrives or the deadline passes. Preserve all
  primary blanks. Compare a stronger requirement
  that the alternative must use less than half,
  a quarter or a tenth as many attempts.
  Also try an absolute cap at 1%, 5% or 10%
  of the initial budget alongside the relative
  deadline. Primary rule uses up to 5% and
  requires the alternative to be faster.
* Replay only the original forward portion,
  which has a constant prefix before the join
  phase. Never count a backward solution as a
  prefix win. Test allowing an extra attempt
  on blanks at the same absolute cap separately.
  Include an uncapped comparison up to the
  90% forward ceiling, and an oracle with the
  same candidates. Check the result on ordinary
  search without the reserve as well. Verify
  the attempted work, and show the conditional
  changes on visible disagreement from the audit.
  No new labels. Original practice uses the
  fixed solver, so the archived first answers
  precede any learning.
* Predict a benefit for stronger evidence
  against the new answer. Advance an option
  giving at least 0.25 points overall and
  positive 4+ at at most 5% extra attempts
  with a paired lower bound above zero, or
  at least 0.50 points and positive 4+ with
  at most 10% extra attempts. If perfect choice
  still has half a point available below 5%
  extra work, investigate which decisions a
  learner can improve. These costs exclude
  deployment overhead. Require live timing
  with independent replay before any move to
  dev. No test. Evidence prefix `d28fg`.
  2026-12-29 Pacific.

## Most available repairs arrive too late

![Solve and work when the old solver must win a short race](../reports/learning-value-20261221/a-deadline-for-review.png)

**Skip this review.** Many mistakes arrive
early. The original solver rarely reaches a
correct alternative even earlier. At the primary
5k limit, requiring a strictly earlier fit added
0.05 points [−0.10, 0.24] over 76.38% with
the reserve. It added nothing on 4+ and cost
7.63% more attempts. Without the reserve the
gain was also 0.05 points.

| Original solver cap | Repaired | Spoiled | Solved | Wrong | Extra attempts |
|---|---:|---:|---:|---:|---:|
| 1k | 0.10% | 0.00% | 76.47% | 17.58% | +2.29% |
| 5k | 0.10% | 0.05% | 76.42% | 17.63% | +7.63% |
| 10k | 0.19% | 0.05% | 76.52% | 17.54% | +12.76% |
| 90k | 0.68% | 0.24% | 76.81% | 17.24% | +60.31% |

* At 90k, including blanks raised solves to
  76.96%, at 88.84% more attempts. On observed
  disagreement between submitted answers alone,
  the 90k review recovered 0.19% of requests
  and spoiled 0.15%. Both primary recoveries
  and regressions are measured over all requests.
  These are training exclusions. Intervals
  are source-paired 95% estimates.
* Including stricter margins and blank retries,
  perfect selection on plans under 5% extra
  work could add at most 0.10 points. No
  live timing. Verified the original forward
  portion separately, including its attempts
  before backward search, and reproduced every
  deadline and proposal in the primary replay.
  The first driver requested join refinement
  without joins and exited. Removed that switch
  for the forward comparison.
* Evidence `d28fg.log`, `d28fgfix.log`,
  `d28fg-results.json`, `launch/d28fgfix.py`.
  Registration `1eccc725`. 2026-12-29 Pacific.
