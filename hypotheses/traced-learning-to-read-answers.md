# What can a new procedure learn by asking old ones?

## Before teaching a nonlinear combination

Imagine that every procedure the learner already
knows is answering requests on a shared stream.
An expensive new routine arrives. How often can
the learner predict its answer with at most one
arithmetic instruction on the old state? How many
labels would it need to find that instruction?

[Linear combinations of the old predictions](traced-learning-predictive-state.md#an-unseen-procedure-can-use-the-old-state-directly)
helped little beyond the old answers. [Searching
for hidden state](traced-learning-updates.md) let
the system recover an integer mean. Try nonlinear
arithmetic and a wider set of donors, with separate
controls. [Zhong et al.](https://www.cs.jhu.edu/~jason/papers/zhong%2Bal.arxiv22.pdf)
use information gain for active disambiguation.
Here construct a finite set of candidate programs
and ask where two possible programs would disagree.

* Use the frozen splits by procedure from the
  [readout study](traced-learning-predictive-state.md#an-unseen-procedure-can-use-the-old-state-directly).
  Only functions outside the current held-out third
  donate state. Use the original scalar procedures
  from ungraded practice as new black boxes.
  Include failures and partial procedures. Do not
  inspect a new teacher's program when fitting.
* Compare available current answers from learned
  linear machines, answers plus predictions of
  continuations, answers including the earlier
  [singleton updates](traced-learning-to-merge-answers.md),
  and everything together. As a fixed control take
  length, sum, their squares and parities. Add a
  stronger control with the first and last item,
  minimum, maximum, sum of squares and counts of
  even and positive items. No fresh question to a
  donor. Compare to using one coordinate directly.
* The same arithmetic menu in each case consists of
  identity, absolute value, negation, addition,
  subtraction, multiplication, floor division,
  remainder, minimum and maximum. Include zero, one
  and two. Form a panel of short unlabeled sequences
  on the existing integer alphabet. Keep expressions
  defined throughout the panel, one representative
  per behavior, preferring direct answers and shorter
  expressions. Set aside inadmissibly large integers
  before multiplying. Record exclusions.
* Measure what **could** be identified given the
  entire panel. Independently, choose the next label
  to minimize the expected number of remaining
  behaviors under a uniform prior on them. Break ties
  by panel order. Compare asking the same questions
  in random order and a fixed order determined
  before seeing any label. Stop when nothing or
  one behavior remains, and confirm that one or
  reject it on all remaining panel positions for
  an exhaustive reference. Also evaluate stopping
  after the first unique survivor, which can be
  wrong. Include failed attempts in the average
  number of requests. Hold the actual new procedure
  out of all question design.
* Freeze predicted answers before checking fresh
  random prefixes, long constant and alternating
  streams. Require an exact defined answer on
  every check. Report acceptance, confirmation
  among accepted, coverage over the full collection,
  and the extra coverage on procedures **neither**
  older method recovered alone. Use all three
  partitions. This tests teaching and execution,
  separate from a solve claim on new dev problems.

I expect the added nonlinear states and one
instruction to recover at least 10% of the previously
unrecovered procedures, and fewer than five points
of advantage over the stronger fixed features.
Pursue active selection if it costs at least 20%
fewer questions than random with at most one
point lost, and at least 95% confirmation among
early acceptances. If the fixed order achieves the
same savings, prefer it. Check what actually
transferred before any new timing claim.

Prefix `wna`. 2026-12-27 Pacific.

## A shared training statistic could cross the split

The first implementation excluded every target
procedure from the available features. It froze its
predictions and completed all fresh checks. It
reported 36.02% recovery for all features together,
28.23% for the stronger fixed set and 57.95% fewer
label requests for active identification. Treat the
comparisons involving singleton updates as provisional.
The singleton learner had counted operations across
**all** the lessons when choosing its prices. Even
without reusing any of the resulting functions, a
target could affect which other updates were found.
The predictive machines are learned independently,
one procedure at a time.

* Repeat the registration exactly, retraining the
  singleton update learner from scratch for each
  split after excluding the targets. Only the
  assignment and the descriptive subgroup of
  previously unrecovered targets can rely on the
  earlier experiment. Check how often the learned
  functions change. Keep the same panels, candidate
  ordering and checks. Distinguish short-panel
  agreement from the first survivor being correct.
* Account separately for fresh failures due to
  absent teacher values and due to a wrong value
  where the teacher answered. Require complete
  defined answers for the main score. Describe
  recovery conditional on the original collection,
  which comes from a common practice history. No
  claim of disjoint original task generators or
  independence of the black boxes themselves.
* See `launch/wnbase.py`, `launch/wna.py`,
  `launch/wnacheck.py`, `wna-frozen.json`,
  `wna-results.json` and `asking-donors.log`
  for the first implementation. Prefix `wnb`
  for the replacement. 2026-12-27 Pacific.

## An extra arithmetic instruction helps but early acceptance fails

**An instruction on the old state recovered 36.02%**
of targets on the full panel and fresh checks. Direct
copying gave 7.26%. The stronger fixed features
reached 28.23%, and led on the subset missed by
both earlier methods. Building the singleton updates
without any target confirmed **100.00%** agreement
with the old donor functions. The split check leaves
the original numbers unchanged.

| Available quantities | Fit the panel | Also pass fresh tests | Previously unrecovered subgroup |
|---|---:|---:|---:|
| Length, sum, squares and parities | 12.10% | 12.10% | 4.17% |
| Also endpoints, extrema, sum of item squares and counts | 28.23% | 28.23% | 18.75% |
| Current predictions | 28.23% | 26.34% | 3.47% |
| Also future predictions | 30.65% | 27.69% | 3.47% |
| Current and singleton answers | 36.83% | 34.41% | 11.81% |
| All learned quantities | 39.78% | 36.02% | 12.50% |
| Copy a learned quantity | 7.80% | 7.26% | 0.00% |

The stronger fixed set includes the sum of squares
and counts of even or positive items. Learned quantities
alone recovered 15.05% of the full collection the fixed
ones missed, and vice versa for 7.26%. In the previously
unrecovered subgroup, these dropped to 1.39% and
7.64%. Much of the extra value goes to rediscovering
computations that the earlier learners could already
recover with more questions. This subgroup uses the
historical fits as a descriptive label.

![How earlier answers taught integer mean](../reports/learning-value-20261221/asking-where-programs-disagree.png)

For example, in one split the learner could ask old
programs for the sum and length. Floor division of
the former by the latter was the sole fit after
questions that included negative totals. In another
split both donors were absent and no fit survived.

### Identifying an answer and checking it are different jobs

**Reject the rule of accepting the first unique answer.**
Once only one behavior remained, a third of the active
proposals could be refuted on the very panel used to
choose questions. Among those passing the whole panel,
9.46% failed later because the original procedure could
not always return an answer on the long checks. Every
defined answer still matched on those cases.

| Order | Early proposal | Contradicted by unasked labels among proposals | Confirmed among proposals | Questions relative to random | Questions on confirmed recoveries |
|---|---:|---:|---:|---:|---:|
| Random | 57.26% | 30.52% | 62.91% | — | — |
| Fixed by initial disagreement | 53.23% | 25.25% | 67.68% | +33.10% | +55.84% |
| Adapt to earlier answers | 60.22% | 33.93% | 59.82% | −57.95% | −71.83% |

* The final column uses only teachers whose correct
  representative passed every panel and fresh check.
  Among all others, active selection reduced questions
  by 36.18%. The savings survive removing rejections.
  All three methods identified the same confirmed
  functions. The reported confirmation requires
  both panel and fresh agreement. In this run
  using fresh checks alone gave identical rates.
* The experiment **simulated** requests against
  prerecorded labels. These savings stop when one
  behavior or none survives. They exclude subsequent
  checks, preparing the candidates, and the time to
  score questions. All teacher labels were collected
  for verification. This is no speed measurement.
* The short question panel used integers from −50
  to 50. No donor had to be excluded for unavailable
  values, magnitude at least 2⁶⁰ or the conservative
  product bound of 2⁶². Disallowed division and
  remainder with any zero divisor. Tests included
  fresh ordinary, constant and alternating sequences
  with every prefix checked. Procedures share a common
  stack practice history. These are simulation results
  for learning to execute them, separate from dev.

See `launch/wnbase.py`, `launch/wnb.py`,
`launch/wnbcheck.py`, `wnb-frozen.json`,
`wnb-results.json`, `wnb-freeze.log` and
`wnb-validate.log`. 2026-12-27 Pacific.

### Before testing a proposed readout against other failures

A test that distinguishes plausible programs has no
reason to show that **all** are wrong. Can the system
learn to challenge its answer? Keep the earlier
stopping rule rejected. Evaluate a new two-stage
scheme with an additional cost for validation.

* Freeze the split by procedure and use the clean
  per-fold donor state. Change all input seeds.
  Use all learned quantities and the same arithmetic.
  Ask for an identifying example actively or in
  random order. As before, simulate on a table of
  labels with access only to the requested entries.
* Make a separate menu of short random, long random,
  constant and alternating sequences. Give it an
  independent random order. To learn a common order
  for checking answers, simulate short interviews
  on the **donor side**. Include old procedures that
  have no direct state. Each past proposal and its
  teacher gives a pair to distinguish. Pick the
  check that reveals the most disagreements, then
  repeat on those left. Use panel order to break
  ties. Give target procedures no part in ranking.
  For accounting report the discovery queries
  separately. Also try random checks, the longest
  sequences first and an order cycling through the
  four kinds of checks, starting with a long
  constant. Stop at the first contradiction, counting
  an unavailable value as grounds for rejection.
* Freeze decisions and bills before generating new
  test histories. Compare up to one, two and four
  extra checks, with **two** primary. For final
  confirmation require full agreement on the original
  short panel and all fresh checks as before. Report
  remaining contradictions elsewhere in the check
  menu too. Include all questions up to rejection
  or acceptance, including failed interviews. Count
  savings against random identification followed
  by the same checks.
* Predict two checks will restore at least 95%
  confirmation with less than a point of lost
  recovery. Expect simple long tests to explain
  most of the improvement. Require five points of
  extra confirmation or 10% fewer total questions
  over the best simple check to prefer the learned
  order, with at most one point lost on either
  quality measure. For identification require
  20% savings over random after these checks with
  at most one point lost on either measure. Check
  transfer on a different task family before
  interpreting a small difference.

Prefix `wnc`. 2026-12-27 Pacific.

## Extra checks help but random identification remains safer

**The longest checks after random questions confirmed
97.79% of accepted answers.** After active questions
the same checks confirmed 90.48%. The latter saved
50.71% of questions but missed the reliability
criterion in every split order. Learning from earlier
mistakes failed to beat long checks. Keep random
identification with long checks as the simple control.

| How to identify | Checks | Accepted | Confirmed among accepted | Also contradicted elsewhere in check menu among accepted | Questions vs random then longest | Items queried vs same |
|---|---|---:|---:|---:|---:|---:|
| Random | Longest | 36.56% | 97.79% | 0.74% | — | — |
| Random | Learned | 37.10% | 96.38% | 2.17% | +0.16% | −6.68% |
| Active | Longest | 39.52% | 90.48% | 6.80% | −50.71% | −20.06% |
| Active | Learned | 40.05% | 89.26% | 8.05% | −50.55% | −27.49% |
| Active | Random | 41.94% | 85.26% | 12.18% | −50.20% | −36.18% |
| Active | Cycle through kinds | 40.32% | 88.67% | 8.67% | −50.17% | −27.69% |

* With two checks all orders recovered 35.75% of all
  teachers. No extra check rejected a confirmed answer.
  Without checks, active identification alone confirmed
  58.85% of acceptances. A single longest check raised
  this to 86.93%, four to 93.01%. At four checks
  the random and cycling menus both reached 94.33%,
  the learned order 92.36%.
* The check menu is separate from the short panel
  and fresh tests used to confirm a fit. After active
  identification and two longest checks, 92.86%
  of the remaining bad acceptances already failed
  somewhere on the short panel. In hindsight, a
  question of length three or less occurred during
  36.83% of active interviews against 97.31% in
  random order. Short questions might offer a
  cheap check on the simplest special cases.
* Split each donor set in half and let each half
  imitate the other using the available donor state.
  For the learned order, reusing questions within
  each teacher cost 11.37% of asking all the target
  teachers both complete panels. Checking these
  proposals cost a further 59.95%. This discovery
  bill alone was over twenty times the subsequent
  target question bill. Other policies avoid it.
  No clock savings follow from this simulation.

See `launch/wnc.py`, `launch/wnccheck.py`,
`wnc-frozen.json`, `wnc-results.json`,
`wnc-freeze.log` and `wnc-validate.log`.
2026-12-27 Pacific.

### Before choosing checks to exercise missing comparisons

A program that fits everything asked so far could
still have a branch we never exercised. Ask old
computations when such branches would fire. For each
pair of old answers, include tests for less than,
equal and greater than. After one long check, greedily
ask the question that exercises the most **previously
unseen** comparison outcomes, counting the original
identification questions as seen. Collapse duplicate
patterns, ignore impossible outcomes and break
ties in a fixed shuffled order. No teacher labels
are needed to rank the checks.

* Change all seeds, keep the partitions and frozen
  state. For the familiar domain keep the same short
  identification panel design. Use one longest check,
  then up to three questions from unused short and
  separate validation examples. Also try random
  without replacement, shortest first and the same
  comparison rule with fixed features alone. Count
  questions and lengths across all attempts. Compare
  to random identification then two longest checks
  and to active identification with long checks.
* Require the same full panel plus fresh prefix
  tests. Record other contradictions on unused checks.
  Primary is active identification and three checks.
  Require 95% confirmation, 20% fewer queries than
  random identification then two longest checks and
  at most one point lost on confirmation or recovery.
  Require two points over the strongest other active
  control to attribute the gain to learned comparisons.
* Check transfer unchanged to the numeric and text
  teachers from the [Python readout test](traced-learning-predictive-state.md).
  Use all donors from stack practice and adapt the
  alphabet as there. Report separately, including
  failures. Compare the full arithmetic fit with
  fixed features and their union on every domain.
  Repeat on other orders before trusting small
  differences. These questions still assume free
  construction of candidate programs.

Prefix `wnd`. 2026-12-27 Pacific.
