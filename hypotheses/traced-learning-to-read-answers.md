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

## Comparison coverage is unreliable but the old answers complement simple features

**Keep the simple check.** Asking about untried
comparisons after the first long check missed the
quality target on stack and text. It met the numeric
Python target but even random checks after the first
long one were competitive. Every identification
and check order gave the same recovery in the primary
arithmetic pool on each environment.

| Early acceptance using learned quantities | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Confirmed after random identification, two long checks | 96.40% | 96.26% | 85.71% |
| Active, three long checks | 95.04% | 95.24% | 81.55% |
| Active, one long then random | 91.16% | 97.83% | 75.68% |
| Active, one long then shortest | 94.37% | 97.30% | 77.06% |
| Active, one long then fixed comparisons | 92.41% | 96.77% | 78.50% |
| Active, one long then learned comparisons | 93.71% | 96.77% | 77.78% |
| Contradicted elsewhere on check menu among the last row's acceptances | 6.29% | 3.23% | 18.52% |
| Questions vs random identification for the learned comparisons | −47.17% | −48.13% | −56.83% |
| Total length vs random identification for the same comparison | −40.49% | −44.44% | −54.96% |

The active alternatives use three checks. Four checks
with learned comparisons confirmed 96.40%, 97.83%
and 78.50% respectively. Each percentage of confirmed
answers conditions on acceptance. In contrast, the
next table **includes every teacher** and requires
both panel and fresh agreement.

| Quantities before the arithmetic instruction | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Fixed | 28.23% | 30.16% | 25.00% |
| Learned | 36.02% | 47.62% | 43.75% |
| Both | 45.43% | 47.62% | 46.88% |
| Requiring both sets in this comparison | 2.15% | 0.00% | 1.56% |

The last row measures joint fits missed by both
separate searches. In Python the new fits over
fixed features often use simple shortcuts, like
squaring half the length. In text, the extra
recoveries of learned over fixed features all
start with a length. The number of distinct
arithmetic candidates with fixed features was
roughly 1% to 2% of the learned candidate pool.
This is weak evidence for transferring a general
inductive bias. The integer encoding of characters
comes from the earlier Python comparison.

See `launch/wnd.py`, `launch/wndcheck.py`,
`wnd-frozen.json`, `wnd-results.json`,
`wnd-freeze.log` and `wnd-validate.log`.
2026-12-27 Pacific.

### Before matching the size of the feature bank

How much of the advantage can we reproduce simply
by writing down extra arithmetic summaries?

* Keep the same panels, target folds, and arithmetic
  instruction. Use the entire short panel. Freeze
  the first fitting representative of each behavior
  before testing independently generated sequences
  and their prefixes. Include the fixed, learned
  and combined banks as before. Use the original
  generators with new seeds, keeping the alphabet.
* Add fixed transformations of each fixed summary
  in rounds. Try adding or subtracting one, doubling,
  halving, squaring, negating, parity, absolute value,
  adding or subtracting two, rounding half up,
  tripling, and small divisors. Remove duplicate
  features on the short panel, cap at the number of
  distinct quantities available in the combined bank.
  Compare against a random expansion by sampling
  distinct one-instruction compositions on fixed
  summaries up to the same cap. Also try all of
  the prescribed transformations without the cap.
  Report actual ratios of distinct candidate counts.
* Keep this a capacity comparison. Count the answers
  the two banks uniquely recover. For a cross-machine
  claim require the learned plus fixed bank to beat
  both capped alternatives by five points on stack
  and on at least one of the Python families. Predict
  the advantage will shrink substantially in Python.
  Report whether the uncapped fixed set covers all
  transfer. Distinguish recovery from the cost of
  computing the summaries.

Prefix `wne`. 2026-12-27 Pacific.

## Simple arithmetic accounts for all transfer to Python

![Comparing recovery with the same number of summaries](../reports/learning-value-20261221/which-summaries-travel.png)

**Learned summaries add something on stack, with
no clear case for them across machines.** With the
same number of summaries, fixed plus learned beat
the extra arithmetic by 7.26 points on the stack
procedures. Extra arithmetic alone covered every
Python procedure the combined bank could recover.
It found additional ones in both domains.

| Source of quantities | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Fixed | 28.23% | 30.16% | 25.00% |
| Learned | 35.75% | 47.62% | 43.75% |
| Fixed plus learned | 45.16% | 47.62% | 46.88% |
| Same size, arithmetic on fixed summaries | 37.90% | 55.56% | 51.56% |
| Same size, random fixed compositions | 32.80% | 40.21% | 38.54% |
| All the fixed transformations | 40.32% | 55.56% | 51.56% |

| Distinct arithmetic candidates vs fixed plus learned | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Same size, arithmetic | 75.09% | 79.69% | 80.39% |
| Same size, random | 85.25% | 83.95% | 84.15% |
| All the fixed transformations | 379.03% | 198.49% | 199.93% |

* On stack, fixed plus learned exclusively recovered
  12.10% of teachers against 4.84% exclusive to the
  same size arithmetic control. Even uncapped, the
  corresponding figures were 10.48% and 5.65%.
  The joint bank recovered 0.27 percentage points
  less than before with the same proposals on new
  test streams. Agreement on short examples does
  not imply the computation will always work.
* The fixed transformations include rounding, shifts,
  small multiples and divisors, squaring, absolute
  value and remainders. Random selection draws from
  one-step compositions of the original fixed features.
  Every bank can use a final arithmetic operation.
  Questions and raw features for arithmetic composition
  come from the same panels as the previous test.
  The original fitted expressions matched exactly.
* These banks take different amounts of time and
  memory to prepare. No claim of equal compute.
  Future comparisons should include arithmetic
  expansion as a minimum control. A useful learned
  library would have to earn its cost in the new
  environment.

See `launch/wne.py`, `launch/wnecheck.py`,
`wne-frozen.json`, `wne-results.json`,
`wne-freeze.log` and `wne-validate.log`.
2026-12-27 Pacific.

## Before teaching a procedure how its answer changes

The [readout](#simple-arithmetic-accounts-for-all-transfer-to-python)
tried to reproduce a program from the answers of other
programs running on the same input. Imagine a routine
that adds each new running maximum to a total. The
current maximum cannot tell us that total, but it
tells us **how much to add**. Can a pupil acquire a
new streaming algorithm by learning a small change
to make to its own previous answer?

This takes inspiration from [derivatives of
computations](https://inc-lc.github.io/resources/pldi14-ilc-author-final.pdf).
The learner sees no source code. It has to infer
the change from examples and maintain a new scalar.
Unlike [summaries based on nearby items](traced-learning-local-changes.md),
it can observe states that depend on an entire prefix.

* Use the same scalar target programs, stack exclusions
  and Python transfer as the feature comparison above.
  Include every teacher. Use its identification panel
  with every nonempty prefix and all single items in
  the domain. Ask each target the same questions in
  every condition. If a teacher fails to answer any,
  reject the replacement. For the first item allow
  the same lookup table of its answers in every method.
  No more teacher calls in the learned procedure.
* Try a single arithmetic expression of the previous
  study, adding equality and less than. Fit on every
  subsequent transition. Offer the original fixed
  features, fixed plus learned, and the earlier fixed
  arithmetic expansion matched for distinct features
  on that earlier panel. Check which features are
  distinct now. Try reading the incoming state alone,
  also the state before the new item, and both plus
  the answer on the new item alone. Compare predicting
  the answer directly to predicting the increment
  and adding it to the previous answer. Also try a
  single operation on the previous answer and a
  current or previous feature or the answer for
  the new item. Prefer direct readout, that single
  operation, then addition of a predicted change.
  Include a fixed baseline using only constants, the
  incoming item and the teacher's answer on it.
* Compare the contribution of the last option beyond
  the first two using the same inputs. Compare to
  omitting the current states to check reliance on new
  calls. Hold each decision fixed before testing free
  rollout at every prefix on fresh ordinary, constant
  and alternating streams. Require complete agreement
  for recovery, including defined teacher responses.
  Include a separate accounting of rejections due to
  teacher failures. Audit the resulting updates against
  the teaching observations. Compare within the same
  partitions, keeping repetitions together.
* Predict at least three points of extra recovery
  from learning the increment in one domain, with
  98% agreement on new acceptances. Require at least
  three points over the expanded fixed bank to claim
  useful transfer from other programs. If arithmetic
  explains the gain, identify the effective summary
  before trying more complex programs. Only consider
  a speed comparison for a reliable gain. No claim
  on synthesis tasks. No dev or locked test. Prefix
  `d28eh` under `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Predicting increments recovers more text routines

![Learning a change from old state and the incoming item](../reports/learning-value-20261221/learning-an-increment.png)

**On text, predicting a change added 6.25 points of
recovery with simple features.** The learner first
tried to read out the answer with one instruction,
then tried an instruction involving the previous
answer. When neither worked, it learned how much to
add. Extra text proposals passed 100% of fresh checks.
Precision over the entire accepted set was only
84.40%. Keep this distinction before considering
any use as a replacement.

| Available summaries | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Item, its response and constants | 40.32% | 33.33% | 38.54% |
| Simple features, before predicting a change | 52.42% | 46.03% | 55.73% |
| Simple features with changes | 56.45% | 48.41% | 61.98% |
| Also learned features | 59.41% | 52.38% | 65.10% |
| Instead add arithmetic features | 62.10% | 55.56% | 67.71% |

* **The new rules were mostly simple.** On text,
  75.00% of the additional updates in the simple
  model used just length, parity or a constant
  increment. For example, multiply the previous
  length by its low bit and add the product. Another
  rule added one plus the response to the new item
  alone, correcting a constant offset. Try this
  latter idea in the [replacement test](traced-testing-replacements.md#before-changing-the-lengths-and-the-competing-programs).
* **No evidence for the learned summaries beyond
  arithmetic.** The learned bank lost to arithmetic
  on all three populations. They had been matched
  for distinct features on the earlier panel. On
  the new transitions the learned banks had 2.43%
  to 3.83% fewer distinct combined before and after
  columns. Removing the new states from the simple
  learner reduced recovery to 47.58%, 38.89% and
  47.92% respectively.
* Only 83.33% of new stack proposals and 100% of
  new numeric proposals passed with simple features.
  The numeric gain was 2.38 points. Reference answers
  were missing somewhere in fresh checks for 15.32%
  on stack, 1.59% on numbers and 0.00% on text.
  Those procedures stay in the denominator. No
  whole-service speed claim. First test whether a
  learner can select reliable replacements among
  all procedures. Repetitions share target programs.

Verified free rollout on identification prefixes,
then evaluated the frozen decisions on fresh streams.
The initial synthetic check incorrectly assumed that
adding the running maximum requires the extra
instruction. The ordinary update can already add
it. Corrected that check and used a running maximum
times the incoming item as the harder check before
running any study fits.

See `d28eh-frozen.json`, `d28eh-results.json`,
`d28eh.log`, `d28ehfix.log`, `launch/d28ehfix.py`,
`launch/d28ehexpr.py` and `launch/wne.py`.
2026-12-29 Pacific.
