# What solutions did the chart discard by merging programs?

## Before collecting alternatives, 2026-12-21 Pacific

[Looking beyond the first solution](traced-behavioural-evidence.md)
mostly recovers other ways to reach the final goal. Meanwhile
the search merges intermediate computations if their results
on the shown examples are identical. See the discussion of
observational equivalence in [Probe](https://arxiv.org/abs/2010.08663).
This saves work in further expansion, yet two representatives
can disagree on future inputs.

Retain the first few alternative expressions for a column
**without expanding them**. A chosen expression can then be
substituted into the final answer. Each substitution gives
a candidate that may be absent even from a much longer
enumeration. We can learn about the choice of representative
separately from the decision to expand a search node.

* Use the corrected price model and lifts, 10% joins, delayed
  evaluation and cached calls at 50k on tune and held-out
  mining groups. Each mining policy was trained with the
  evaluation groups excluded. Keep up to eight distinct
  replacements per retained fragment in first-seen order
  within a bounded store. Require equal values on every
  shown example. Report a smaller prefix too. Substitute
  at one non-root node of the solution, including input
  copies, with a limit of 64 alternatives. Retained
  syntax may also be shared across positions. Check
  original search path, work and grade parity. Independently
  grade each candidate including the whole program fuel
  check. Missing or ungraded data are incomplete.
* First test an oracle that always chooses a correct
  candidate if present. Predict at least three percentage
  points potential gain on the pooled mining groups,
  at least two at 4+ and positive on tune. The oracle
  observes grades and is only an upper bound. A limited
  store could make it too pessimistic about the effect of
  merging. Therefore also try replacing a single call with
  any same-arity operation or compatible copy at the same
  position, including the root, subject to the same
  VM constraints. Try the latter separately if merging
  falls short. Use at most 4096 such proposals per fit
  and still keep at most 64 distinct candidates.
* If either screen passes, fit a conservative preference
  using only mining examples. Compare candidate cost,
  edit and operator, input dependency, local context and
  the original solution. Include a task-independent
  choice, first fit and the best earlier comparison as
  controls. Actual deployment must include generation,
  choosing and validation in CPU, elapsed and attempt
  limits. Require a point gain at a covered budget
  with positive change at 4+ and a lead over the simple
  control on tune. Include a cheaper control with up to
  twice the attempts in increments of 25%, 50% and
  100% where necessary. Require independent grouped
  confirmation in fresh folds before a dev comparison.
  No locked test or world eval.

Evidence and exploratory code under
`checkpoints/learning-value-20261221/` in the main checkout.

## Equal columns hide some better programs

Replaying saved alternatives gives little room for a
selector, even one that knew when the original was wrong.
At 50k the program, work and independent grade agree
with ordinary search on 100% of the original paths.
Replacement was possible on 53.29% of held-out mining
problems. On 37.17% a column in the chart ran out of
space for alternatives, the store filled on 0.05% and the
answer limit affected 0.58%. Every retained replacement
fits the visible examples on replay.

| Choice with perfect information | Tune gain | Excluded groups | 4+ on excluded groups | Risk on excluded groups |
|---|---:|---:|---:|---:|
| First replacement per column | +0.34 pp | +1.02 pp | +1.69 pp | 9.45% |
| Up to eight | +0.34 pp | +1.51 pp | +2.67 pp | 19.09% |
| Change any one operation | +1.72 pp | +1.90 pp | +1.69 pp | 6.97% |

Gains are percentage points. Risk is the share where some
replacement would lose a correct answer. The first two rows
use the same value at the replaced node. Changing a single
operation, including the root, may change any value except
the final answer. It failed to match 0.90% of returned
originals on the visible inputs when screening **whole
programs** under a fuel cap intended for individual calls.
All surviving proposals passed separate grading, but the
screen may omit candidates. Repeat that row with a larger
private screening allowance before ruling it out. The first
two rows fall short of the three-point bar.

See `launch/{shadow.py,shadow-src/,shade.py,shadow-sh.sh,editops.py,edits-src/}`,
`sh-oracle.json`, `audit-sh{t,0,1,2}.json`,
`se-oracle.{log,json}` and `se{t,0,1,2}.graded.jsonl`.

## Resolving the screening discrepancy

Increasing the allowable fuel for a whole candidate from
2048 to 65535 in the private screen brings replay agreement
on the originals to **100%**. Agreement on proposed fits
also holds at 100%, with no truncation. The official grader
is unchanged. The correction raises the same-arity ceiling
to **1.95 points** on excluded groups and 1.83 at 4+.
On tune it remains 1.72 points overall, 0.88 at 4+.
Replacement becomes possible on 37.31% of excluded problems.
It remains possible to lose a correct answer on 6.97%.
Other native value and execution bounds still apply.
Neither screen clears the three-point threshold. Drop
the selection experiment. A failed directory setup wrote
no results before the repeat. See
`launch/{alternate-sw.sh,editwide.py,edits-more-src/}`,
`sw-oracle.{log,json}` and `sw{t,0,1,2}.graded.jsonl`.

## Before growing or shrinking a plausible solution

Replacing an operation leaves the shape and
input dependencies of a computation nearly
fixed. A spurious solution can be missing an
operation entirely. Measure how much a local
search around the first plausible solution
can recover before training a judge.

* Start from the [reproduced original](traced-learning-from-possible-answers.md#targeting-exploration-by-the-hypothetical-update-did-not-help)
  at 100k, each deployment on training sources
  excluded from its own practice. Keep every
  request in the denominator. Preserve blanks
  and answers outside the ordinary expression
  language such as special indexed and affine
  answers. Verify expansion against the
  original submitted program.
* At any node including an input or the root,
  insert a unary operation above that node, or
  a binary operation with an extra read of
  any input in either position. Also delete
  a call by keeping one child. Compare with
  swapping a call or read for one with the same
  arity, as above. Deduplicate expanded programs.
  For each family try up to 4096 edits in
  increasing change in predicted price and
  retain the first 64 fits. Check exposure
  after 32 and 256 attempts too. A change in
  price counts every inserted and removed
  action, including reads. No tuning on dev.
* Generate on shown examples alone, using
  the [wider screening allowance](#resolving-the-screening-discrepancy).
  Freeze candidate lists before revealing
  grades. Check that every screened original
  and every retained candidate fits the
  shown examples, then grade independently,
  including fuel. Report the chance of a
  possible repair and of breaking a correct
  answer on all requests, 4+ and by family.
  Neither figure measures actual choice.
* Predict that growth can reach at least
  one additional percentage point beyond
  replacement. Study selection if the union
  can repair at least 3 points with 2 points
  at 4+, or 2 points within 256 attempts per
  family with less than 10% of all requests
  at risk. Otherwise keep the first program
  and document where the limit lies. Prefix
  `d28on`. No dev or locked test.
  2026-12-30 Pacific.

## Adding a missing operation exposes more possible repairs

![Where a local edit can help or harm](../reports/learning-value-20261221/which-edits-can-repair-a-solution.png)

**There is room for a judge, with ten times
as much room for mistakes.** Starting from
76.57% correct, perfect selection among all
the local edits could recover 5.31 percentage
points overall and 6.18 at 4+. Keeping an
extra input or inserting a unary call made
2.92 points possible beyond substitution.
An edit passing the visible examples could
also spoil a success on 53.73% of requests.
No selection rule gets to observe these
grades at deployment.

| Change | Possible repair | Possible loss | 4+ repair | 4+ loss |
|---|---:|---:|---:|---:|
| Swap operation or read | 2.39% | 6.97% | 2.39% | 8.29% |
| Insert unary operation | 2.34% | 37.75% | 3.65% | 35.67% |
| Insert binary operation and read | 2.63% | 39.06% | 2.67% | 26.40% |
| Remove a call | 0.00% | 0.00% | 0.00% | 0.00% |
| Either insertion | 4.29% | 53.19% | 5.48% | 43.96% |
| Any | 5.31% | 53.73% | 6.18% | 44.52% |

* **Start with substitutions.** Within 32
  attempts per edit family these had 1.51%
  repairs and 1.85% risk. All edits together
  had 2.87% and 15.64%. At 256 these became
  4.43% and 44.62%. Mere existence of an
  alternative is uninformative. In the full
  comparison every ordinary solution had
  at least one accepted edit. No deletion
  reached the goal.
* All shares are of the full indicated
  workload. Preserved 5.46% blanks and
  1.85% special submissions without editing.
  On the rest, the edit or fit cap affected
  11.46% of unary and 5.31% of binary
  additions. The ceiling applies to retained
  programs. Generation deduplicates within
  family. Overlapping opportunities across
  families count once in the union.
* Verified source exclusions, price model
  and expansion of the original paths, and
  tested edits on a small tree. Generated
  candidates from shown examples alone and
  froze each fold before grading any. All
  originals matched the prior scores and
  all retained candidates passed the shown
  inputs in the independent grader. No time
  comparison, dev or test.
* Registration `ab0a936f`. Under
  `checkpoints/learning-value-20261221/` see
  `d28on-frozen.json`, `d28on-results.json`,
  `d28on.log`, `d28onscore.log`,
  `launch/d28ongrid.py`, `launch/d28onedit.py`,
  `launch/d28onscore.py`, `launch/editwide.py`
  and the screen in `launch/edits-more-src/`.
  2026-12-30 Pacific.

## Before teaching a judge on edits of its own practice programs

Does a repair on an ordinary search teach
the solver which changes to make after
it has learned new functions? A lesson
is a comparison between two complete
solutions to the same displayed request.
A verifier during practice can tell us
when exactly one generalizes. A weak
opponent or an easily recognized change
in program length could give a misleading
sense of progress.

* Generate the same edits on fixed-menu,
  fixed-price practice at 100k, before
  learning. Use the archived submissions,
  successful or wrong. Use up to 256
  attempts and the first 16 fitting edits
  per family ordered by price change.
  Use the original menu and read prices.
  Check agreement across archived runs,
  retain the source exclusions in fitting,
  freeze options and independently grade
  them. No evaluation programs or choices
  in practice.
* For each held-out training fold learn
  a regularized binary preference on
  comparisons from other sources. Use
  only decisive comparisons in the main
  fit. Within each request give them
  equal shares of one vote. Use a logistic
  model with a bias and penalty 16 on
  standardized features, no penalty on
  the bias. Include change in expanded
  primitive counts, depth and position,
  family, program lengths, price change,
  input coverage and features of the
  displayed task. No specific new name
  is shared across folds.
* Compare features of the edit without
  the task or operation counts, adding
  counts alone, adding the task alone,
  and the full model. Contrast learning
  from decisive comparisons with predicting
  net gain by ridge on all comparisons
  including ties. Check a fixed rule using
  the cheapest edit if strictly cheaper,
  and choice by unconditional repair rate
  per family. For the learned rules make
  the best predicted change only on positive
  net advantage. On the logistic fit also
  report requiring odds above three.
* Primary screen on [the frozen alternatives](#adding-a-missing-operation-exposes-more-possible-repairs)
  is the full logistic rule on substitutions
  within 32 attempts. Also allow additions
  and extend to 256, keeping the same cap
  on accepted alternatives as in practice.
  Freeze choices before loading the archived
  evaluation grades. Include all requests.
  Compare swaps, repairs, spoils, solves and
  wrong answers. Check the expansion, scores
  and source isolation. No tuning on dev.
* Expect a gain from the cheap substitutions,
  and more mistakes with additions. Advance
  for at least 0.50 points overall, positive
  source-paired lower 95% bounds against the
  original and the cheap fixed rule, a gain
  at 4+ and no increase in wrong answers.
  Real training and selection costs would
  still have to be paid before any dev run.
  Prefix `d28op`. 2026-12-30 Pacific.

## A judge of single edits barely changes the solve rate

![Learned selection on the same price-ordered edits](../reports/learning-value-20261221/learning-to-select-a-repair.png)

**Keep the original.** On excluded training
sources, the full judge used substitutions
to lift 76.57% to 76.67%, +0.10 points
[−0.35, +0.54] against either keeping the
first answer or preferring a cheaper one.
At 4+ it went from 63.06% to 63.34%.
Allowing insertions at the same limit per
family reduced the overall rate to 76.38%.
The extra choices defeat the small advantage
even before accounting for compute.

| Features or rule | Solved | 4+ | Wrong | Repaired | Spoiled |
|---|---:|---:|---:|---:|---:|
| Keep first, cheaper only or rate by family | 76.57% | 63.06% | 17.97% | 0.00% | 0.00% |
| Edit | 76.81% | 62.92% | 17.73% | 0.44% | 0.19% |
| Edit + expanded counts | 76.91% | 63.06% | 17.63% | 0.78% | 0.44% |
| Edit + task | 76.52% | 62.92% | 18.02% | 0.44% | 0.49% |
| All | 76.67% | 63.34% | 17.88% | 0.58% | 0.49% |
| All, stricter odds | 76.52% | 62.92% | 18.02% | 0.19% | 0.24% |
| All, fit ties too | 76.47% | 63.06% | 18.07% | 0.19% | 0.29% |

* The table limits substitutions to 32
  attempts. Repairs and spoils are shares
  of all requests. The strongest row gained
  0.34 points [−0.10, +0.80] with no gain
  at 4+. Increasing the limit to 256 for
  the full judge gave 76.42% with swaps,
  76.18% allowing growth. The latter fixed
  0.73% and spoiled 1.12%. Fitting ties
  there gave 75.35%.
* Only 7.91% to 9.30% of the decisive
  practice weight favored a change. In this
  additive model task features can affect
  willingness to change but cannot rank two
  alternatives to the same answer. A useful
  comparison should say something different
  about each candidate on that request.
* Verified the agreement of ordinary
  practice runs, the expanded programs,
  scores before and after saving, source
  exclusions and decisions on reload.
  Selection used the frozen options. Grades
  came from the earlier independent replay
  after choices were saved. No dev, locked
  test or live cost comparison.
* Registration `1f793b24`. Under
  `checkpoints/learning-value-20261221/`,
  `launch/d28opteach.py` stopped on an
  absent field on blanks before generating
  the lessons (`d28op.log`). See
  `launch/d28oppractice.py`, `d28oppractice.log`,
  `d28op-frozen.json`, `d28op-lessons.json`,
  `launch/d28opmodel.py`, `launch/d28opfit.py`,
  `d28opfit.log`, `d28op-decisions.json`,
  `launch/d28opscore.py`, `d28opscore.log`
  and `d28op-results.json`. 2026-12-30 Pacific.

## Before comparing how an edit responds to new inputs

A proposed change and the original program
agree on every example. Does one preserve
the **relationships** in the question better
on unseen inputs? [A judge of first errors](traced-predicting-new-examples.md#first-errors-teach-a-preference-for-later-answers)
learned a preference for later solutions.
Here both training and selection use edits
of an actual submission, including those
that break a correct answer.

* Keep the previous protocol, sources, labels,
  grade isolation and frozen candidates. Make
  up to 16 distinct new inputs by interleaving
  changes of an integer or list and replacements
  of a single argument by a shown value in that
  position. Neither teacher nor private examples
  are available. Check the bounded probe on the
  public examples. Refuse to switch on the new
  evidence if either fails there or if no probe
  yields two distinct concrete answers. Also
  check restricting to the first four probes.
* Describe each answer and its relation to the
  arguments with the ordinary policy features.
  Compare with the demonstrated relations using
  absolute deviation from their mean and departure
  from their range. Compare the amount of change
  from the original example as well. Take the
  **difference** of the summaries of the two
  candidates over separating probes only. Check
  sign reversal. Fit on decisive, observable
  practice edits using the same task weighting
  and regularization. No labels on new inputs.
* Primary test adds these differences to edit
  and expanded operation counts for substitutions
  within 32 attempts. Compare the same counts
  without behavior, filtering and retraining on
  observable changes only, adding the output
  description alone, and using behavior alone.
  Include a negative control reversing the
  behavioral signs at random in practice.
  Also check all edits and the 256 window.
  Report what share of potential gains and
  losses the disagreements expose.
* Expect an improvement over counts for
  substitutions. Require at least 0.50 points
  overall with a positive change at 4+, no
  increase in wrong answers, positive lower
  source-paired 95% bounds against the first
  answer and counts, and improvement over
  filtered counts and random signs. Only
  then price the extra edits, probes, grading
  and fitting. No dev or locked test.
  Prefix `d28oq`. 2026-12-30 Pacific.

## Seeing a disagreement still leaves the choice unresolved

![Visibility of repairs and outcomes of the behavioral judges](../reports/learning-value-20261221/which-disagreements-could-repair-a-program.png)

**Keep the first answer and stop extending
this judge.** The new inputs revealed 74.19%
of possible repairs by cheap substitution and
81.58% of possible losses. Comparing how the
two programs responded yielded 76.52%,
−0.05 points [−0.34, +0.24] versus keeping
the first, and −0.39 [−0.88, +0.10] versus
using the edit and operation counts.

| Choice within 32 substitution attempts | Solved | 4+ | Wrong | Repaired | Spoiled |
|---|---:|---:|---:|---:|---:|
| First answer | 76.57% | 63.06% | 17.97% | 0.00% | 0.00% |
| Edit and counts | 76.91% | 63.06% | 17.63% | 0.78% | 0.44% |
| Require a disagreement too | 76.77% | 62.92% | 17.78% | 0.49% | 0.29% |
| Refit on disagreements | 76.67% | 63.20% | 17.88% | 0.15% | 0.05% |
| Also compare output properties | 76.67% | 63.20% | 17.88% | 0.19% | 0.10% |
| Behavior alone | 76.62% | 63.06% | 17.92% | 0.05% | 0.00% |
| Edit, counts and behavior | 76.52% | 62.92% | 18.02% | 0.24% | 0.29% |
| Randomize behavioral signs in practice | 76.72% | 63.06% | 17.83% | 0.24% | 0.10% |

* Repairs and spoils are shares of all
  requests. A perfect judge restricted to
  visible disagreements could have repaired
  1.12%. Using only the first four probes
  exposed 54.84% of the possible repairs
  and 55.26% of the possible losses. The
  full model with this restriction tied the
  first answer at 76.57%.
* Allowing insertions gave 76.04% with
  behavioral evidence. Increasing attempts
  to 256 gave 76.38% with substitutions,
  75.60% with all edits, −0.97 points
  [−1.54, −0.44] against keeping the first.
  These menus retain up to 16 fits per family.
  The ceiling in the [earlier audit](#adding-a-missing-operation-exposes-more-possible-repairs)
  also included later fits.
* Changed integer leaves and list membership
  or order, and exchanged one argument between
  examples. Asked both programs the same
  questions. Checked concrete replies on all
  shown inputs. Refusals precluded switching
  on new evidence. Confirmed feature sign
  reversal, source separation, scorer reload,
  eligibility of every selection and parity
  with the earlier counts-only decisions.
  Froze choices before joining replayed grades.
  No deployment cost comparison, dev or test.
* Registration `e1ace889`. Under
  `checkpoints/learning-value-20261221/` see
  `d28oq.log`, `d28oq-features.json`,
  `d28oqfit.log`, `d28oq-decisions.json`,
  `d28oqscore.log`, `d28oq-results.json`,
  `launch/d28oqgrid.py`, `launch/d28oqcore.py`,
  `launch/d28oqfit.py`, `launch/d28oqmodel.py`
  and `launch/d28oqscore.py`. 2026-12-30 Pacific.

## Before using a verified edit to teach the next search

The [chooser](#seeing-a-disagreement-still-leaves-the-choice-unresolved)
failed. During practice the solver can
ask its verifier. If changing one call
fixes a wrong answer, should the next
search learn the whole solution, or focus
on what changed?

* Keep the same fixed-search 100k practice,
  verified early exits, excluded source
  folds, library and stopping rule as
  [retrying on other examples](traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs).
  Teach only from verified original answers
  and the [practice edits](#a-judge-of-single-edits-barely-changes-the-solve-rate)
  of wrong original answers. A failed
  practice program already fits the shown
  examples. Start with a substitution, then
  unary insertion, binary insertion and
  deletion. Take the first verified choice
  in that order, with the same 256 attempts
  and 16 fits per family. Preserve the
  original problem as input to the learner.
* Primary comparison teaches whole repaired
  programs. Also try only the first 32
  attempts per family, and using repairs
  in library selection too. With the original
  library, recode both paths and separately
  teach only the positive difference in call
  counts. Compare to the common counts alone
  and to the whole computation obtained by
  the [diverse retry](traced-teaching-with-fewer-examples.md#before-paying-for-a-second-exam-inside-one-practice-job).
  Preserve absolute count weights, fit with
  the ordinary PCG learner at penalty 16.
  Measure overlap and gains from taking the
  retry where editing fails. Recheck program
  reconstruction and teacher grades.
* Use combined search at 100k and 200k on
  every excluded training fold. Reproduce the
  first-answer and retry controls. Include
  all questions. Pair by generating source,
  averaging the limits. Compare changes in
  solves, 4+ and wrong submissions, and the
  amount of practice covered. The comparison
  is about transfer at a fixed deployment
  limit. It does not pay the practice or
  verification bill yet.
* Expect whole repairs to improve over ordinary
  practice, especially for longer answers.
  Advance a repair rule for paid comparison
  for at least 0.50 points gained on average,
  a positive 95% lower bound over ordinary,
  positive 4+, no increase in wrong answers
  and no loss at either limit. Require
  improvement over retrying on other examples
  before attributing value to the edit route.
  No dev or locked test. Prefix `d28os`.
  2026-12-30 Pacific.

## More verified repairs improve practice but not transfer

![Practice and transfer after verified edits](../reports/learning-value-20261221/using-the-verified-edit-as-a-lesson.png)

**Keep ordinary practice.** Local repairs
lifted verified practice from 70.04% to
74.09%. Teaching those whole programs gave
76.91% on new sources against 76.94%,
−0.02 points [−0.63, +0.58]. On longer
programs the change was −0.70 [−1.96, +0.49].
Even the extra coverage of combining two
different sources of correction failed to
improve the next search.

| Lesson | Practice | Solved | 4+ | Wrong |
|---|---:|---:|---:|---:|
| Ordinary | 70.04% | 76.94% | 63.97% | 18.14% |
| Within 32 attempts | 72.14% | 76.96% | 63.76% | 18.19% |
| Whole repair | 74.09% | 76.91% | 63.27% | 18.24% |
| Rebuild library too | 74.09% | 77.08% | 63.55% | 18.17% |
| Added calls only | 74.09% | 76.86% | 63.41% | 18.17% |
| Retained calls only | 74.09% | 76.74% | 63.06% | 18.36% |
| Retry on different examples | 73.50% | 77.28% | 63.69% | 17.78% |
| Edit, then retry if still wrong | 76.47% | 76.96% | 63.06% | 18.22% |

* Substitutions supplied 1.56% of all
  practice requests, unary additions 1.36%,
  and binary additions with a read 1.12%.
  The retry also solved 26.51% of the ones
  editing solved. At 4+ the overlap fell to
  2.56%. Combining the two lifted verified
  coverage there from 52.11% to 59.27%.
* Added calls were the positive change in
  the counts after compression and made up
  36.67% of the priced calls in repairs.
  The rest also occurred in the rejected
  program. Neither group alone improved
  transfer. For the retained calls alone
  the change at 4+ was −0.91 [−1.83, −0.07].
* Used the caller's original examples to
  set prices, preserving the early stopping
  model. Replayed the verified changes,
  recomputed the fits, checked every recoded
  tree and independently regraded deployments.
  Reproduced original rows at both limits
  and the [retry](traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs)
  at 200k. Averages over 100k and 200k,
  differences before rounding, 95% intervals
  paired by source. These limits exclude
  the practice cost. No live budget trial,
  dev or locked test.
* Registration `244b6f5a`. Under
  `checkpoints/learning-value-20261221/`
  see `d28op-lessons.json`, `d28ni-training.json`,
  `d28os-results.json`, `d28os.log`,
  `d28os-cells.log`, `launch/d28osgrid.py`,
  `launch/d28nogrid.py`, `launch/d28nigrid.py`
  and `launch/d28nipilot.py`. 2026-12-30 Pacific.

## Before learning which substitutions recur

Does one repair teach another independently
generated request? The [edit predictor](#a-judge-of-single-edits-barely-changes-the-solve-rate)
can prefer one operation to another through
separate token weights. It cannot remember a
preference *specific to the competing pair*.
An operation could be a good substitute for
one rival and a poor substitute for another
even if they have the same overall record.

* Keep the archived substitutions on fixed
  100k practice and the combined 100k search
  on excluded sources. Keep at most the
  earliest 16 fits within 256 substitution
  attempts. For each expanded program pair,
  remove the common prefix and suffix. The
  two remaining strings are the competing
  implementations. No learned names or
  private examples at inference.
* For each decisive practice comparison,
  direct a vote from the unsuccessful string
  to the successful one. Split one unit
  equally across decisive comparisons of the
  same request. Fit the sign of the preference
  by ridge regression. Predict the difference
  between strengths of the two strings plus
  an adjustment specific to the pair, with
  opposite signs in opposite directions. Use
  unit penalty on each weight. Compare the
  same fit with the pair removed, with only
  the pair and with random vote directions
  (seed 391512). Also compare taking the
  first favorable observed majority with ties
  retaining the original. Check reversal
  symmetry and a cycle that separate scores
  cannot fit.
* Freeze the best strictly favorable proposal
  per request before loading the independent
  evaluation grades. Compare retaining the
  first submission, the previous edit and
  count predictor and requiring an observed
  decisive pair. Include the original with
  all abstentions and misses. Measure the
  share of possible repairs with a previously
  observed comparison, a previously observed
  endpoint and a path of comparisons linking
  both implementations. Report possible
  losses on the same basis.
* Primary screen uses 32 attempts. Also check
  256. Expect the pair term to reduce spoils
  at the cost of fewer repairs. To advance to
  paid search require at least 0.50 points
  overall, a positive change at 4+, no more
  mistakes, positive source-paired lower 95%
  bounds over the first answer and separate
  strengths, and improvement over random
  directions and the old count predictor.
  Treat less than 0.50 points of ideal gain
  on previously seen pairs at both limits as
  a reason to stop direct memorization even
  with a perfect judge. No dev or locked test.
  Prefix `d28ow`. 2026-12-30 Pacific.

## Most useful substitutions have no earlier direct comparison

![Which repairs recur across sources and which help when selected](../reports/learning-value-20261221/recurring-substitutions.png)

**Do not pay to remember specific pairs.**
The additional pair term gave 76.91% on
excluded sources, +0.34 points [−0.05, +0.78]
over the first submission and −0.05 points
[−0.15, 0.00] against separate strengths.
It matched the earlier count predictor.
At 4+ it left the first score unchanged.

| Within 32 attempts | Solved | 4+ | Wrong | Repaired | Spoiled |
|---|---:|---:|---:|---:|---:|
| First answer | 76.57% | 63.06% | 17.97% | 0.00% | 0.00% |
| Edit and counts | 76.91% | 63.06% | 17.63% | 0.78% | 0.44% |
| Separate strengths | 76.96% | 63.06% | 17.58% | 0.63% | 0.24% |
| Specific pair only | 76.62% | 62.92% | 17.92% | 0.29% | 0.24% |
| Both | 76.91% | 63.06% | 17.63% | 0.63% | 0.29% |
| Random vote directions | 76.72% | 62.92% | 17.83% | 0.49% | 0.34% |

* **The hard cases require transfer.** At
  the short limit, prior decisive comparisons
  included 38.71% of possible repairs and
  31.58% of possible spoils. At 4+ none of
  the repairs even had both alternatives
  previously observed in distinct comparisons.
  A perfect judge had 0.84 points of possible
  gain there. The key uses expanded
  strings with a common prefix and suffix
  removed, so equivalent code in a different
  form could look new.
* Within 256 attempts, previously compared
  pairs could repair 0.73% of all requests
  or spoil 2.63%. At 4+ the corresponding
  shares were 0.14% and 2.25%. Coverage alone did
  not trigger the 0.50 point stopping rule.
  Actual selection with both terms reached
  76.77% and 62.92% at 4+. Separate scores
  reached 76.86% and 62.92%. The first
  favorable majority matched pair-only solve
  rates at both limits. Requiring direct
  evidence with both terms reached 76.62%
  and 76.47% respectively.
* Verified antisymmetry, a cyclic preference,
  disjoint practice sources, normal equations,
  first submissions, earlier count decisions
  and replayed costs in attempts for the
  selected substitutions. Froze decisions before
  looking up independent grades. No deployment
  clocks, dev or locked test. Registration
  `314b7270`. See
  `checkpoints/learning-value-20261221/` for
  `d28ow.log`, `d28ow-decisions.json`,
  `d28owscore.log`, `d28ow-results.json`,
  `launch/d28owcore.py`, `launch/d28owgrid.py`,
  `launch/d28owscore.py` and
  `launch/d28opfit.py`. 2026-12-30 Pacific.
