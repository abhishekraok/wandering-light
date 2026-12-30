# How much can the solver learn by asking for just one check?

## Before measuring the value of a question

A solver that tests its whole answer against an
external source can [learn from corrections](traced-learning-from-corrections.md).
A solver that can only [test itself](traced-counterexample-teacher.md#cheaper-practice-explains-most-of-the-gain-from-internal-tests)
has only the information in the original request.
Suppose the environment offers new inputs, and the
learner can ask for **one output**. Does it know
which one would expose a mistake? Does asking pay
for itself on different requests?

Use the idea of [selecting informative inputs](https://arxiv.org/abs/2006.12638).
The learner here has only a single hypothesis. Look
for an input on which that hypothesis would have to
do something unlike what it did in the examples.
Diversity is cheap. An alternative is to test where
the *predicted* response falls outside prior experience.
Neither measures information gain directly.

* Only for training on the mining split, offer the
  inputs from additional training pairs, with their
  labels concealed. Start from the actual first fits
  of the ID-only, [25k ungraded learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  Use all the existing orders. Replay independently
  against the original training grade. Check **all**
  potential choices separately for this diagnostic.
  No selection on tune, dev or locked test.
* On each submitted answer choose the most novel
  input by distance to its nearest shown example.
  Use one minus Jaccard overlap of consecutive pairs
  of characters with boundaries on the serialized
  input. As a control try the longest input and the
  first input in the original file. Use the mean over
  all choices as the exact expected return for a
  random choice.
* Also try the response. First look for an input on
  which the submitted program fails to run or produce
  one result. Otherwise choose maximum distance of
  the **output** from the nearest demonstrated one.
  Try average input and output distance too. Break
  ties by starting order in the list. Use actual
  execution and charge for it if this proceeds.
  Report how many errors the learner can tell without
  any further labels purely because the program fails
  on an unlabelled input.
* Predict a single random check catches at least 50%
  of erroneous submissions, and novelty on either
  side adds five points to recall. Check against the
  longest input too. Keep the cheapest method among
  those meeting the recall gain, favoring input over
  output and a single ordering over combining them.
  Test a single check in practice if it catches at
  least half of errors. Require more than 90% of the
  value of complete checking to recommend replacing
  it on detection alone. Report the fraction of
  additional labels actually requested. A better
  error detector still needs a test on later requests.
  Prefix `qax` in `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-27 Pacific.

### Before trying a single answer during practice

If a single question passes the detection test above,
teach on the training mining split and check subsequent
performance on training tune. Start at 25k per practice
request, growing functions and learning prices. Keep
the original visible pairs for estimating the policy
context. Apply the intervention while solving each
request. Never send a solution program or the
correctness of a new fit back to the pupil after
spending its one question.

* Compare no teacher, asking a uniformly random
  question **after** finding a program, asking it
  **before** starting, using it only to discard wrong
  answers, and accepting corrections until the answer
  passes every additional check. For the last method,
  count distinct labels actually consulted, including
  labels of correct proposals. For every correction,
  restart with the extra pair and only the remaining
  attempts. Stop if those run out. Keep the original
  policy for this task. The random choice is seeded by
  order and request. If novelty passes, add the best
  qualifying chooser to the after-fit comparison.
* Measure the cost of asking, including loading
  the private training pool in the arms that use it.
  Audit each request and all the replies separately
  after the practice runs. Verify every learned policy.
  Read the fraction of available training labels
  requested, the share of practice with a correct
  example to learn from, and solves on training tune
  at 100k (primary) and 10k. Measure wrong answers
  too. Fresh timing in each cell. No GPU or network
  query.
* I expect asking after finding a program to save
  over 75% of labels compared with full checking,
  to gain at least five points of correct practice
  answers over no teacher and to retain at least 75%
  of the increase in correct answers from full
  checking. Consider an excluded-source comparison
  for transfer if it also gains 0.50 points or more
  over no teacher at 100k, with a gain on 4+ and a
  positive change at 10k. Compare against the controls
  before crediting interaction. If it fails on transfer,
  consider a direct test of the efficiency of teaching
  the current requests. Prefix `qal` in the same
  directory. 2026-12-27 Pacific.

## One check catches most errors and still misses many

On the existing practice traces the learner submitted
an answer for 87.82% of requests. Of the submitted
answers 19.87% were wrong. All passed the shown
examples on replay. Only 4.09% of mistakes were
visible without labels as execution failures on any
of the extra training inputs. Asking for one label
per submission would use 3.01% of the additional
training labels.

| Selection | Errors caught | Range over orders |
|---|---:|---:|
| First in file | 36.74% | 36.16% to 37.64% |
| Uniform expectation | 60.22% | 59.65% to 60.78% |
| Longest input | 63.09% | 62.36% to 64.16% |
| Novel input | 65.21% | 64.84% to 65.48% |
| Novel prediction | 43.83% | 42.74% to 44.80% |
| Input and prediction | 65.86% | 65.38% to 66.30% |
| Any extra check | 100.00% | 100.00% to 100.00% |

The gain for input novelty alone was 4.992 points.
Only the combined rule passed the five point threshold
over random. Its gain over the longest input was
2.77 points. That rule has to execute the proposal
on the pool, which might easily cost more than the
benefit. Take it and the random choice to live
practice. No single check was close enough to
substitute for checking every pair. This is an error
detection diagnostic on training, with no use of
future requests. See `launch/qax.py`, `qax-audit.log`
and `qax-check.json`. 2026-12-27 Pacific.

## Can the learner tell when to spend a question?

A single check caught most errors but still cost a
label for every correct answer. Learn the **decision
to ask** from previous answers to questions. Inspired
by [Learning Active Learning from Data](https://proceedings.neurips.cc/paper/2017/hash/8ca8da41fe1ebc8d3ca31dc14f5fc56c-Abstract.html),
use regression on experience. Here the predicted
reward is an observed contradiction on one proposed
answer. It does not require a future validation score.

* Replay the same ungraded practice histories as
  [the detection test](#one-check-catches-most-errors-and-still-misses-many)
  in chronological batches. Freeze all fits. Keep
  questions on the training mining split. Offer a
  single unlabelled input pool whenever a program
  was submitted. Retain the novel **input** rule to
  avoid executing every guess. Budget half of
  submissions per batch, rounding up. A selector
  can learn from only those replies it buys, after
  finishing the batch. Never share experience
  between orders. Count error recall and the share
  of additional training labels requested.
* Cold start by random order. Use ridge regression
  with unit penalty, unpenalized bias, one update per
  batch from sufficient statistics. Predict the
  probability that asking detects an error using log
  attempts, cost and program structure without action
  names, plus visible evidence such as repetition,
  permutation and compression of outputs as in the
  [abstention study](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision).
  Evaluate the highest scores first. Controls ask
  uniformly at random, ask on the most expensive
  fits by attempts, or ask on the least informative
  outputs first by permutation score. Also try these
  two quantities jointly as the only learned inputs.
* Separate which request gets a question from which
  input to ask about. For the latter, add distances of
  an extra input to the shown strings, relative sizes
  and repetition, with interactions. Fit from the
  same single replies, no labels for alternatives.
  Try the learned input at full and half allowance.
* Predict that learning when to ask preserves 75% of
  the refutations of asking every time, beats asking
  on the slowest half by at least five recall points
  and beats asking on the least informative half.
  Prefer the simple learned rule if within two
  points of the full one. Require five more points
  over the novel input before also learning the
  choice of input. If selection passes, try a live
  comparison charging for decisions and restarts.
  Do not train on evaluation requests. This offline
  diagnostic alone cannot establish utility for
  future requests. Prefix `qam`, 2026-12-27 Pacific.

## A single reply helps the current answer more than later ones

**Use a random extra example as a serious baseline.**
One random check and a restart raised correct practice
answers from 70.37% to 74.38%. The combined choice
reached 74.80%, but computing predictions on the
input pool cost more CPU and elapsed than giving the
learner access to every check. Simply revealing
the random pair at the start reached 74.56%.

| Feedback during practice | Extra labels used | Practice solved | Wrong | Practice CPU change | Elapsed change | Tune at 10k | Tune at 100k | Tune 4+ at 100k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 0.00% | 70.37% | 17.45% | — | — | 67.93% | 72.51% | 62.24% |
| Random, discard | 2.99% | 70.25% | 6.84% | +5.81% | +5.31% | 69.19% | 72.85% | 63.42% |
| Random, restart | 3.00% | 74.38% | 9.42% | +15.57% | +13.47% | 68.96% | 72.97% | 62.83% |
| Input and prediction, restart | 3.01% | 74.80% | 8.77% | +75.06% | +60.52% | 68.04% | 72.74% | 62.83% |
| Random, upfront | 3.42% | 74.56% | 10.46% | +25.74% | +19.93% | 69.76% | 73.31% | 63.13% |
| Full correction | 79.03% | 78.00% | 0.00% | +64.21% | +50.44% | 69.53% | 73.65% | 64.60% |

* Over all additional mining pairs, the cost of
  giving one up front is higher than one on a fit
  because some requests produce no fit. The extra
  labels are a **training resource**. These practice
  rates do not measure performance from the original
  examples alone. Use the tune columns for that.
* Asking once after a fit saved 96.20% of the labels
  actually consulted during full correction. The random
  and combined rules retained 52.55% and 58.09% of its
  gain in practice solves. Both missed the 75% target
  and the five point practice gain. The changes on
  training tune at 100k were +0.46 and +0.23 points,
  below the transfer threshold. Both reduced 100k
  wrong answers, from 20.16% to 19.24% and 19.36%.
  The upfront learner reached 19.01% wrong. These
  comparisons have the same attempt caps. The extra
  work would have to beat longer search.
* All practice programs, decisions to ask, replies
  and generated policies replayed. The pilot driver
  omitted the model list for deployment. It stopped
  after training and its independent audit. Reused
  those complete cells, restored the list in the
  coordinator and verified all deployments. See
  `launch/qalone.py`, `launch/qaverify.py`,
  `launch/qalgrid.py`, `launch/qalresume.py`,
  `one-check-when-practising.log`, `deploy-one-check.log`,
  `qal-audit.json` and `qal-tune.json`.
  2026-12-27 Pacific.

## Learning which requests to check misses the target

When buying a question for 50.08% of submissions, a
learned decision kept 71.35% of the detections from
asking on every submission. It beat prioritizing
expensive fits by 5.78 recall points. It still missed
the 75% target, and a rule looking only at how often
the given outputs repeat came close. Learning the
input choice from these sparse replies did worse
than novelty.

| When to ask | Input choice | Extra labels used | Error recall | Checks finding an error |
|---|---|---:|---:|---:|
| Always | Novel | 3.01% | 65.21% | 12.96% |
| Always | Learned | 3.01% | 60.60% | 12.05% |
| Random half | Novel | 1.51% | 32.31% | 12.81% |
| Most attempts | Novel | 1.51% | 40.75% | 16.17% |
| Most repetition | Novel | 1.51% | 44.76% | 17.76% |
| Learn from both | Novel | 1.51% | 45.56% | 18.09% |
| Full predictor | Novel | 1.51% | 46.53% | 18.46% |
| Full predictor | Learned | 1.51% | 40.41% | 16.05% |

The simple learned rule came within 0.97 points
of the full one. The latter's recall ranged from
44.78% to 47.69%. Each decision preceded the
reveal of that batch of purchased labels. These
are replays with the solver fixed. Keep the selection
rule out of the live solver. See `launch/qamcore.py`,
`launch/qam.py`, `qam-read.log` and `qam-results.json`.
2026-12-27 Pacific.

## Can the learner use a scarce check to solve today's request?

Compare serving the current stream of training
requests, where a user can answer an additional
question. Each submitted fit can get one uniformly
random check from its training pool. If the answer
is refuted, keep the pair, retry in the remaining
attempts, and **let the next proposal ask too**.
Stop with the first proposal that passes a new
check. Scoring all requests independently after
the stream remains outside the learner. This
scenario has an external source of new information
at service time. Report separately from ordinary PBE.

* Budget one additional label per request **on
  average** over each whole order, as with offering
  a single pair before starting search. No extra
  queries after exhausting the pool. Use the same
  seeded first question in the upfront, once-only
  and continued random arms. Do not use label
  availability to pick an input. No decisions from
  a correctness model. Reuse the same mining-only
  questions, order seeds, initial equal prices,
  inverse rules and 25k limit. Count each new
  label. Reproduce the pilot.
* Measure near-term accuracy and wrong answers and
  charge discovery, data access, search and learning.
  Fit the same growing functions and prices as before
  from final answers as they arrive. Compare (a) no
  questions, (b) one after a fit, (c) repeated until
  a proposal passes a new check, (d) one up front.
  Also run (c) with equal prices and no learning in
  the same orders. This separates the benefit of
  feedback from learning from previous requests.
* Use the repeated rule as the cost reference and
  give the cheaper controls more work. Try 30k,
  35k, 40k, 50k, 65k, 80k, 100k then doubling
  until the median CPU and elapsed both cover
  it. Record any violation of the label allowance.
  If the upfront comparison costs more at 25k,
  keep that comparison. Audit challenges against
  the unseen pairs only after freezing decisions.
* Expect at least two points over the no-question
  and no-learning controls at covered compute.
  To credit the extra interactions require at least
  half a point more solves and no more errors than
  both single-question controls at covered compute.
  Check longer programs and each order before
  recommending. Pair intervals by generating
  program across orders. No dev or test. Prefix
  `qan`, 2026-12-27 Pacific.

## A small allowance for questions improves the current service

![Learning in service with an allowance for replies](../reports/learning-value-20261221/when-a-user-can-reply.png)

**On a stream where the user can supply another
example**, asking and learning together beat both
not learning and not asking, even giving each control
more CPU and elapsed. There was no clear gain in
solves from checking a second proposal over simply
asking once. Rechecking was good at catching errors.
These are **training stream** results with a different
information budget from ordinary PBE. Nothing here
gives the deployment solver access to a new label.

| Learning and queries | Limit | Correct | 4+ | Wrong | Label budget used | CPU vs repeated checks | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| No learning, recheck | 25k | 65.04% | 42.13% | 8.98% | 87.50% | +29.03% | +19.76% |
| Learn, no questions | 35k | 71.18% | 53.79% | 18.12% | 0.00% | +6.53% | +4.77% |
| Learn, ask up front | 25k | 74.56% | 56.41% | 10.46% | 100.00% | +8.47% | +6.06% |
| Learn, ask after first fit | 25k | 74.38% | 55.81% | 9.42% | 87.64% | −1.85% | −2.42% |
| Learn, ask after first fit | 30k | 75.37% | 58.10% | 9.22% | 88.63% | +7.49% | +5.94% |
| Learn, recheck | 25k | 74.87% | 56.55% | 8.26% | 94.92% | — | — |

* The reference learner spent at most 95.57% of
  the label budget in any order. At 25k it solved
  70.89% **before** asking on the current request.
  The solver without learning reached 61.18% before
  asking. Giving both the same rule for questions
  and the same label allowance resulted in different
  actual use. With rechecks the difference was
  +9.82 points [8.45, 11.26] after answers. These
  solvers start with equal prices. The untrained
  control has no handcrafted preferences.
* At 35k without questions, the rechecking learner
  still gained 3.69 points [2.80, 4.60] and gave
  9.86 points fewer wrong answers [8.67, 11.08].
  Against asking once up front it gained 0.31
  [−0.11, 0.74] with 2.19 points fewer mistakes
  [1.65, 2.77]. Against one check on a fit at
  30k it lost 0.50 [0.05, 0.95] with 0.96 fewer
  mistakes [0.48, 1.46]. Uncertainty pairs the
  same generating program across orders. The
  histories within each order remain dependent.
* Replayed the pilot decisions, every learned
  update, challenges and every grade. The label
  charge is separate from both clocks. It excludes
  the time a user might need to reply. See
  `launch/qanone.py`, `launch/qangrid.py`,
  `launch/qanverify.py`, `questions-during-service.log`,
  `qan-plan.json` and `qan-audit.json`.
  2026-12-27 Pacific.

### Before isolating learning from a correction

Try a more demanding fixed solver and a cleaner
control for the feedback. For each fit, give both
learners the same rule of one new random check at
a time. One learns from the answer it returns, the
other learns from **the very first proposal**, before
any questions on that request, even if it is later
rejected. Check this latter learner reproduces the
no-question models. Keep estimates of both current
success after interaction and the first answer before
interaction. The latter is also a test of improvement
from learning on past answers alone.

* Contrast repeated feedback with learning only first
  proposals. Expect little extra success from teaching
  the corrections at fixed compute. Credit that step
  only for at least half a point with a positive source
  paired lower bound on **both** the first and final
  answers and no loss on 4+. Also compare to the
  handcrafted search with no learning and the same
  question rule. Require a point gained with positive
  lower bound overall and higher 4+ before claiming
  success over prior engineering.
* Start at 25k. Give cheaper controls more search as
  above, adding 27.5k first for a finer comparison.
  Check label use and fit before drawing conclusions.
  Reuse the same training requests and replay checks.
  No dev or test. Prefix `qap`, 2026-12-27 Pacific.

## Learning from past searches matters more than the choice of label

With one new reply per fit on the training stream,
the learner at 25k solved **74.87%**. Giving the
handcrafted solver the same interaction rule and
50k, the first cap covering both median clocks, gave
**70.89%**. The learner gained 3.98 points [2.63,
5.37] and gained in every order. On 4+ it moved
50.56% to 56.55%, +5.99 [3.44, 8.68]. Errors were
8.46% and 8.26%, respectively. The learner used
94.92% of the label allowance, the control 91.67%.
The advantage was there **before** the reply on the
current problem too, 67.17% to 70.89% or +3.72
[2.30, 5.16]. Both solvers stayed inside the
allowance in every order. Neither knew the grade
of the current submission before giving that answer.

**Which label it learned from mattered less.**
Learning the corrected answers instead of the first
proposals raised the next first answers by 0.52 points
[0.07, 0.98], from 70.37% to 70.89%. After interaction
the difference shrank to 0.24 [−0.20, 0.70], 74.62%
to 74.87%. On 4+ the final change was −0.14
[−1.05, 0.77]. It missed the joint screen.
Learning from initial answers reproduced the
no-question models exactly. The repeated correction
control reproduced the earlier trajectories.

The learner used 11.01% less CPU and 1.60% less
elapsed than handcrafted search at 50k by medians.
One order took 5.96% longer. Against the learner
of first proposals, savings were 5.53% and 6.89%,
with small overruns in individual orders. Checked
every question, grade and learned state. Evidence
in `launch/qapone.py`, `launch/qapgrid.py`,
`launch/qapverify.py`, `charge-for-interaction.log`,
`qap-plan.json` and `qap-audit.json`. 2026-12-27 Pacific.

### Before the timing sensitivity check

Keep the complete 25k reference. Increase each
control by the same registered schedule until it
covers both clocks in **every** order. Start with
65k manual and 27.5k learning first proposals.
Repeat the measurements of label use and first and
final answers. I expect the gain over handcrafted
search to stay over a point with a positive lower
bound and positive 4+. Expect no reliable advantage
for learning from corrected answers. These are
further sensitivity checks on the same requests. Prefix `qaq`, 2026-12-27 Pacific.

## Learning still gains when every order costs less

![First and final accuracy after feedback with the larger controls](../reports/learning-value-20261221/what-to-keep-after-asking.png)

**At 65k the handcrafted control covered both clocks
in every order.** Learning with the 25k limit saved
21.16% CPU and 9.08% elapsed by medians. This time
it gained 2.86 points [1.56, 4.19], from 72.01% to
74.87%. Solve changes ranged from +2.14 to +3.21
points. Before any feedback on that request it gained
2.84 [1.48, 4.22], from 68.05% to 70.89%. On 4+
the final gain was 4.35 [1.94, 6.91], from 52.20%
to 56.55%. Wrong answers went from 8.64% to 8.26%.
The learner used 94.92% of its label budget compared
with 93.23% for the control. This comparison tests
the whole adaptive system, including discovery.

The learner that ignores corrections **when
updating** but still supplies them to the user
covered both clocks in each order at 30k. At that
point learning the corrections at 25k was down 0.10
points [−0.61, 0.42] before replies and 0.52 [0.05,
0.98] after. Its 4+ changed from 58.47% to 56.55%.
No learner exceeded the label allowance. The
larger budget can matter more than what the learner
does with a correction. The small 25k benefit to
initial answers is insufficient to justify a claim
of improvement on the final answers.

Kept the reference fixed, checked questions and grades
again. See `launch/qaqgrid.py`, `launch/qaqverify.py`,
`all-orders-on-budget.log`, `qaq-plan.json` and
`qaq-audit.json`. 2026-12-27 Pacific.

## Before asking a binary question about competing programs

When the teacher rejects a program, what
information does the student still need?
[Learning from disagreement](https://collaborate.princeton.edu/en/publications/query-by-committee/)
suggests asking about an input where the
candidate programs make different predictions.
The object here is exact recovery with a single
question. There is a useful elementary bound.

Given a distribution over **different response
vectors** on a finite panel, a deterministic
procedure getting one binary reply can return at
most two vectors. Its chance of exact recovery
is at most the combined mass of the two most
probable vectors. That bound is attained by
asking if the first is right at any position
where it differs from the second. Return the
first if yes, the second otherwise. The bound
also holds after averaging over randomization.
It need not bound partial accuracy or discovery
outside the menu. Here the ranking comes from
search, with no assumption that it matches true
probabilities. When either of the first two is
right the rule must recover it.

* Reuse [the early learner](traced-sampling-deep-practice.md#ordinary-short-practice-reproduced-the-prefix)
  fit on the training complements only.
  Take **all** of its original 20k teacher's
  visible fits rejected on a training holdout,
  including forward answers that the public
  handoff leaves alone. Run the same student
  prices on the shown request alone. Allow
  10k forward attempts and up to 64 fits.
  Replay the full programs before further
  use. Check 2k by truncation. Confirm the
  first answer with ordinary forward search.
* The learner knows the held-out training
  **inputs**, its old answer and one wrong
  verdict. Reject unavailable candidates
  and any with the old response vector.
  Group the rest by behavior on the panel,
  in search order. Compare submitting the
  first, separating the top two as above,
  choosing the position splitting agreement
  with the first as evenly as possible over
  the distinct alternatives, and a random
  position. For binary replies submit the
  earliest survivor. Average random choices
  exactly. Show menu coverage, the result
  without the wrong verdict and the part
  uniquely recovered by the question.
* Also ask how far the teacher can go just
  by naming the **first failed input** of
  the old answer. Select the first alternative
  that differs there. Compare revealing its
  correct output and revealing an output
  where the first two alternatives disagree,
  or one at a random input. Include refusals
  of the old program as failures. With no
  surviving program record a miss. No question
  needed to distinguish a singleton.
* Grade separately and cluster by generating
  source across all appearances and fits.
  Expect at least 75% of the attainable
  corrections from separating the top two
  at 10k. To try learning from these answers
  require a positive lower 95% bound over the
  first surviving answer, at least 90% of the
  correction rate of asking for a full output
  at the separating position, and recovery on
  at least 2% of **all** practice requests.
  Require positive lower bounds over random
  and balanced for a preference over each.
  Price collection before any efficiency
  claim. No tune, dev or test. Prefix `d28pm`.
  2026-12-30 Pacific.

## Before learning from a rejected behavior and a binary reply

On the training panel the rejection by itself
corrected 30.87% of errors. A bit to distinguish
the first two remaining behaviors raised this to
35.39%. Does this change what the learner knows
on **other** requests? At the same communication
budget it could ask to verify one entire program.
These questions can differ in computation.

* Start at [the verified student handoff](traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate).
  Keep every lesson it already teaches. Use
  only mistakes from **forward** fits on the
  first 20k search for the additional practice.
  This avoids using any later grade to decide
  which requests get another chance. The
  regular handoff already retries rejected
  joins. Use frozen menus from `d28pm`.
* With 10k search on these errors, try
  teaching the raw first student fit after
  visible replay, the first available behavior
  other than the rejected one, and the program
  selected with the separating bit. No further
  verification of any of those labels for
  teaching. Compare asking for the output at
  the same position. Then compare **one bit
  verifying the first distinct program** and
  discarding it on rejection. Finally, try
  verifying the answer chosen by a bit, and
  verifying the output-based choice. Recheck
  the bit with the short 2k menus with and
  without final verification.
* Rebuild the library from all allowed paths
  in original task order, retrain PCG and
  keep the same stopping decisions at fixed
  program and request. Verify the fits and
  compare the original handoff and full
  teacher. Keep all training disjoint from
  evaluation by source. Search excluded
  sources at 100k and 200k using both extra
  questions and prediction. Regrade and pair
  by generating program across both budgets.
* Expect more reliable practice answers
  with the bit but less than half a point
  in transfer unless also verified. Test the
  bit without final verification first, then
  verified and then verification alone. For
  whole-job pricing require at least 0.50
  points over the handoff, a positive lower
  95% bound, higher 4+, at most 0.25 points
  more wrong and a lead over full practice.
  Before crediting the binary question
  require a positive lower bound vs using
  the rejection alone under the same final
  verification. Keep the 2k option if it
  passes that solve screen too. Other arms
  are diagnostics. This is a transfer
  comparison, no timing, tune, dev or test.
  Prefix `d28pn`. 2026-12-30 Pacific.

## A wrong verdict can rule out many programs at once

![How often a bit or an output corrected a practice error](../reports/learning-value-20261221/one-bit-after-rejection.png)

**First discard the rejected behavior.** On a
10k retry of failed training answers, the new
solver's first program corrected 17.02%.
Running the alternatives on unlabelled inputs
and dropping those with the rejected response
vector raised this to 30.87%. A binary reply
distinguishing the leading alternatives raised
it to **35.39%**, another 4.52 points
[+2.70, +6.58]. Asking for the correct output
at the same place reached 37.35%. Try learning
from [the corrected answers](#before-learning-from-a-rejected-behavior-and-a-binary-reply).

| Information for the student | At 2k | At 10k | Forward at 10k | Joins at 10k |
|---|---:|---:|---:|---:|
| First submission | 13.70% | 17.02% | 17.32% | 16.54% |
| First executable on the panel | 13.70% | 17.02% | 17.32% | 16.54% |
| First different behavior | 25.00% | 30.87% | 39.02% | 17.72% |
| First failed input | 26.20% | 32.68% | 41.95% | 17.72% |
| Bit at random input | 27.33% | 34.10% | 43.52% | 18.87% |
| Bit balancing agreement with the first | 28.16% | 34.64% | 44.15% | 19.29% |
| Bit separating the leading alternatives | 28.46% | 35.39% | 45.37% | 19.29% |
| Output at first failed input | 28.31% | 35.69% | 46.34% | 18.50% |
| Output at random input | 28.04% | 35.75% | 46.21% | 18.87% |
| Output separating the leading alternatives | 29.82% | 37.35% | 48.54% | 19.29% |
| Best available program | 30.42% | 39.46% | 51.95% | 19.29% |

* The separating bit recovered 89.69% of
  possible corrections at 10k, 94.76% of
  the full output's recovery and 5.72% of
  all practice requests. The lead over a
  random binary question was 1.30 points
  [+0.54, +2.14]. The lead over balancing
  the split was 0.75 [0.00, +1.58], missing
  the positive lower bound. Revealing a
  failed input of the rejected program
  gained 1.81 [+0.76, +3.09] over the first
  different behavior. A full value at that
  input added 3.01 [+1.23, +5.18].
* The old answer was known to be wrong
  somewhere on the panel. Access to
  the panel inputs alone allows dropping
  equivalent programs without further
  feedback. Among failed practice answers,
  62.50% had an alternative at 10k and
  45.93% needed a question to distinguish
  alternatives. With a correct program
  among the leading two behaviors, the bit
  recovered it in 100% of cases. Averaged
  random queries over all positions.
* Search generated alternatives from shown
  evidence alone. Rechecked first answers
  at both limits, program expansion, full
  execution and grades. The student could
  evaluate a rejected prediction itself.
  Panel outputs only answered the specified
  query or scored the result. Intervals
  group overlapping fits by generating
  source. The extra question is measured
  in reply bits alone. Program execution,
  access to unlabelled inputs and sending
  the question all have costs. No speed,
  deployment, dev or test claim.
* Registration `03d0019f`. The watcher
  exited early. The capped service finished
  and passed its checks. See
  `checkpoints/learning-value-20261221/`
  for `d28pm-results.json`, `d28pm-menu-0.json`,
  `d28pm.log`, `study-d28pm.log`,
  `launch/d28pmgrid.py`, `launch/d28pmcore.py`
  and `launch/d28oyfix.py`. 2026-12-30 Pacific.

## Correcting the current answer does not guarantee better lessons

![Practice corrections and later solves](../reports/learning-value-20261221/how-binary-feedback-transfers.png)

**Keep the verified handoff for now.** On the
forward errors it leaves alone, asking for a
bit raised the correction rate from 39.02% to
45.37%. The bit changed later solves by −0.37
points [−0.83, +0.10] relative to using just
the rejection, and by 0.00 [−0.53, +0.52]
relative to leaving those mistakes alone.
Even with full verification, the extra bit
changed solves by −0.05 [−0.30, +0.19]
relative to verifying the first distinct reply.

| Extra practice on forward errors | Correct among added lessons | Solved at 100k | At 200k | Pooled | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Full teacher, no handoff | — | 76.57% | 77.30% | 76.94% | 63.97% | 18.14% |
| Verified handoff alone | — | 77.11% | 77.20% | 77.16% | 63.69% | 17.85% |
| First program | 17.88% | 76.67% | 77.11% | 76.89% | 62.50% | 18.24% |
| First different behavior | 47.20% | 77.30% | 77.74% | **77.52%** | 63.41% | 17.63% |
| Separating bit | 54.87% | 76.91% | 77.40% | 77.16% | 62.78% | 17.90% |
| Output instead | 65.46% | 77.01% | 77.50% | 77.25% | 63.13% | 17.85% |
| Verify first different | 100.00% | 77.16% | 77.59% | 77.37% | 63.76% | 17.75% |
| Verify after bit | 100.00% | 77.25% | 77.40% | 77.33% | 63.41% | 17.78% |
| Verify after output | 100.00% | 77.16% | 77.30% | 77.23% | 63.13% | 17.85% |
| Bit at 2k | 59.12% | 77.16% | 77.50% | 77.33% | 63.69% | 17.73% |
| Verify after bit at 2k | 100.00% | 77.25% | 77.64% | 77.45% | 63.97% | 17.73% |

* Excluding programs that reproduce the
  rejected predictions beat taking the first
  program by 0.63 points [+0.10, +1.19] and
  reduced wrong answers by 0.61 points
  [0.07, 1.14]. This also changed how many
  extra lessons were taught. Against the
  existing handoff the gain was just 0.37
  [−0.15, +0.90], and 4+ fell by 0.28 points.
  The bit changed the chosen program without
  changing the 8.26% share of added lessons.
* At 2k, verifying after the bit gained 0.29
  points [−0.15, +0.74] over the existing
  handoff and 0.28 at 4+. Its comparisons
  with the first distinct choice in the
  saved output use 10k for that choice.
  Nothing met the screen for timing.
* Reproduced the original fits, checked
  early decisions and regraded the new
  searches on excluded training sources.
  Intervals are paired 95% by generating
  program across limits and orders. Practice
  and deployment limits are as registered in
  `e2efb716`. No dev or test. Under
  `checkpoints/learning-value-20261221/`
  see `d28pn-fits.json`, `d28pn-results.json`,
  `d28pn.log`, `d28pm-results.json`,
  `d28oy-results.json`, `launch/d28pngrid.py`,
  `launch/d28pmgrid.py`, `launch/d28pmcore.py`
  and `launch/d28oyfix.py`. 2026-12-30 Pacific.

## Before asking binary questions without a prior rejection

If the correct answer is already in the search
results, a binary reply distinguishing the first
two behaviors always suffices when one of them
is correct. What about a longer dialogue? Test
where the bottleneck moves to generating a
better set of alternatives. This is a problem
about training with scarce feedback. No fresh
inputs or replies are available in deployment.

* Fit on earlier sources only. Reuse the
  verified early student in `d28pa`. On excluded
  training sources generate forward proposals
  from shown examples at 2k, 10k and 50k.
  Allow up to 64 proposals, as in the retry
  experiment. Check first programs against
  ordinary search. Collapse predictions on
  unlabelled practice inputs, rejecting any
  failures to run on that panel. No earlier
  verdict or restriction to errors. Grade
  independently. Answer questions only after
  producing the proposals.
* At budgets of one, two and three yes/no
  replies, choose a decision tree of tests
  of equality to a predicted output on one
  input. Prefer a tree distinguishing the
  earliest behavior, then the second, and so
  on, breaking all ties in search order at
  each leaf. More precisely, maximize the
  binary vector of behaviors that would be
  identified if correct, in lexicographic
  order. Enumerate allowed splits recursively,
  sharing identical subproblems. At zero
  depth return the first remaining program.
  Compare the tree to exhaustive enumeration
  on small menus. It should cover at least
  the first b+1 behaviors with b replies,
  since a test separating the top two
  always exists. Any binary tree can select
  at most 2^b behaviors, though it can skip
  an early behavior for a later one.
* Compare a chain verifying whole candidates
  in order, always separating the leading
  two survivors on the first difference,
  or balancing each split. Compare asking
  for a full value on the first separating
  input. Report what the best available
  program could achieve. Include tasks with
  no viable candidate. Give conditional
  recovery among initial errors and paired
  95% intervals by generating program.
* At 10k expect two bits to recover at least
  90% of available repairs after execution
  checks. Require a further 0.25 points and
  a positive lower bound over the chain
  and over greedy separation to prefer
  planning. Look for 0.50 points of menu
  coverage from increasing search after
  asking two questions. Compare the same
  effects at shorter and longer budgets.
  No communication or timing comparison to
  deployments, no tune, dev or locked test.
  Prefix `d28pp`. 2026-12-30 Pacific.

## Two bits leave little room for better selection

![Feedback at different search limits](../reports/learning-value-20261221/two-bits-for-program-search.png)

**Use a simple disagreement question for now.**
At 10k the first executable behavior solved
63.66% of new training requests. Two planned
bits raised that to 67.51%, recovering 87.78%
of the possible repairs. This missed the 90%
prediction. Only 0.54 points [+0.24, +0.91]
remained available from **any** selection among
those proposals. Increasing forward search to
50k with the same feedback allowance gained
6.58 [+5.53, +7.68]. The costs differ.

| Feedback | 2k | 10k | 50k |
|---|---:|---:|---:|
| First proposal | 55.92% | 63.47% | 69.02% |
| First executable on panel | 56.02% | 63.66% | 69.26% |
| One bit separating the leaders | 58.50% | 66.88% | 73.02% |
| Two verdicts on whole programs | 58.79% | 67.27% | 73.75% |
| Two bits separating leaders | 58.89% | 67.41% | 73.94% |
| Two bits balancing survivors | 58.89% | 67.46% | 73.94% |
| Two planned bits | **58.99%** | **67.51%** | **74.09%** |
| Three planned bits | 59.04% | 67.75% | 74.43% |
| Two outputs separating leaders | 59.08% | 67.95% | 74.72% |
| Correct program available | 59.13% | 68.05% | 74.82% |

* At 10k planning gained 0.24 points
  [+0.05, +0.48] over verifying in order,
  0.10 [0.00, +0.25] over always separating
  the top two, and 0.05 [−0.15, +0.25] over
  balance. None met both conditions. Planning
  used 27.59% of the allowance for replies
  versus 20.26% in order. Asking for a whole
  value on the separating input twice recovered
  97.78% of the possible repairs. The trained
  solver with no extra replies at 50k already
  exceeded the two-bit score at 10k by 1.75
  points [+0.35, +3.14] when allowed to reject
  execution failures on the same inputs.
* **The distinction between ranks and answers
  matters.** Repeatedly separating the top two
  guarantees that the first b+1 behaviors
  survive as possible answers with b replies.
  Each child inherits at most b of them.
  Induction gives the claim, with one output
  at depth zero. Planning maximizes the vector
  of individually recoverable behaviors in
  order. The two children cover disjoint sets,
  so maximizing each independently suffices.
  It can only identify the first four with two
  tests when some first question divides them
  evenly. At 10k this was possible on 86.58%
  of menus with enough alternatives. Still,
  the observed two-bit score equaled the
  share with a correct answer in the top
  four. An equality of rates alone does not
  prove that the sets coincide.
* The first search driver compared actions
  in tuple and list form. Normalized the
  representation and ran again. Verified
  every first answer, path expansion, full
  grade and hypothetical response to each
  planned tree. Checked small menus against
  exhaustive enumeration. On 10.38% at 10k
  search reached the proposal count limit.
  Source-paired 95% intervals. A simulated
  interaction on **excluded training sources**
  with unlabelled panel inputs and replies
  available only in this exercise. No timing,
  later transfer, dev or test claim.
* Registered `7ab2a19d`. Under
  `checkpoints/learning-value-20261221/` see
  `d28pp-frozen.json`, `d28pp-results.json`,
  `d28pp-0-menu.pkl`, `d28pp-0-graded.json`,
  `d28pp.log`, `d28ppfix.log`, `d28ppscore.log`,
  `launch/d28ppgrid.py`, `launch/d28ppfix.py`,
  `launch/d28ppscore.py`, `launch/d28pptree.py`
  and `launch/d28pmgrid.py`. 2026-12-30 Pacific.

## Before spending a limited number of replies

**Checking the alternative gives the value of the
question as its label.** Let A and B be the first
distinct executable behaviors on the unlabelled
panel of a new practice exercise. Without a reply
submit A. With one whole-program yes/no check,
ask about B and switch only when it passes.
Since they disagree, an affirmative answer means
exactly one extra success. A negative answer means
zero. Checking A and falling back to B on rejection
solves exactly the same exercises, but its reply
only tells us whether A was wrong. If neither works,
this can send attention to unfixable mistakes.

Can the learner use that difference to decide
**which** new problems deserve questions? This
also compares [ranking by likely error](traced-agreement-across-searches.md#selecting-likely-errors-buys-expensive-reviews)
with estimating the benefit of a known alternative.
No ground truth arrives on unqueried problems.

* Reuse [the alternatives](#two-bits-leave-little-room-for-better-selection)
  at 10k, with 2k and 50k as sensitivity tests.
  Keep all problems and check every original rate.
  Allow replies on 25% of eligible requests and
  separately 50%. A request is eligible if A and
  B exist. Queries cost one verdict, with no failure
  location or other feedback. Per excluded fold,
  simulate eight batches in sequence, each source
  belonging to just one batch. Use the same batches
  and same number of queries in each condition.
  Carry fractional allowances forward, never borrow.
  Reset between folds, budgets, limits and seeded
  repeats. Charge questions during learning.
* Fit a linear ridge predictor of benefit, with
  centered standardized features (scale floor 0.25),
  penalty 32 and a free intercept. Update only from
  questions actually asked in preceding batches.
  With the same code fit to rejection of A instead.
  Both begin with the smallest price gap and
  break ties randomly. If no target variation use
  that starting rule again. Features are costs,
  lengths, attempts, support and discovery order
  of A and B, similarity of their actions, visible
  diversity, the number of available alternatives
  and refusals, and how often the predictions differ
  on unlabelled inputs. Also try learning from
  prices and search records alone, without the
  amount of disagreement. The teacher returns a single bit.
  No teacher features, gradients or other labels.
* Compare random choice, smallest price gap, late
  first success, maximum disagreement, greatest
  support for B among proposals, and asking about
  every alternative B. Only that last reference
  may exceed the allowance. Average over 16 orders
  from seed 759124, then resample generating programs
  for paired 95% intervals. The intervals describe
  this stream simulation conditional on the learned
  rankings. Feedback links the batches.
* Predict a gain of at least 0.25 points over
  random at 10k with 25% of eligible requests.
  Require a positive lower bound too, and to credit
  learning the benefit specifically, positive lower
  bounds over the gap and predicting error, with
  the same direction at 50% and no reversal at 50k.
  This is a simulation of interactive **training**
  tasks. Reply budgets exclude program execution,
  the cost of a teacher and elapsed time. No claim
  on unaided search, transfer to other requests,
  dev or test. Prefix `d28ps`. 2026-12-30 Pacific.

## Before learning from the first failure index

A verifier checks a proposed program in order
and stops when it fails. The position alone
gives **a negative constraint and a prefix of
confirmed predictions**. All earlier checks
passed. This is richer than a rejection and
requires no correct value from the verifier.
Can it change what the next search *finds*,
beyond choosing among existing programs?

* Use the same excluded training sources and
  [forward menus](#two-bits-leave-little-room-for-better-selection).
  Start from the first executable behavior at
  2k and query only when there is one. Keep a
  confirmed solution and leave missing offers
  unanswered. For a rejected answer, allow a
  fresh 10k search. Compare 2k and 50k as well.
  Freeze the original prices. Check the panel
  in seeded random order and separately in
  reverse of this order. Seed 762104. Both
  sides know the order and the unlabelled
  panel. Only the verifier sees correct values.
* Ask the ordinary solver for the next behavior,
  excluding the rejected one. Then filter the
  same menu for a mismatch at the failing input,
  for the earlier successes plus that mismatch,
  and separately for equality with the teacher
  on the failed example. Compare a fresh search
  with each of these last three requirements
  built in. Also try building in the confirmed
  prefix alone and excluding the rejected behavior
  afterwards. The output control receives one
  correct answer at the reported location.
* **Keep two partial programs distinct when
  they disagree on the challenge.** Include the
  extra inputs as columns of the forward search
  and change the final equality to inequality
  on the failed column in the negative condition.
  Keep the earliest confirmed predictions that
  fit alongside the challenge in the native
  solver. Preserve the original constraints.
  As before take the first usable proposal with
  full execution on the panel, from at most 64
  fits per search. Verify agreement with ordinary
  search on unmodified requests. Independently
  regrade all proposed repairs after freezing
  the choices.
* Expect the prefix plus negative condition at
  10k to recover at least five points more among
  rejected answers than filtering the same menu,
  and to improve on just the negative condition.
  Require both gains with positive lower 95%
  bounds by source, and a positive direction at
  the other limits, before adapting verification
  order to exploit these implicit confirmations.
  Report the fraction of rejected requests with
  a nonempty prefix, conditional recovery and
  the score across all requests. This is an
  interactive training comparison, with two
  orders averaged per source. New questions,
  program executions, and time are separate
  costs. No deployment, dev or locked test.
  Prefix `d28pv`. 2026-12-30 Pacific.

## The smallest price gap is a strong rule for using scarce replies

![Choosing where to spend replies](../reports/learning-value-20261221/prioritize-close-alternatives.png)

**Ask about the second program when the
learned search prices are close.** At 10k,
a distinct alternative existed for 34.63% of
requests. With a 25% allowance on these,
the verifier replied on 8.57% of all requests.
The smallest gap recovered 51.61% of the
gain from asking everywhere possible.
Its advantage over random selection was
0.87 points [+0.48, +1.30]. With a 50%
allowance it recovered 85.98% of the gain.

| Search | Allowance | No replies | Random | Learn benefit | Learn error | Smallest gap | All eligible |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | 25% | 56.02% | 56.59% | 57.12% | 57.11% | **57.21%** | 58.50% |
| 2k | 50% | 56.02% | 57.26% | 57.77% | 57.88% | **58.05%** | 58.50% |
| 10k | 25% | 63.66% | 64.45% | 65.15% | 65.26% | **65.32%** | 66.88% |
| 10k | 50% | 63.66% | 65.27% | 66.09% | 66.31% | **66.43%** | 66.88% |
| 50k | 25% | 69.26% | 70.19% | 71.06% | 71.19% | **71.50%** | 73.02% |
| 50k | 50% | 69.26% | 71.10% | 72.24% | 72.40% | **72.64%** | 73.02% |

* Learning from the realized benefit passed
  the random comparison at 10k with 25%
  (+0.70 points [+0.42, +0.99]). It missed
  the gap by 0.17 points [−0.47, +0.11]
  and learning from rejection by 0.12 points
  [−0.29, +0.05]. Learning from search features
  alone gave 65.16%. At 50% the gap led
  learning benefit by 0.33 [+0.09, +0.59].
  Keep the gap rule for this stream.
* In each simulated order the policies
  spent identical allowances, rounded down
  within each excluded fold. Confirmed that
  the benefit label exactly equalled the gain
  on queried tasks and both queries led to the
  same immediate success for the same choice.
  Unqueried outcomes never reached the learner.
  Paired intervals group by source conditional
  on the chosen actions. A policy controls its
  own future training stream. This prices
  replies alone. It requires access to unlabelled
  inputs and distinct predictions. No deployment
  or timing conclusion.
* Registration `faa8b62b`. See
  `checkpoints/learning-value-20261221/` for
  `d28ps-frozen.json`, `d28ps-results.json`,
  `d28ps.log`, `d28psscore.log`,
  `launch/d28psgrid.py`, `launch/d28pspick.py`
  and `launch/d28psscore.py`. 2026-12-30 Pacific.

## Searching with the failed check repairs more programs

![Comparison of search with filtering](../reports/learning-value-20261221/first-failure-in-search.png)

**Give the search the failed input and preserve
the distinctions it exposes.** At 10k, searching
with the first failure and the confirmed prefix
recovered 43.14% of rejected programs. Filtering
the ordinary menu with the same constraints
recovered 38.29%. The gain of 4.86 points
[+1.34, +8.68] fell just short of the five-point
threshold. Skip adaptive verification order.

| Recovery among rejected programs | Retry at 2k | Retry at 10k | Retry at 50k |
|---|---:|---:|---:|
| Exclude rejected behavior | 29.14% | 34.86% | 36.57% |
| Filter with failed input | 30.29% | 36.57% | 38.29% |
| Filter with first failure and prefix | 31.14% | 38.29% | 40.29% |
| Filter with correct value | 34.57% | 44.86% | 48.29% |
| Search with prefix only | 30.29% | 36.29% | 38.57% |
| Search with failed input | 34.86% | 41.14% | 43.43% |
| Search with first failure and prefix | 35.71% | 43.14% | 46.29% |
| Search with correct value | 39.14% | 50.00% | 55.71% |

* A rejection confirmed earlier predictions
  in 41.14% of checks. In 3.43% the available
  space truncated that prefix. Including the
  prefix in search added 2.00 points
  [+0.30, +4.04] at 10k over using the failure
  alone. With any confirmed examples, recovery
  rose from 38.89% to 43.75%. With none the
  answers agreed. The full procedure recovered
  42.86% in one order and 43.43% in reverse.
* Initial 2k search solved 56.02% with the
  first usable proposal. It requested a check
  on 64.54% of problems. Just 8.52% of the
  population reached the retry. Across all
  problems the main comparison at 10k was
  59.69% versus 59.28%, +0.41 points
  [+0.10, +0.75]. A fresh search with the
  correct value reached 60.28%. Requests with
  no executable initial offer stayed unanswered.
* This is a teaching experiment. Price
  predictions and calls came from verified
  search on disjoint training sources. The
  negative search kept the failed input in the
  chart and tested inequality at the root. The
  correct-value comparison saw that one answer.
  Reproduced the unmodified lists, verified
  each constraint and independently regraded
  every selected program. Intervals pair by
  source, averaging the two orders. No claim
  on time, transfer to fresh requests or dev.
* Registration `fc988ab2`. Evidence in
  `checkpoints/learning-value-20261221/` includes
  `d28pv-frozen.json`, `d28pv-results.json`,
  `launch/d28pvcore.py`, `launch/d28pvgrid.py`
  and `launch/d28pvscore.py`. 2026-12-30 Pacific.
