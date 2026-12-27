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
