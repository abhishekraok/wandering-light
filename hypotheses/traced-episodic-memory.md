# Can remembering which decisions worked replace refitting?

## Before the memory pilots, 2026-12-21 Pacific

**Prediction.** Similar problems often need similar building
blocks even when their complete programs differ. A memory of
decisions should improve on the global model by predicting rare
operations or approximate it at much lower training cost. Use
the [episodic control](https://arxiv.org/abs/1703.01988) idea
of keeping accessible traces of previous decisions. Mix a
neighbor prediction with a fitted distribution as in
[nearest-neighbor language models](https://arxiv.org/abs/1911.00172).
Here each memory stores a shown problem representation and the
operations used by the search. No whole answer is replayed or
added to the search.

1. Start with the same archive, vocabulary and [counterexample
   student](traced-counterexample-teacher.md). Index its
   training problems by the existing normalized feature vector.
   Use squared Euclidean distance, also try cosine similarity
   or distances between the student's predictions. Each value
   is a distribution of words used in that solution. Combine
   the closest matches, weighted inversely by distance or via
   a local exponential kernel. Try neighborhoods of 4, 16 and
   64, averaging with a global distribution at memory weights
   25%, 50% and 80%. Try distance-dependent trust if appropriate.
   Compare to the unmodified student and marginal frequencies.
   Remove any need to fit weights by backing off directly to
   the marginal. Also check a shuffled association between
   questions and programs and information limited to types
   and argument counts. Keep the same marginal, label mass,
   features, search and library wherever applicable.
2. Compare on tune, then on the existing held-out training
   folds, retraining only on the allowed groups. Try transfer
   after training only on KodCode. Use the standard delayed
   search, lifted words, 10% joins, 10k and 50k proposals
   and 20 ms with 50k ceiling. Count all lookup time. Compare
   cheaper controls with more search (12.5k, 15k, 20k or
   60k, 75k, 100k as needed). Repeat promising deadlines in
   both orders. Report memory footprint and preparation cost.
3. Require a gain of 1.5 points on tune at a matched budget,
   positive on 4+ steps and no more than half a point lost at
   the other attempt cap, or 15% less solver CPU and wall with
   no solve loss. A simple memory alone also merits a check if
   within a point on average and it cuts the cost of preparing
   the policy after mining by at least half. For that case,
   also compare the [learner on a stream](traced-stream-learning.md)
   at full cost, starting with the first shuffle. Require the
   sign of any solve improvement to hold overall and at 4+
   both on the pooled groups and beyond whole-program replay
   for a claim of transfer. Treat the latter as a check on
   the overall rate in that subset. Do not tune on dev. No
   training on tune or evaluation problems, no locked test.

Keep the pilot code, metadata, costs and regrades in
`checkpoints/traced-open-20261220/` in the main checkout.

## Memory compared with the global fit

**Memory is useful, but the fitted model generalizes better
here.** Entries store normalized vectors of shown features
and the relative frequencies of operations in verified
programs. The local predictor uses an inverse squared
distance weight and backs off to the marginal. The hybrid
uses the same local prediction in a mixture with the fitted
student. The alternate predictions metric compares square
roots of the two fitted distributions.

| Predictor | 10k | 50k | 4+ at 50k |
|---|---:|---:|---:|
| Marginal alone | 68.04% | 72.51% | 61.95% |
| Local 80%, neighborhood 16 | 65.98% | 70.45% | 58.41% |
| Same, shuffled associations | 61.86% | 67.35% | 52.21% |
| Same, types and argument count only | 61.51% | 68.73% | 57.52% |
| Local 80%, neighborhood 64 | 69.07% | 70.79% | 58.41% |
| Local 50%, neighborhood 16 | 68.04% | 72.16% | 61.06% |
| Global fit | 71.48% | 73.88% | 64.60% |
| Hybrid 25%, neighborhood 4 | 71.48% | 73.88% | 64.60% |
| Hybrid 25%, predictions metric, neighborhood 16 | 71.82% | 74.23% | 65.49% |

None of the lookup variants reached the fixed-attempt
criterion. Memory preparation took 0.74 CPU s vs a 1.45 s
linear fit, after 0.10 s of shared library preparation.
The table on disk uses 3.55 MiB. The initial 20 ms comparison
of global to the smallest hybrid averaged 65.29% to 67.01%,
with a replay audit on disjoint cores. In isolation the same
comparison averaged 68.73% to 68.84% with 3.8% more solver
CPU and 4.2% more summed wall. The predictions version reached
68.38% and a local exponential kernel hybrid 69.19%. The
hybrid with shuffled associations and inverse distance
weighting gave 69.53%. No evidence to justify
extra state and lookup for this student. Stop on tune.

The first regrading process ended with a termination signal
before writing a result. Fresh independent regrading agreed
on 100% of answers, including deadline repeats. No late answer
scored. See `launch/{remember.py,episodic-vs-linear.sh,effort-pilot.sh,learning-controls.sh,memory-and-cold.sh}`,
`mem-prepare.log`, `mem-traces.npz`, `ep{m,s,r}-*.json`
and `audit-{epm-again,eps,epr}.json`.

## Can a perfect memory of past answers match a growing library?

Before a diagnostic on excluded training sources,
2026-12-26 Pacific. [Turning whole answers into calls](traced-inventing-small-functions.md#adjacent-operations-retain-much-of-the-gain)
did less than abstracting expressions **inside** an
answer. [Replaying the disagreements](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
showed a benefit even on questions with no exact past
answer. But a memory may gain elsewhere. In particular,
it could solve questions that neither system solved.
Give the memory the strongest possible selector over a
specified set of answers, including queries that cause
no disagreement between the search policies.

* Use both [matched histories](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  for 25k practice, 100k search on excluded training
  sources, pairing orders and folds. The primary history
  practises without executing new functions. The other
  already uses them in practice. Within a history,
  hold the entire sequence of past programs fixed,
  including errors. Compare allowing learned calls
  with the recorded price-only first answer **plus
  any unmodified program submitted previously**. Give
  memory a free choice with full knowledge of the
  grade on this new request.
* Whenever the price-only solver failed, try the
  complete set of prior programs in that order's
  practice, stopping at a correct answer. Keep the
  permissive empty-program convention. Also pool the
  memories of other orders on the same complement,
  separately per learning history. Report relief on
  wrong answers and misses separately, unresolved
  checks and the bound giving every unresolved case
  to memory. Pair by generating program over orders.
  All selection and memory costs are waived. No live
  or general advantage over retrieval follows from
  a tie or reversal.
* Predict this recovers **at least half** the advantage
  on the shared primary history, but leaves an advantage
  for the library on longer tasks. Claim that search
  with learned functions beats this upper bound only
  for a positive paired 95% lower bound and higher 4+
  on the conservative same-order result. Otherwise
  test an implementable nearest-neighbor selector on the
  same histories before asking about dev. The bound
  applies to supplementing these fixed submissions and
  excludes editing answers and reallocating saved time.
  No training on the excluded fold, no dev or locked
  test. Private prefix `mm` under
  `checkpoints/learning-value-20261221/`.

## Almost every opportunity requires overruling a submitted answer

**The oracle can match the measured gain.** On excluded
training sources, prices alone score 73.79%. A free
perfect choice between that answer and every unchanged
program from the same practice run raises the ceiling
to 75.21%. Search with learned functions reaches 75.01%,
a difference of −0.19 points [−0.94, 0.54]. On 4+ it
leads the oracle by 0.98 [−0.28, 2.26]. Neither gap is
resolved.

| New calls during practice | Prices only | Also allow any past answer | Also pool memories across orders | Search with new calls | 4+ oracle, same order | 4+ search with calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No | 73.79% | 75.21% | 75.42% | 75.01% | 58.99% | 59.97% |
| Yes | 73.96% | 75.39% | 75.68% | 75.13% | 59.27% | 60.11% |

* Without calls in practice the oracle fixes 7.29%
  of wrong submissions but just 0.23% of unanswered
  questions. These contribute 1.40 and 0.02 points,
  respectively, to a 1.41 point gain [0.95, 1.93].
  Rates round independently. **98.85% of the possible
  gain needs an override.** With calls in practice
  that share is 97.73%. Even letting the oracle pick
  among the original price answers across all orders
  in addition to the pooled memory only reaches 77.84%
  and 78.23%, respectively.
* This does not contradict the
  [transfer beyond reuse](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse).
  Some opportunities appear on questions both solvers
  miss. Even perfect memory cannot replicate every gain
  of the library on the same requests. Every check
  completed. The original price-only runs without
  induction also agree on programs, attempts and grades.

See `launch/menu_ceiling.py`, `launch/menu_ceiling_test.py`,
`mm-replay.log` and `mm.json`. Pooling combines histories
from different orders on **the same practice groups**.
The frozen price answer is still order-specific unless
explicitly pooled. This diagnostic assigns no cost to
storage, retrieval, program execution or selection.

## Before testing a usable memory, 2026-12-26 Pacific

The upper bound was high enough to justify a test of
selection. Focus on the primary pair without calls during
practice. Take every submitted answer from the same 25k
run and order, including errors. Use request features
standardized by the same price fit. Order the distinct
programs by squared distance to their closest supporting
request with ties in training order. Try the nearest
**four**, also one, sixteen and thirty-two. Include global
frequency and shuffling the link between observation and
program while retaining the frequencies.

* Execute old programs unchanged on **all shown pairs**
  in the bounded native probe. The first complete fit
  wins. Otherwise take the recorded 100k price answer.
  Check every selected program with the grader only
  after selection. Also try the library's answer as
  fallback. This is an offline comparison using the
  same archives as above. It gives memory extra search
  and free computation.
* Report the share of replacements, fixes and newly
  introduced mistakes, and 4+. Check newly correct
  programs against the same-order ceiling. Pair by
  source across orders. Predict more repairs than errors
  from proximity but less than half of the oracle gain.
* Try live accounting on the primary memory if it gains
  half a point over prices with improved 4+ or comes
  within half a point of the library, and beats frequency
  and shuffled memory. Also check for a computational
  shortcut if it bypasses search on at least 20% of
  questions with no loss against prices. Require a gain
  on excluded groups against a control covering both
  clocks before considering dev. No dev or locked test.
  Prefix `ma` in the same evidence directory.

## Memory finds old answers but struggles to tell when they apply

![Programs vs functions](../reports/learning-value-20261221/parts-or-whole.png)

**Keep the functions.** On excluded training sources the
nearest four programs raised solve rate from 73.79% to
73.96%, a change of +0.16 points [−0.18, 0.51]. Even
with free retrieval and verification, the result trails
functions by 1.06 points [0.42, 1.71]. Among 4+ requests,
prices alone solved 58.29%, adding memory solved 58.01%
and adding functions solved 59.97%.

| Retrieval | Shown fit | Changed program | Fixed | Broke | Solve |
|---|---:|---:|---:|---:|---:|
| Closest | 5.07% | 0.97% | 0.08% | 0.19% | 73.68% |
| Closest four | 9.64% | 2.16% | 0.44% | 0.28% | 73.96% |
| Closest sixteen | 14.14% | 3.43% | 0.60% | 0.45% | 73.94% |
| Closest thirty-two | 16.69% | 4.09% | 0.68% | 0.60% | 73.88% |
| Most frequent four | 1.09% | 0.03% | 0.03% | 0.00% | 73.83% |
| Shuffled four | 0.18% | 0.03% | 0.00% | 0.00% | 73.79% |

* Rates use all requests as denominator. A shown fit can
  return exactly what search would have found. Every fix
  in the nearest four replaced a wrong answer. Against
  frequency the gain was +0.13 [−0.22, 0.49] and against
  shuffled +0.16 [−0.18, 0.51]. With functions already
  available, retrieving four changes 75.01% to 74.95%,
  −0.06 [−0.31, 0.17].
* The selector misses both the accuracy and bypass
  criteria. Stop before a paid run. The earlier ceiling
  reproduced. The selections were frozen before grading,
  all chosen programs passed visible replay and every
  gain was available under the same-order oracle. See
  `launch/near_answers.py`, `ma-replay.log`,
  `ma-results.json` and `launch/plot-parts-or-whole.py`.
  2026-12-26 Pacific.

## Before reusing complete answers while collecting experience

[Temporary prices](traced-feedback-and-discovery.md#before-letting-an-early-learner-change-the-cost-of-practice)
share a prediction across problems. What if we could
share the actual work instead? A whole solution that
also works on a later problem could save its entire
search. It is possible that only cheap solutions recur.

* Use only verified practice in the existing `d28z`
  jobs, before learning a library. Take generating
  source groups in the same orders as the temporary
  learner, holding out the current group. Track whether
  a prior verified program is exactly the final program
  for each practice request. Separately allow **any**
  earlier verified program that passes the original
  practice checks unmodified. Include previously unsolved
  requests in this second diagnostic. Also measure
  freezing the set after the opening 25% of groups and
  sharing at the usual doubling boundaries. Do not use
  source identity to choose an answer.
* Replay only between training requests. Check earlier
  programs in batches on one shown pair using the bounded
  VM, pass unknowns through, and replay actual candidates
  with the independent grader. Check every known exact
  match, including the identity program if present.
  Report unresolved checks. No claim of a proof of
  equivalence for all inputs. Random order is shared
  within each source group and repeated orders measure
  the same base traces.
* Report share of practice solved by reuse, CPU and
  attempts it could displace, outcomes on expensive
  requests past 20k and additional coverage in points.
  This is an optimistic projection that keeps the
  original future programs, charges no retrieval and
  assumes immediate acceptance of a valid substitute.
  Replacing a path with the exact same path preserves
  the history. Substitution can change it. Expect the share of requests to be at least
  double the share of CPU. Advance to paid practice if
  either a schedule with at most three updates saves
  10% of CPU in this projection or rescues 2 points
  of all requests. Otherwise use prices for generalization.
  No later deployment, dev or test. Prefix `d28ag`.
  2026-12-28 Pacific.

## Complete answers recur mainly on cheap requests

![Reuse and early learning during practice](../reports/learning-value-20261221/practice-shortcuts.png)

**Even immediate, free, perfect reuse would displace
only 1.70% of recorded search CPU.** It covers 10.25%
of requests, including a possible 1.01 points of extra
practice coverage. Most reuse is of the exact same
program. No paid follow-up passed the screen.

| When to share verified programs | Same answer | Any correct reuse | Extra coverage | Attempts saved | Search CPU saved |
|---|---:|---:|---:|---:|---:|
| Freeze after first 25% | 3.45% | 4.38% | +0.45 points | 0.79% | 0.71% |
| After 12.5%, 25% and 50% | 5.82% | 7.19% | +0.75 points | 1.21% | 1.13% |
| After every group | 8.50% | 10.25% | +1.01 points | 1.84% | 1.70% |

Even with continuous updates, on requests lasting past
20k attempts, reuse covers just 2.03%, including 0.40
points of new coverage, at 0.82% of that subset's
search CPU. Exact matches cover 1.41% there. Over the
entire workload, exact matches alone could save 1.37%
of attempts and 1.31% of search CPU. The more generous
CPU estimate ranged from 1.28% to 2.39% across orders
and folds. No check remained unresolved. All known
exact matches replayed.

These are projections before lookup cost, with the
original stream of programs available after each
group even when reuse might change it. They count
the time previously spent looking for a program.
They exclude learning, verification and any change
in future solutions. This leaves scope for sharing
parts of a computation or ideas for solving a new
problem. `d28ag-results.json`, `d28ag.log`,
`launch/d28aggrid.py` and `launch/plot-practice-shortcuts.py`. 2026-12-29 Pacific.
