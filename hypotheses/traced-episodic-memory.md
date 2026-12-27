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
