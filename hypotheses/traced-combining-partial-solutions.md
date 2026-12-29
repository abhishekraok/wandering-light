# Do two incomplete answers teach a conditional program?

## Before collecting partial programs, 2026-12-21 Pacific

The [partial credit pilot](traced-learning-from-partial-solutions.md)
found a useful early signal, though repricing with a restart
failed to beat simply searching longer. Try a different use of
the work. At failure, find predicates that divide the examples
into questions the solver has **already answered**. Each answer
only needs to solve its own side. This takes the divide and
conquer idea from [Alur, Radhakrishna and Udupa](https://arjunradhakrishna.github.io/publications/tacas2017.pdf)
and applies it to the executions a learned solver retains for
other purposes.

* At a genuine attempt limit or exhaustion, look at expressions
  already computed on all the shown examples. Index by mask of
  examples matched. Treat a column of zeros and ones giving
  both outputs as a possible predicate. Find the cheapest
  expression matching at least the true examples, and similarly
  the false examples. Keep cheapest representatives of masks.
  Combine them with the machine's conditional operation.
  A predicate and its complement only need one representative.
  Consider up to 32 partitions by price. The actual stack program
  must pass forward replay. Charge extraction, ranking and
  verification. Reserve a final attempt for making a proposal
  even though no new word execution constructs the answer.
  Include an unchanged control at the full budget. This does
  not alter earlier answers, including earlier incorrect fits.
* Evaluate capacity first. Compare at 10k and 50k on traced
  tune, holding the corrected policy, learned vocabulary,
  delayed forward computation and 10% joins fixed. Measure
  the gain from the cheapest completion and the upper bound
  if an oracle chose among the retained partitions. Measure
  how many completed programs still fail to generalize.
  Only use held-out answer labels for scoring after the
  search has returned. Keep tune and development outside
  all training, including any task feature fit.
* Expect many accidental agreements on the small examples.
  Fit a regularized logistic preference only if the oracle
  adds a point at either budget or 1.5 points on 4+. Train
  on mining groups, predicting independent correctness from
  the costs, expression shapes, support and redundancy of
  the branches. Compare cheapest, most balanced, learned,
  and a shuffled-label fit. No task IDs, reference metadata
  or reference solutions. Verify whether the learned order
  helps and compare to the original policy with 25%, 50%,
  then 100% more work if necessary to cover CPU and elapsed.
  Use warm binaries and repeat close comparisons in alternating
  orders. Count training separately as well as in the system.
* Advance at one point overall over the first covering
  control with no 4+ regression, or a gain of at least
  two points at 4+ without an overall loss at one cap
  and at most half a point lost at the other. Require
  independent confirmation on excluded training groups
  with a positive paired interval before making any claims
  and a separate registration before any dev run. A
  gain over first fit alone measures composition. To
  attribute it to learned selection, require superiority to
  simple choice among the exact same proposals as well.

Evidence under `checkpoints/learning-value-20261221/` in
the main checkout. The locked test stays untouched.

## The missing program is absent even with perfect selection

| Traced tune | Original | Cheapest conditional as fallback | Oracle over partitions | Oracle at 4+ |
|---|---:|---:|---:|---:|
| 10k | 71.48% | 71.48% | 71.48% | 59.29% |
| 50k | 73.88% | 73.88% | 73.88% | 64.60% |

The chart supplies a conditional matching all shown answers
for 3.09% of problems at 10k and 2.75% at 50k. **0.00% of
these completions generalize**, even with an oracle choosing
among the retained partitions. The corresponding 4+ rates
equal the original ones. No ranking experiment or further
timing controls. The evidence applies to these partitions
and their cheapest representatives. Restricting predicates
to already computed binary columns and requiring both
branches to run everywhere can exclude useful programs.

For each cell, search used one fewer attempt to leave
room for the conditional. Its program ran through the
ordinary VM on all visible inputs before submission. The
oracle was calculated after grading, in a separate process.
Job CPU and elapsed changed by +10.96% and +5.19% at 10k,
−2.46% and −6.81% at 50k. Single timings only. The audit
reproduced every grade and extraction reported no truncation.
Evidence in `launch/{branch-src/,branches.py,branch.py,branchcheck.py,branch-tune.sh}`,
`br{10,50}-proof.json` and `audit-br{10,50}.json`.

## Before teaching a rule only where a default fails

An unused alternative in a
[conditional program](https://arxiv.org/abs/1505.05868)
need not even be defined on a request. Likewise
the [predicate](https://www.cis.upenn.edu/~alur/Tacas17.pdf)
does not need a label when either answer works.
Can the solver create easier training examples
for itself by removing these obligations?
The previous chart experiment tried to combine
existing solutions. Here feed the parts to the
trained solver as new questions. Begin where
[each element supplies an example](traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources).

* Use the same verified one-pass policy, 100k
  practice, all excluded training sources and
  tune separately. No dev or test. Require
  nonempty evidence of both choices on the
  shown pairs. For list output start with an
  aligned, same-length list as a default. Also
  try a constant zero, one or the current index
  as the default with a learned length. For
  scalar results use identity on any input or
  zero or one. No hand labels for a predicate.
  Restrict the answers to integers, retaining
  all input arguments.
* Teach the exception program on just the places
  where this default disagrees. First learn
  a gate for this exact set of changes. As an
  alternative, remove constraints for locations
  where the exception works equally well. The
  code for the unchosen expression may fail.
  Also try merely recognizing a true value
  (nonzero) or a false value (zero) as fixed
  predicates after projecting an ordinary
  integer expression to a bit when possible.
  Keep the same policy, 10% joins and up to
  10k and 100k attempts per question. Check
  ordinary indexed search, the same questions
  with fixed function prices and with the
  full solver. Think of the larger budgets
  as an opportunity test. No speed claim.
* Generate without knowledge of any correctness
  label. Search all distinct examples when
  possible. With more than 16, spread across
  them and check every shown example on replay.
  For each proposal actually emit a conditional
  stack program, executing only the chosen
  branch, inside a map if needed. Keep visible
  fits frozen before grading. Order proposals
  by total subprogram cost, preferring input
  defaults and the strict gate on ties. Compare
  using the first fit on unanswered questions
  and perfect choice including earlier errors.
  Show how much remains beyond the union of
  ordinary and independently indexed search,
  and what comes from relaxing the condition.
* Expect more help on structured than scalar
  answers. Pursue live timing for an extra
  0.25 points overall on blanks or one point
  on 4+ at either budget on excluded sources.
  If perfect choice adds at least one point
  overall including previous errors, look for a
  preference learnable on training sources.
  No tuning the defaults to task content.
  Evidence prefix `d28ew` under the existing
  checkpoint directory. 2026-12-29 Pacific.

## Label only the choices that matter

![Gains beyond whole and indexed controls](../reports/learning-value-20261221/learning-an-exception.png)

**Try the smaller search live.** Teaching the
correction with just the disagreements, then
learning a condition, recovered 0.39% of all
requests on excluded training sources. Requiring
the condition to predict every disagreement
recovered 0.19%. Neither version recovered
anything on tune after the controls.

| Attempts per question and prices | Strict only | Either | Wrong | 4+ gain | Perfect choice |
|---|---:|---:|---:|---:|---:|
| 10k learned | 0.19% | 0.39% | 0.44% | 0.84% | 0.97% |
| 10k fixed | 0.29% | 0.29% | 0.34% | 0.70% | 1.75% |
| 100k learned | 0.24% | 0.34% | 1.22% | 0.70% | 1.02% |
| 100k fixed | 0.29% | 0.49% | 1.12% | 0.98% | 2.24% |

* The first columns give additional correct or
  wrong submissions as shares of the full group
  (4+ within that band). Only try a conditional
  where ordinary 100k search, the learned indexed
  solver and fitting the parts without a condition
  all left the task unanswered. On eligible tasks
  the latter controls used the row's budget and
  learned prices throughout, even for comparisons
  against fixed prices. All used the learned
  vocabulary. No correction for cost here.
* Perfect choice lets us repair any earlier wrong
  answer too. At 10k with learned prices, 0.34%
  of requests needed the relaxed labels for this
  gain. Perfect selection across prices and budgets
  could add 2.29 points beyond the union of both
  learned control budgets, 2.75 on tune. Look for
  an inexpensive signal that a repair will help.
* Against the actual [10% reserve](traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources)
  on excluded sources, 10k learned questions
  could add 0.29 points solved and 0.15 wrong
  on lists, 0.10 solved and 0.29 wrong on
  scalars, measured over all requests. That
  decomposition is exploratory.
* Verified scalar and map assembly including an
  undefined unused branch. Froze the candidates
  before independent replay and checked the
  overlapping indexed answers against the earlier
  recurrence study. See `d28ew-frozen.json`,
  `d28ew-grades.json`, `d28ew-results.json`,
  `d28ewtoy.log`, `launch/d28ewparts.py`,
  `launch/d28ewgrid.py` and `launch/d28ewsum.py`
  under `checkpoints/learning-value-20261221/`.
  Registration `d2359b49`. 2026-12-29 Pacific.

## Before paying for a second rule

Does learning from the exceptions leave a gain
after charging for finding the programs, deciding
where they apply, and checking the final answer?

* Freeze the same one-pass models. Use 100k
  search with the 10% indexed reserve. After
  a miss only, try 10k learned questions as
  above. Also restrict this to list output,
  require strict labels only, or keep the
  vocabulary but use fixed prices on the extra
  questions. Aim to preserve exactly the
  selections in the frozen diagnostic. Any
  shortcut in checking visible candidates must
  preserve the first fit here. Include the
  ordinary grader, replay every submission
  independently, and count every subcall.
* First screen on all excluded training sources.
  Advance gains of at least 0.25 points overall,
  positive on 4+, with at most 0.50 more wrong.
  Compare the survivors with ordinary search
  and the 10% reserve alone. Take medians of
  rotated complete deployments. For each
  control take the first budget covering both
  clocks, starting at 100k, then 105k, 110k,
  125k, 150k, 200k and doubling if needed.
  Include the common cost of practice and fit.
* Expect the list restriction to buy the most
  gain per second. Use the same thresholds
  against the covered 10% control and ask that
  both solve and 4+ also beat covered ordinary.
  Pick the largest gain over the covered 10%
  control, breaking ties by fewer wrong and
  then less CPU. Register before moving to
  reused dev. No test. Evidence prefix `d28fb`.
  2026-12-29 Pacific.

## Before predicting the reliability of a plan from its parts

Always substituting the first 10k fixed-price
conditional answer on already answered questions
would repair 1.56% of all excluded requests but
spoil 14.17% after the 10% reserve. The earlier
[estimate of accidental fits](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision)
learns from practice. Could the same estimate
transfer to the new questions a solver creates for
itself? This needs no labels for the parts.

* Use the ordinary 100k answers on tune and
  excluded training sources, for which we have
  complete operation traces. Restrict edits to
  these submissions. Use the same frozen 10k
  conditional proposals under learned or fixed
  prices. Regenerate the visible subquestions
  to obtain the trace for each part. Check
  decisions against the archive before evaluating
  any change. No new dev or test.
* On the matching complementary practice only,
  fit logistic regression to predict correctness
  of first fits from log attempts, output
  permutation surprise and relative compression
  length. Also try adding operation frequencies,
  program size and search counters as in the
  earlier work. Apply the same model to each
  searched part and to the original answer.
  Bound features to the training range since
  some induced questions have more observations.
  Treat copied defaults, forced lengths and
  explicit zero tests as certain. That optimistic
  assumption is a source of potential errors.
* Multiply the probabilities for the searched
  parts, ignoring dependence, or take the minimum.
  Pick the most reliable visible alternative under
  each rule. Prefer the original on ties. Also
  compare the cheapest fit alone, a fourfold
  odds margin, and allowing a review only for
  initial confidence below 50%. Compare with
  trusting whichever answer used fewer search
  attempts in its parts, preferring the shorter
  expanded program, and perfect selection. Track
  the share of search work that would be needed
  to find the candidates. Freeze the choices
  before scoring them.
* Primary rule is the product with the simple
  predictor on fixed prices. Expect the extra
  information about how much was observed to
  beat trusting effort alone. For live timing
  require at least 0.50 points net gain in solve
  rate over unchanged answers on excluded sources,
  positive on 4+, and no loss on tune. If none
  passes, check how much of the benefit survives
  even perfect choice on the requests marked
  uncertain. Treat as exploratory. Evidence
  prefix `d28fc`. 2026-12-29 Pacific.

## Conditional search falls just short at covered cost

![Complete costs of learning an exception](../reports/learning-value-20261221/cost-of-learning-exceptions.png)

**Keep the indexed reserve alone.** On excluded
training sources, allowing a second rule improved
on a longer indexed search by 0.244 points
[−0.14, 0.63]. It missed the 0.25 criterion.
At 4+ the difference was +0.56 [−0.28, 1.45].
Wrong answers rose by 0.29 [−0.05, 0.67].
No move to dev.

| Search | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Ordinary 125k | 75.89% | 61.94% | 17.54% | −0.72% | −0.27% |
| Reserve 125k | 76.52% | 63.34% | 17.83% | reference | reference |
| Reserve 100k | 76.38% | 63.06% | 17.68% | −3.85% | −3.00% |
| Then fixed prices | 76.67% | 63.76% | 18.02% | −1.93% | −0.85% |
| Then lists only | 76.67% | 63.90% | 17.83% | −2.20% | −1.03% |
| Then all eligible | 76.77% | 63.90% | 18.12% | −1.86% | −0.65% |

* All additions followed a blank after 100k
  with the 10% indexed reserve. Strict labels
  alone reached 76.57% with 18.12% wrong and
  failed the initial screen. With all eligible
  requests and both labelings, the gain over
  **ordinary** 125k was 0.88 [0.34, 1.43].
  That includes the gain from the reserve.
  Intervals are 95% paired by generating source.
* Each control first covered both clocks at
  125k, using medians of rotated deployments plus
  the common one-pass practice and fit. Costs
  include grading. Screened candidates with the
  bounded evaluator, used ordinary evaluation for
  unknowns, and independently replayed all
  submissions. The earlier frozen choices and all
  repeated decisions agreed exactly.
* The initial drivers passed an argument list to
  a configuration check and omitted the action
  summary for a conditional answer. Both stopped
  without a complete run (`d28fb.log`,
  `d28fbv.log`). Restarted from scratch, fixing
  reporting only. In `checkpoints/learning-value-20261221/`
  see `d28fbw-screen.json`, `d28fbw-timings.json`,
  `d28fbw-results.json`, `launch/d28fbgrid.py`,
  `launch/d28fbrun.py` and `launch/d28fbcell.sh`.
  Registration `0decf40a`. 2026-12-29 Pacific.

## Confidence on whole answers misses useful repairs

![Reliability of parts compared with earlier answers](../reports/learning-value-20261221/scoring-conditional-repairs.png)

**Leave existing answers alone.** With 10k
fixed-price questions, perfect choice among the
conditional alternatives could repair 2.05% of
all requests after ordinary search. The simple
predictor assigned less than 50% confidence to
the original on 1.02% of requests. Even perfect
choice on that subset could repair 0.00%. For
the fuller model those shares were 4.82% and
0.15%.

| Prefer a repair by | Repaired | Spoiled | Net points | 4+ net | Tune net |
|---|---:|---:|---:|---:|---:|
| First available | 1.56% | 14.08% | −12.52 | −14.47 | −18.90 |
| Fewer attempts | 0.83% | 3.90% | −3.07 | −3.65 | −3.78 |
| Shorter final program | 0.24% | 1.46% | −1.22 | −2.25 | −3.78 |
| Full predictor, product | 0.05% | 0.44% | −0.39 | −0.42 | −1.03 |
| Simple predictor, minimum | 0.05% | 0.15% | −0.10 | 0.00 | −0.34 |
| Simple predictor, product | 0.00% | 0.10% | −0.10 | 0.00 | −0.34 |

* Excluded sources except the last column.
  Compared with the ordinary 100k solver
  at 75.74%. All blanks stay blank. The
  primary decision changed 0.49% of requests.
  Generating its options required 48.85%
  extra attempts. With learned prices on the
  new questions this took 40.80% extra
  attempts, and the primary decision lost
  0.29 points. Perfect choice then offered
  just 1.27 points. No timing run.
* Reconstructed the visible questions with
  each part's search statistics, checked every
  candidate against the original frozen choices
  in order, then checked the chosen indices and
  scored them from the independent replay.
  Confidence has to transfer to a different
  distribution of questions and to plans with
  dependent parts. The failure does not isolate
  either effect. See `d28fc-frozen.json`,
  `d28fc-results.json`, `launch/d28fcparts.py`,
  `launch/d28fcfit.py`, `launch/d28fcgrid.py`
  and `launch/d28fcsum.py` in the same directory.
  Registration `aff105dc`. 2026-12-29 Pacific.

## Before letting prior inventions propose the split

A function learned in an earlier search may
agree with only part of a request. That can
still tell us where to ask the next question.
Instead of choosing an input or a literal as
the default by hand, search for a partial
explanation in the available functions.

* Use the same excluded training sources and
  also tune. Start after a blank from ordinary
  search or the 10% indexed reserve, measuring
  these separately where available. Do not use
  correctness to schedule work. Keep the
  one-pass policy, 100k main attempt limit and
  10k per inferred question with 10% joins.
  Compare with the previous defaults at the
  same subquestion limit. Control for the effect
  of learned functions by excluding them just
  from the default proposals. Keep the rest of
  the solver identical.
* Use either the whole request or the expanded
  examples for a list element. In addition to
  reads, try applying a single available function
  to any compatible input arguments. Keep
  partial agreement masks, counting a failed
  bounded probe as disagreement. Solve the
  exception, remove ambiguous labels and fit
  the condition as above. Share identical
  questions. Compare equal match patterns
  as well as new ones. Score full explanations
  from the initial probes separately.
* Prefer coverage with evidence from different
  outputs, breaking ties by price. Compare
  fraction covered alone, price alone, and
  random ordering with a fixed seed. Try the
  first 1, 4 and 16 distinct partial masks per
  order. Retain a representative for each mask,
  but test the ability of alternative expressions
  for the same mask to generalize too. Use
  fixed prices or the existing predictor on
  the whole subproblem to rank partial functions.
  Replay the entire conditional on all shown
  examples before submission. Freeze before
  checking unseen answers.
* Expect learned functions to supply useful
  masks that primitives cannot propose. For
  a transfer claim require at least 0.25 points
  of additional opportunity over previous and
  primitive defaults, overall or 0.75 on 4+.
  For a live comparison require 0.50 points of
  actual new solves on excluded sources over
  the 10% reserve, positive 4+ change and at
  most 0.50 points more wrong. Check how much
  remains after the earlier conditional route.
  Report gains on all requests. No dev or test.
  Prefix `d28fd`. 2026-12-29 Pacific.

## New splits rarely produce new answers

![Effect of learned functions on the proposed splits](../reports/learning-value-20261221/splitting-by-invention.png)

**Distinct splits overstate the value of prior
inventions.** After the 10% reserve, 35.49% of
distinct partial agreement patterns on excluded
training sources required a learned function in
the default menu. Among tested splits, even
perfect choice with those new patterns added
only 0.05 points over earlier defaults, direct
fits and primitive proposals. On 4+ this
was 0.14 points.

| Defaults in order | Solved | Wrong | 4+ gain | Perfect choice | More attempts |
|---|---:|---:|---:|---:|---:|
| Primitive, diverse | 0.39% | 1.12% | 0.70% | 0.49% | +23.00% |
| All, diverse | 0.44% | 1.27% | 0.84% | 0.54% | +23.16% |
| All, most matches | 0.44% | 1.27% | 0.84% | 0.54% | +22.62% |
| All, lowest price | 0.44% | 1.17% | 0.84% | 0.49% | +24.91% |
| All, random | 0.34% | 1.02% | 0.56% | 0.34% | +26.78% |

* These are additional answers over the whole
  evaluation group, after the 10% reserve.
  Try up to 16 distinct splits with learned
  prices. Diverse adds the square root of
  the match frequency for each distinct output.
  Fixed prices on defaults in this order also
  gave 0.44% solved and 1.27% wrong. Stopping
  at the first split gave 0.39% and 0.88% with
  3.94% extra attempts. Reusing questions is
  counted. Probing for defaults and verifying
  the programs are additional costs.
* The candidate pool included other expressions
  with the same split, sampling a second expression
  and the cheapest primitive and learned options.
  They offered no further gain over perfect
  selection in the diverse order with all functions.
  No unconditional default solved a remaining
  request after the reserve. The union of the
  explored splits added at most 0.15 points
  beyond the earlier conditional candidates,
  0.10 after ordinary search alone and 0.00
  on tune. No live timing.
* Froze proposals before replaying every
  distinct submission. Under the same checkpoint
  directory see `d28fd-frozen.json`,
  `d28fd-checked.json`, `d28fd-results.json`,
  `launch/d28fdparts.py`, `launch/d28fdgrid.py`
  and `launch/d28fdsum.py`. Registration
  `b317d722`. 2026-12-29 Pacific.
