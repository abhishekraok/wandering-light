# Can a solver improve by asking itself a simpler question?

## Before solving inferred goals, 2026-12-25 Pacific

An [early subgoal](traced-synthesizing-inverses.md#can-the-solver-act-on-its-subgoals-earlier)
could match a computation in a chart. It could not change the program
distribution that grew the chart. If we know how to remove a possible
last step, we have a new programming problem with its own examples.
Give that problem to the **same trained solver**. A solution can cost
less to find under the new question, even when the final program is
identical. This reuses a learner rather than requiring an expert
decomposition or a learned interpreter.

Related ideas include [execution decomposition](https://arxiv.org/abs/2307.13883),
[bidirectional program search](https://arxiv.org/abs/2110.11536)
and [choosing subproblems that a particular solver can solve](https://arxiv.org/abs/2608.03461).
Here the learner constructs possible subgoals from observed inverse
behaviors. Test the value of reconditioning on the subgoal separately
from spending more work on a new search tree.

* Begin with the corrected student and its learned inverses at
  10k and 50k on tune. On an ordinary miss only, form new goal
  columns by applying a learned inverse to the target and, when
  needed, a cheap known argument. Use task inputs and zero-argument
  bank entries as the initial known arguments. Check types, require
  exact forward agreement on every shown pair, discard duplicates
  and the original problem. Rank by price of inverse, last step and
  known operand. Keep the original input stack. Combine by substituting
  a returned path at the inferred hole, including repeated arguments.
  Replay the **whole** expanded program on all shown examples before
  any submission. Use ordinary grading independently. Neither solver
  receives a grade, held-out pair or source metadata.
* Screen one, four or sixteen distinct subgoals under one additional
  budget of 25% or 100%. Charge probes, candidate calls and final
  replay as well as solver attempts. Include generation, re-encoding,
  startup and extra checks on the CPU and monotonic elapsed clocks.
  Compare with continuing the original search at a higher cap, using
  the original costs on the child goal, and shuffling the valid goals.
  Try a short unconditioned fallback before any learned ordering.
  For a cost survivor, compare an integrated version that holds back
  the same fraction of its original attempts. Keep the original
  price and learned menu on the direct portion.
* A separate learned ordering may follow if good solutions exist
  well below the front of the queue. Collect the same proposals on
  mining questions. Reward decompositions that lead to verified
  solutions under a small cap, and distinguish fitting shown examples
  from generalization. Compare predicting solution probability,
  imitating accepted decompositions and ordering by price alone.
  Estimate generalization on excluded source groups. Include all
  labeling costs in the training bill. Never train on tune or dev.
* Predict that redirecting search recovers more 4+ solutions than
  spending the same compute on the original goal. Require a point
  gain and positive 4+ at one cap, no loss above half a point at
  the other, or at least 10% less solver CPU at equal or better
  solve rate. A claim for reconditioning needs a gain over using
  unchanged costs. Reinvest savings on the cheaper side at 25%,
  50%, 100% more attempts, then 200% and double as needed to
  cover both clocks. Compare the first covering budgets. Check
  order repeats and positive 95% intervals paired by generating
  program on held-out training groups before any dev registration.
  Keep the locked test closed.

Private pilots under `checkpoints/learning-value-20261221/` in the
main checkout.

## Can we teach the same solver to work inside a loop?

Registered 2026-12-26 Pacific. Also try deriving **new
examples for a function**. If an input list and the
target always have equal length, aligning their elements
makes many examples for the body of a map. In this case
the recursive call changes what the inputs represent as
well as what the result should be. Use the same policy
and search again on the resulting problem.

A previous [top-level map test](root-map-search.md)
had too few applicable problems on a different corpus.
[Substituting familiar bodies](traced-reusing-operation-contexts.md)
does not infer a problem for the body. This variant
takes the map and filter deductions of
[Feser, Chaudhuri and Dillig](https://www.cs.utexas.edu/~swarat/pubs/pldi15.pdf)
as a starting point.

* First look for opportunity on excluded **training**
  sources. Use the [ungraded 25k learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search)
  and 100k deployment. Count tasks where this route
  could apply, when the original solver has no answer,
  and when its answer would need correcting. Report
  shares of all requests, including 4+ separately.
  Compute eligibility solely from the shown pairs.
* Require a list input and a list output throughout.
  Check whether the aligned elements determine the
  outputs consistently. Also allow an extra argument
  shared across a list, the position, or a second list
  zipped to the shorter length. For filters require
  that a deterministic keep/discard label on an
  element can explain all appearances of that element
  and the resulting list in order. Try filters with
  and without a shared argument. Exclude empty sets
  of inferred examples. Check the deductions with
  synthetic data. Include trivially consistent targets
  and report the union as an optimistic bound for the
  specified routes.
* Predict at least 1% of all requests are eligible
  misses. If so, test solving the inferred problems
  on tune with an extra allowance of 10% or 25% on
  misses only. Recheck whole programs before submission,
  pay for every additional call and compare to extending
  the original search. Require a point of improvement
  at covered cost with no 4+ loss before repeating on
  excluded sources. If the opportunity lies mainly in
  wrong answers, first check the same bound after
  requiring each inferred output to arise in a
  consistent, varying mapping. No access to the grade
  during solving, no dev or locked test. Evidence
  prefix `elem` in `checkpoints/learning-value-20261221/`.

## There is just enough room to test the idea

**On 1.46% of all requests, search returned no
answer and consistent inner examples exist.** Here and
in the table the denominator includes solved requests
as well. Every eligible miss permits varying outputs
on some route. On 4+ the possible recovery is 3.37
points.

| Route | Already solved | Missed | Wrong | Eligible |
|---|---:|---:|---:|---:|
| Element | 2.19% | 0.62% | 0.55% | 3.36% |
| With position | 2.58% | 1.09% | 0.67% | 4.34% |
| With shared argument | 1.72% | 0.58% | 0.47% | 2.78% |
| Zip | 0.08% | 0.16% | 0.19% | 0.44% |
| Filter | 1.45% | 0.02% | 0.49% | 1.95% |
| Filter with shared argument | 1.53% | 0.00% | 0.47% | 2.00% |
| Any | 6.14% | 1.46% | 1.41% | 9.01% |
| Any varying | 5.68% | 1.46% | 1.23% | 8.38% |

The rows overlap. A position can always be supplied
even if the solution ignores it. Consistency on the
given pairs need not imply that an affordable program
exists, or that one will generalize. Checked synthetic
cases including duplicated elements and conflicting
labels. See `launch/elemtest.py`, `elem-proof.log` and
`elem-results.json` in the same directory. Training
sources and orders together, 2026-12-26 Pacific.

### Before solving the smaller problems

Retry only ordinary misses at 100k on tune, using
order zero of the same ungraded learner. Prefer plain
map, then map with another argument, zip, map with
position and filters. Keep distinct inferred pairs in
order and take up to the native example limit. Share
the extra attempts among eligible routes. Charge a
full visible recheck across the original inputs for
each proposal. Drop any that fail, including omitted
examples. Run separate controls with the original
prices and with equal prices inside the loop. All
three see the same outer solver. Give ordinary search
10%, 25% and then 50% or more extra work until it
covers both clocks. Require a positive change from
recomputing prices to credit using the inferred
question for guidance. Check all eligible misses for
coverage and independently replay submissions.

Add a control before running. The existing [indexed
solver](traced-fragment-search.md#reusing-the-search-policy-inside-inferred-list-computations)
can supply positions and aligned values, and solve
a separate length problem. It can also infer a filter.
Run that solver after the identical ordinary miss with
the same extra allowance. The new variant omits original
inputs except for a single optional captured value,
uses equal lengths or zip to determine length directly,
and requires consistency across the full deduplicated
inner problem. Do not attribute any benefit to these
simplifications without a gain against the existing
path. This changes when the comparison invokes indexed
search from its usual half split.

## The shorter route ties an ordinary extension

**Keep the existing indexed solver.** On tune, only
0.69% of all requests were both eligible and unanswered. With either
extra allowance they add 0.34 points, all from maps
with position. The same amount of extra direct search
covers the new solver on both clocks and ties it.
The broader indexed path adds 0.69 points and raises
the 4+ rate by 0.88 points. None pass the one-point
improvement rule.

| Solver | Extra limit | Solve | 4+ | Wrong | Search CPU | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | — | 72.16% | 61.95% | 20.96% | — | — | — |
| New examples | 10% | 72.51% | 61.95% | 20.96% | +4.43% | +4.44% | +1.91% |
| Existing indexed | 10% | 72.85% | 62.83% | 20.96% | +3.47% | +3.54% | +1.25% |
| Direct | 10% | 72.51% | 61.95% | 20.62% | +10.39% | +7.99% | +3.36% |
| New examples | 25% | 72.51% | 61.95% | 20.96% | +1.53% | +0.98% | −0.48% |
| Existing indexed | 25% | 72.85% | 62.83% | 20.96% | +9.60% | +8.37% | +4.94% |
| Direct | 25% | 72.51% | 61.95% | 20.96% | +17.70% | +13.19% | +8.31% |

Keeping the old prices or setting them equal inside
the loop gives the same new solve rates and error
rates. No evidence of an advantage from reconditioning
here. All paths start from the same trained learner.
Single deployment timings include deriving the new
questions, checking whole programs and grading.
Checked route eligibility, attempts, first answers
and grades. See `launch/{elemloops.py,elemloops_test.py,elemlive.py,elemgrid.py}`,
`inferred-loops.log`, `elemt-results.json` and
`audit-elemt.json` in the same directory. No dev or
test. 2026-12-26 Pacific.

## Changing the question loses to continuing the original search

**Keep the original goal.** Asking a fresh question on
a miss looked useful at the initial limit on tune.
Giving the same solver twice the original attempts
directly already matches or beats the best result,
including 4+, with lower CPU and elapsed than those
restarts. Even the shuffled choices match the best
four-goal rate. No reason here to fit a goal selector.

| Use of extra attempts | 10k | 4+ | Job CPU / elapsed | 50k | 4+ | Job CPU / elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Stop | 71.82% | 59.29% | — | 74.91% | 66.37% | — |
| One goal, new prices | 72.85% | 60.18% | +19.5% / +23.2% | 75.60% | 66.37% | +34.7% / +32.1% |
| One goal, old prices | 72.51% | 59.29% | +15.1% / +17.2% | 75.60% | 66.37% | +31.2% / +29.3% |
| Four goals, new prices | 72.51% | 59.29% | +21.6% / +22.6% | 75.95% | 67.26% | +34.9% / +33.6% |
| Four shuffled goals | 72.51% | 59.29% | +39.6% / +32.5% | 75.95% | 67.26% | +39.4% / +35.1% |
| Direct, double | 73.54% | 62.83% | +14.8% / +11.9% | 75.95% | 69.03% | +30.0% / +26.8% |
| Direct, triple | 74.57% | 65.49% | +34.7% / +24.1% | 76.29% | 69.91% | +65.4% / +55.0% |

The goal rows share one additional full allowance.
The triple cap first covers both clocks for the two
new-price candidates passing the initial solve screen.
At 25% extra, or splitting across sixteen goals,
none passes the initial screen. These are single
timings with a shared trained policy and inverse menu.
Disabled search reproduced the programs and attempts.
Independent grades agree.

The direct comparison stopped after the 10k audit when
a missing newline joined the log reader and analysis
commands. Reused the timed cells and completed the
analysis and 50k comparison. See `launch/subsolve.py`,
`new-goal-ss.log`, `ordinary-extensions.log`,
`ordinary-remaining.log`, `ss{10,50}-proof.json`,
`sse{10,50}-proof.json` and the corresponding audits
in the same directory. No dev or test. 2026-12-26 Pacific.

## Before reserving a small budget to answer a different question

The [recurrence diagnostic](traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state)
found room to recover 0.93% of all requests
on earlier blanks with the existing indexed
solver. Does that pay with the current one-pass
learner? The earlier ungraded comparison did
not test this combination on excluded sources.

* Use 100k verified practice, PCG and the same
  96 functions. Within 100k deployment on each
  excluded fold, reserve 10% for decomposing
  list requests after an ordinary miss. Compare
  ordinary 100k search, the existing 50% reserve,
  and an extra 10k on list misses without cutting
  the ordinary 100k. Keep the same price policy
  on the new length, item and filter questions.
  Check the 10% reserve with the prices of the
  original question throughout, and with fixed
  prices on the new questions. These share the
  same learned vocabulary. See whether learning
  is helping inside the follow-up search.
* Use a single rotation as a screen on all
  excluded sources. Verify the unchanged
  control, attempts, learned model and grades.
  Include final grading in timing. The practice
  and fit are identical and cancel. Count them
  again for a confirmed comparison. Expect the
  small reserve to improve solve rate and keep
  more ordinary solutions than the half reserve.
  Require at least 0.25 points overall at 100k
  with 4+ ahead and at most half a point of
  added errors. Also screen the extension with
  those same criteria. If more than one passes,
  prefer a method using at most 100k. Prefer the
  simpler existing method if within 0.10 points.
* For a survivor, repeat with rotated timings
  including the ordinary policy at 100k and the
  next higher limits of 105k, 110k, 125k, 150k,
  200k and doubling until median CPU and elapsed
  both cover the treatment. Select by time only.
  For a dev test require at least 0.25 points
  at covering cost, a positive mean on 4+ and
  no more than half a point of additional errors.
  Pair uncertainty by source. Credit applying
  the policy to the inferred questions only
  with a lead over both price controls. No dev
  or locked test in this stage. Prefix
  `d28es` under `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A small reserve pays on excluded sources

![Costs and price controls for an inferred question](../reports/learning-value-20261221/reserve-for-inferred-questions.png)

**Test 10% on dev.** Reserve it only on
requests for lists. When direct search fails,
try a filter or a length and an item rule
and check the assembled program. Against
ordinary 105k, the first limit covering
both median times, this gave +0.63 points
[0.24, 1.07] overall and +1.54 [0.55, 2.66]
on 4+ with +0.24 [−0.05, 0.54] wrong.
These are 95% intervals paired by source.
Most of the gain survives without asking
the model to set fresh prices on the new
questions.

| Method at 100k | Solved | 4+ | Wrong | Deployment CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Ordinary | 75.74% | 61.52% | 17.29% | reference | reference |
| Reserve 50% | 76.08% | 62.36% | 17.78% | −2.86% | −3.12% |
| Reserve 10%, fixed prices inside | 76.23% | 62.64% | 17.58% | +1.01% | +0.89% |
| Reserve 10%, original prices inside | 76.28% | 62.78% | 17.54% | +1.74% | +1.85% |
| Reserve 10%, price each question | 76.38% | 63.06% | 17.68% | +1.97% | +1.71% |
| Keep 100k and add another 10k | 76.52% | 63.34% | 17.63% | +4.42% | +4.13% |

* The table is the initial screen. All
  alternatives passed. Repricing led fixed
  prices by 0.15 points [0.00, 0.34] and
  keeping the first prices by 0.10 [−0.10,
  0.29]. Both intervals include zero. All
  methods shared learned functions and the
  first price prediction. The 10% reserve
  gained 0.78% and lost 0.15% of requests
  against ordinary search. Its 0.29 point
  lead over 50% at equal limits may shrink
  if we spend the time saved by 50%.
* In the repeated comparison, 10% at 100k
  used 0.71% more CPU and 0.68% more elapsed
  than ordinary 100k including the common
  verified practice and fit. It used 0.19%
  less CPU and 0.11% less elapsed than ordinary
  105k, with 5.52% fewer attempts. Both clocks
  were covered in every rotation. The margin
  is small. Ordinary 105k solved 75.74%
  with 17.44% wrong. All repeated rows agreed
  apart from timings. Independently replayed
  submissions. No dev or test.
* In `checkpoints/learning-value-20261221/`
  see `d28es-screen.json`, `d28et-timings.json`,
  `d28et-results.json`, `d28eta-sensitivity.json`,
  `launch/d28esrun.py`, `launch/d28esgrid.py`,
  `launch/d28etgrid.py` and `launch/d28etaudit.py`.
  The private driver uses the loop at `1a0a117c`.
  2026-12-29 Pacific.

## Before trying the reserve on dev

* Freeze the one-pass PCG policy from
  [the shorter fit](traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
  with the same verified practice, scheduler
  and 100k deployment. Check the public switch
  against the screened 10% and 50% decisions
  on all excluded sources first. Keep the
  original default. No parameter selection on dev.
* On reused traced dev compare the 10% reserve
  to ordinary search and the current 50% reserve,
  both at 100k and at the first covering cost.
  Rotate the order across three deployments.
  Price by median CPU and elapsed including grading
  and the identical practice and fit. For each
  cheaper comparison allow 105k, 110k, 125k, 150k,
  200k then doubling until both times cover the
  treatment. Choose by time alone. Require replay,
  matching decisions across repeats and complete
  coverage. Report 95% intervals paired by source.
* Expect at least +0.25 points versus ordinary at
  covering cost with a positive difference on 4+
  and no more than half a point of added errors.
  Prefer the existing 50% over 10% if it costs
  less and trails by at most 0.10 points at
  100k, or if it ties or leads at its covering
  cost with no more than half a point of extra
  errors. Treat an uncertain gain as provisional.
  Leave the locked test closed. Prefix `d28eu`,
  2026-12-29 Pacific.

## The dev gain from a second question is uncertain

![Whole jobs on dev with the same learned policy](../reports/learning-value-20261221/reserve-on-dev.png)

**Keep the 10% reserve optional.** It met the
point estimates with 66.33% on reused traced dev
against 65.83% at covered cost. The gain was
+0.50 points [−0.34, 1.38]. On 4+ it was
+0.67 [−0.95, 2.34]. Wrong answers rose by
0.17 [−0.53, 0.93]. The source-paired 95%
intervals are compatible with no difference.
The default remains ordinary search.

| Search after learning | Solved | 4+ | Wrong | 10% vs row, CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Ordinary 100k | 65.83% | 41.00% | 19.33% | +0.70% | +0.45% |
| Ordinary 105k | 65.83% | 41.00% | 19.67% | −0.82% | −0.96% |
| 50% at 100k | 66.17% | 41.67% | 20.17% | +0.93% | +0.90% |
| 50% at 105k | 66.17% | 41.67% | 20.33% | −0.10% | +0.10% |
| 50% at 110k | 66.17% | 41.67% | 20.33% | −0.88% | −0.87% |
| 10% at 100k | 66.33% | 41.67% | 19.83% | reference | reference |

* Ordinary 105k and 50% at 110k were the first
  limits covering both medians. They covered
  both in every rotation. Against ordinary 105k
  we gained 0.83% and lost 0.33% of requests,
  saving 4.94% of attempts. The lead over 50%
  was 0.17 points [0.00, 0.53], with identical
  accuracy on 4+. The price comparison includes
  median practice and fit from the one-pass
  study and median search with final grading
  measured here. Warm builds throughout.
* The [public switch](../docs/GUIDE.md#fit-action-prices-with-preconditioned-conjugate-gradients)
  `--indexed --indexed-reserve 10` in
  [the deployment command](../experiments/traced_fragments/run.py)
  reproduced the screened choices on excluded
  sources. The default with `--indexed` still
  reserves 50%. Verified every recorded decision
  across repeats apart from clock readings and
  independently graded every submission. No
  changes to practice, policy or locked test.
* Under `checkpoints/learning-value-20261221/`
  see `d28euc-checked.json`, `d28eu-frozen.json`,
  `d28eu-results.json`, `d28ax0-pcg.npz`,
  `d28ax-results.json`, `launch/d28eucheck.py`
  and `launch/d28eugrid.py`. Code `ca31e1e4`.
  2026-12-29 Pacific.

## Before using a learned layout to align two sequences

The [short loops](traced-learning-positions.md#short-examples-can-teach-longer-layouts)
predict where to read an item when the teacher
answers questions. Can the same class of rules
help infer a subproblem from **only** a few
displayed examples? For example, if every answer
starts one position later, the aligned items
may teach the same function in every row.
Check opportunity before implementing a solver.

* Use the same requests as the [recurrence
  experiment](traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state),
  on tune and separately on excluded training
  sources. Compare ordinary 100k and the union
  of ordinary, indexed and independent item
  solutions from that experiment. Use the
  displayed lengths as given. For each list
  input try direct indexing without wrap,
  reading from either end, advancing forwards,
  backwards or holding still, reading each
  symbol once, twice or three times, and offsets
  from −4 to 4 with wraparound. Test the layouts
  actually found on stack and text as a separate
  descriptive comparison. Those loops had
  access to full practice, so draw no inference
  about source exclusion from that comparison.
* Require that a single function of a read item
  could explain every output item in all rows.
  Try the same condition with an extra integer
  argument, with output position and with the
  preceding neighbor of the input as separate
  variants. Allow any such function, with no
  implementation cost or limit on output length.
  Check copies alone too. Separately look for
  evidence of reuse, requiring a varying result
  and at least half of the output items explained
  by an identical argument in **another row**.
  Compare with the same check after shuffling
  the items of each answer, independently in
  every row. Freeze eligibility before grades.
* Predict at least half a point of room on
  otherwise blank requests for a varying,
  supported item transformation outside direct
  indexing, with more support than after
  shuffling. Require both on excluded sources
  and positive opportunity on tune before
  trying to implement it. Distinguish blank
  answers from replacements which would need
  a way to reject a visible solution. No dev
  or locked test. Prefix `d28fv` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Moving items rarely explains another blank

![Opportunity for transferring a learned layout to synthesis](../reports/learning-value-20261221/moving-items.png)

**Stop before implementing this search.** Moving
items before transforming them could explain
an extra 0.24% of requests left blank by
ordinary search and both independent item
methods on excluded sources. On tune the
corresponding share was 0.00%. This requires
evidence for a varying rule across rows. If
consistency alone suffices, shuffled answers
offer more apparent opportunities on the
excluded sources.

| Displayed evidence on excluded sources | Eligible | Blank under ordinary search | Blank under all three | Answered but never correct | Blank under all three with shuffled items |
|---|---:|---:|---:|---:|---:|
| Direct with repetition | 4.19% | 0.49% | 0.34% | 0.49% | 0.00% |
| Extra by moving, consistency only | 8.43% | 0.83% | 0.78% | 0.88% | 1.27% |
| Extra by moving, with repetition | 4.19% | 0.34% | 0.24% | 0.78% | 0.00% |
| Just the moved item, with repetition | 1.66% | 0.05% | 0.05% | 0.29% | 0.00% |
| Only copying, with repetition | 0.88% | 0.05% | 0.05% | 0.10% | 0.00% |
| Earlier learned layouts, with repetition | 1.07% | 0.00% | 0.00% | 0.10% | 0.00% |

* All percentages use all requests. An
  additional match excludes **every** direct
  indexing variant meeting the same evidence
  requirement. The last three rows can overlap.
  Repetition requires at least half of output
  items to have an identical argument in
  another displayed row. Flexible layouts with
  the position added cover all of the extra
  0.24% on blanks. Adding a shared integer or
  adjacent item covers none of it.
* The blank and error categories describe the
  actual submissions in the [previous comparison](traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state).
  The union reproduces 77.45% on excluded
  sources. A copied or transformed item can
  still fit by coincidence. A matching layout
  does not tell the solver how many items
  to emit. Earlier learned layouts also saw
  full practice, so that row is descriptive.
* Checked reversals, repeated evidence, empty
  inputs and contradictions. Froze all matches
  before joining to the archived grades.
  Registration `4c28bb9f`. See `d28fv-frozen.json`,
  `d28fv-results.json` and `launch/d28fvgrid.py`.
  2026-12-29 Pacific.
