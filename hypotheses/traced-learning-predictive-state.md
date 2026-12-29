# Can programs learn what to remember by predicting the future?

The [same present answer](traced-learning-updates.md#different-answers-can-use-the-same-update)
can lead to different next answers. Previously
we [borrowed hidden summaries](traced-learning-updates.md#changing-what-the-learner-remembers)
from other procedures. Try a route that needs
only a single black box. Remember what it **would**
return on a few short continuations. Use extra
queries during learning to discover which future
predictions to keep.

Use the prefix and suffix table behind
[extraction of weighted automata by Ayache,
Eyraud and Goudian](https://proceedings.mlr.press/v93/ayache19a.html).
Here we use exact rational algebra on integers,
test the entire computation, and try to learn how
transitions vary with the symbol by program search.
A tiny illustration for a sum is the state
(sum now, sum after appending 1). Their difference
is the constant one. This lets a linear transformation
on those two coordinates add any fixed number.

## Before learning states on ungraded programs

* Use the same population as in [the chunk
  experiment](traced-learning-to-merge-answers.md).
  Each teacher is an earlier submitted program or
  a retained skill, taking a nonempty integer list
  to a varying integer. Ignore names and bodies
  during inference. Score over the entire
  population, including discovery failures.
* Make a table of answers F(p ++ s) on prefix
  and suffix lists, with ++ denoting concatenation.
  Try every singleton from −6 to 6 and seeded
  additional short lists on each axis. Put the
  empty suffix first. Require complete answers.
  Keep a nonsingular submatrix H spanning that
  table, retaining the empty suffix. Stop if it
  needs more than six coordinates.
* For each symbol x between −6 and 6, ask for
  M(x) = F(p ++ [x] ++ s) at the selected pairs
  and initial answers F([x] ++ s) on the chosen
  suffixes. Start at these initial answers and
  update the row of predictions by multiplying
  by H⁻¹ M(x) on the right. The first coordinate
  predicts the new answer. Reject nonintegral
  states. This assumes the observed linear
  dependence extends to new inputs. Check every
  prefix on the earlier practice streams. Freeze
  tables that agree throughout.
* Evaluate every prefix of new length eight and
  16 streams on the same alphabet. Compare with
  the earlier append rule on raw items, append
  using singleton answers, and arbitrary merges.
  Compare on the same streams under free rollout.
  Keep unavailable results as failures. Separate
  gains on the earlier contradictory routines.
  Expect at least 10% overall and look for five
  additional points beyond the union of the three
  earlier methods. Report the effect of their
  coverage constraints.
* The finite alphabet alone could be enough to
  get an interesting result. Also test length
  16 with items up to magnitude 50. Compare
  querying the teacher on the same short contexts
  for each **new** symbol with synthesizing the
  initial values and entries of M(x) as unary
  programs learned solely from −6 to 6. Merge
  identical lessons by observed values. Use
  [counting with counterexamples](../experiments/traced_fragments/teach.py)
  without adding entries to the vocabulary, cumulative limits 2k, 7k
  and 25k. Frozen programs get no access to the
  teacher on new symbols. Ask if this retains
  at least half the coverage on the familiar
  alphabet. Report any cases where identical
  practice behavior hid a difference.
* This asks whether the algorithm can be
  learned. Price discovery and service separately
  before claiming efficiency. No benchmark grades
  or changes to the solver. Prefix `wax` under
  `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.

## Predicting future answers recovers updates that a single answer cannot

**The learned state for the square of a sum keeps
the current answer and the answers after appending
1 and −1.** A running sum of 2 or −2 produces 4.
Appending 1 would give 9 or 1. The extra
predictions distinguish histories that otherwise
look identical. The learner chose these suffixes
and found how to update the state. It even learned
the entries needed for new integers using small
programs that increment or decrement and square.

![Predicting continuations](../reports/learning-value-20261221/predicting-continuations.png)

| Approach | Familiar symbols | Also require new symbols |
|---|---:|---:|
| Append raw item | 25.00% | 25.00% |
| Append singleton answer | 42.74% | 42.74% |
| Merge chunks by appending | 41.94% | 41.94% |
| Any of these earlier methods | 42.74% | 42.74% |
| Predict answers to continuations | 53.23% | 53.23% with short probes |
| Same states with learned unary programs | — | 32.26% without probes |

A success predicts **every prefix** on both new
panels at the original scale. The right column
also requires the wider test. Baseline learners
are the earlier counting models. They start from a
correct singleton answer and, except for the raw
append, can still use the teacher on singletons.
All panels require complete answers. Allowing
the earlier coverage rule at the original scale
changed no rate. On 94.35% of functions the
original teacher was defined on every test prefix.

* The new approach adds 18.55 points and loses
  8.06 relative to the union. It reaches 31.67%
  on the earlier contradictory cases. The
  [other approach to hidden state](traced-learning-updates.md#changing-what-the-learner-remembers)
  already recovered 36.67% on different panels.
  How much the two overlap remains to be checked.
* Each axis of the initial table uses all the
  practice integers as singletons and 20 random
  lists of length two to five. An incomplete
  response ruled out 4.84%, too large a rank
  41.13% and a failed practice rollout 0.81%.
  All remaining models passed at the original
  scale and with short probes on the larger
  alphabet. They required a different amount
  of information from the earlier methods.
  Total work has yet to be compared.
* To dispense with probes on new integers, the
  learner recovered 62.81% of distinct unary
  response functions in practice. All required
  functions were available for 33.87% of the
  original procedures. Confirmed recovery was
  32.26%, including 13.71% beyond the union of
  the earlier approaches. Among equal practice
  columns checked on the wider inputs none
  diverged from one another. Programs fitting
  them could still be wrong. For instance the
  learner used a power of two followed by its
  logarithm for the positive part of an input.
  This trick has limited range on the machine.

The construction deals with exact integers and
small finite tables. It has no correctness proof
for further lengths or symbols. See
`launch/response_basis.py`, `launch/wax.py`,
`wax-windows.log`, `wax-results.json` and
`launch/plot-predicting-continuations.py`.
2026-12-27 Pacific.

### Before sharing transition programs

One entry in a transition table can be x for
an even x and zero otherwise. Another might
require adding two to that. The first fit was
found in practice while the second was missing.
Use [the rule learned from grids](traced-learning-analogies.md#all-the-confirmed-rules-are-the-same)
to make these the **same lesson**.

* Hold the extracted states fixed. Compare the
  original unary search with sharing a previously
  successful fit for any otherwise missing column
  differing only by a constant. Prefer earlier
  successful fits. Then center every column at
  its first value (the input 0) before learning
  and share across equal centered vectors. Restore
  its constant when computing an entry. Compare
  also normalizing by the signed greatest common
  divisor of differences, positive at the first
  nonzero training coordinate. Use this fixed
  sign convention without searching over signs.
* Count the actual work for all entry searches.
  Use the earlier settings for each distinct lesson.
  Require the old search to reproduce its original
  fits. For centered and scaled learners also
  keep the full earlier attempt allowance per
  entry **before** merging by pooling the sum of
  their limits within each group. This gives
  larger groups more opportunities. The primary
  comparison keeps the same limit for a group as
  for a single lesson. Never choose on the test
  inputs. Report any loss of distinct behaviors
  when merged.
* Check new length 16 streams over −50 to 50,
  new streams on the original alphabet and a
  stress test over −100 to 100 of length 24.
  Require every prefix correct. Predict at least
  five more points on the wide test and fewer
  attempts than the original by centering without
  reinvestment. Check the stress test separately
  in case the reference programs fail there.
  These remain comparisons of learning, with
  no speed claim. Prefix `way`. 2026-12-27 Pacific.

## Sharing differences improves recovery with less search

**Subtract the first value before learning a
response.** Responses that differ only by a constant
now need the same program. This used 68.79% fewer
attempts and improved recovery on the wider inputs
from 32.26% to 40.32% **without calling the teacher
on new symbols**. The old one-example adjustment
did not help the [original synthesis benchmark](traced-learning-analogies.md#adjustment-missed-every-unanswered-request).
It helps here because different contexts often ask
for the same change.

| Treatment | Distinct lessons relative to direct | Attempts relative to direct | Entry fit | Familiar | Wide | Stress |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 100.00% | 100.00% | 62.81% | 33.87% | 32.26% | 28.23% |
| Borrow any missing fit after search | 100.00% | 100.00% | 75.88% | 44.35% | 40.32% | 36.29% |
| Center before learning | 29.15% | 31.21% | 76.88% | 45.16% | 40.32% | 36.29% |
| Also normalize scale | 22.11% | 26.39% | 74.87% | 42.74% | 37.10% | 33.87% |
| Center and pool budgets | 29.15% | 52.77% | 76.88% | 45.16% | 40.32% | 36.29% |
| Scale and pool budgets | 22.11% | 53.78% | 73.87% | 41.94% | 36.29% | 33.06% |

Entry fit is over the original distinct response
functions. The last three columns require the
**entire** procedure to pass all preceding panels
from familiar onward. Stress requires length 24
at magnitudes up to 100. The original program
itself was available throughout that panel for
84.68% of procedures. Centering gained 8.87
points and lost 0.81 on wide. Borrowing after
search lost none. We checked wider teacher
responses when available after freezing the
solutions. No merged group disagreed there.
Direct reproduced the earlier fits and attempts.

See `launch/wayretry.py`, `way-transfer.log` and
`way-results.json`. The initial `launch/way.py`
failed while joining contexts loaded from JSON
as lists to tuples in the final divergence check.
See `way-response.log`. Fixed the conversion and
ran the complete comparison again. 2026-12-27 Pacific.

### Before checking which hidden states overlap

Use the **same fresh panels** for all continuations,
including short probes on the new symbols, centered
programs with no probes, and the [earlier shared
summaries](traced-learning-updates.md#changing-what-the-learner-remembers).
Use their archived practice decisions. Compare
also with singletons. Keep the fixed alphabet
and the wider symbols separate. Check the rate of
agreement in the intersection and what each adds
on the routines with contradictory raw updates.
I expect the two approaches to remember different
quantities, with at least five points unique
to each on those contradictory routines. Score
only full exact traces, counting undefined
reference prefixes as failures. Prefix `waz`.

### Before charging for the learned algorithms

* Reuse the job in which every procedure must
  answer after every symbol. Request all varying
  list-to-integer routines, including those where
  learning fails. Use synchronized independent
  streams of length 16, known alphabet from −50
  to 50. Compare original execution, learned
  singleton updates with counting and learned
  predictive states. Recompute unchanged originals
  as needed. Charge both learners for processing
  the previously submitted programs, discovering
  rules, validation, precomputing their finite
  symbol tables and starting the service.
* The state learner queries the short contexts
  for **all symbols** up front. There is no need
  for symbolic extrapolation given access to the
  teachers and a known finite alphabet. The
  singleton learner gets to precompute the answer
  on each symbol too. Use the same original
  programs and the common native graph for their
  execution and the learned singleton updates.
  Give the linear state transition a native
  implementation with checked integer arithmetic.
  This comparison includes the effect of using a
  specialized executor.
* Validate both learners on practice and a
  separate length 16 wide panel, keeping the
  rest unchanged. Validate the native predictions
  against Python state updates. Run a pilot then
  128 fresh batches per order, width 64, rotating
  process order three ways. Compare wall and CPU
  medians and individual orders. Include all
  failed discovery and all outputs including
  unavailable ones. Require all traces identical.
  Expect 10% lower time on both clocks with
  discovery relative to original execution, and
  look for 5% savings over singleton updates.
  Report any effect of which procedures are
  accelerated. This is an evaluation of service
  for existing programs. No dev solve claim.
  Prefix `was`. 2026-12-27 Pacific.

## Predicting a continuation and borrowing a summary help different routines

**With perfect selection the two kinds of hidden
state cover 55.00% of the contradictory routines.**
The earlier method borrowed summaries from
different programs. The new one needed only the
answers of the program being learned.

![Recovery and overlap](../reports/learning-value-20261221/sharing-the-response.png)

| Method on the same panels | All | Contradictory |
|---|---:|---:|
| Singleton answer | 42.74% | 0.00% |
| Borrow summaries | 17.74% | 36.67% |
| Predict continuations with short probes | 53.23% | 31.67% |
| Predict continuations with centered programs | 40.32% | 28.33% |
| First two together | 60.48% | 36.67% |
| Also allow continuations with short probes | 72.58% | 55.00% |
| Instead use centered programs for continuations | 70.97% | 51.67% |

These rates include the wider integers. The
unions are upper bounds on choosing among these
solutions on these inputs. On the contradictory
routines 13.33% worked both with borrowed
summaries and with short probes. Another 23.33%
worked only with the former, 18.33% only with
the latter. A success required full agreement
with all reference answers. All comparisons
use new panel seeds. The three-way unions
still allow looking up singleton answers.

The first driver left out an empty control group
required by the earlier panel loader. It exited
before comparison. See `launch/waz.py` and
`waz-overlap.log`, then `launch/wazfix.py`,
`waz-replay.log`, `waz-results.json` and
`launch/plot-sharing-the-response.py`.
2026-12-27 Pacific.

### The public implementation reproduces the decisions

The [runnable example](../docs/GUIDE.md#learn-to-predict-continuations)
uses the square of the running sum and refuses
questions about unfamiliar integers. The
[extraction code](../experiments/traced_fragments/predictive.py)
and [symbol learner](../experiments/traced_fragments/predictive_symbols.py)
reproduced the private basis choices, matrices,
practice decisions, centered fits, actions and
attempts. Decisions agreed on 100% of procedures
for each panel including stress. Focused tests
include a case in which a perfect finite table
gives a wrong answer on a longer input.

The first replay compared pairs in the public
layout with triples in the prototype. The latter
also records an unused scale factor of one.
The corrected comparison checked that factor as
well. See `launch/wap.py`, `wap-audit.log`,
`launch/wapverify.py`, `wap-replay.log`,
`wap-results.json` and `predictive-tests.log`.
2026-12-27 Pacific.

### Before choosing the continuation tests actively

Can a learner decide which histories matter by
finding examples that contradict its current
model? The idea of expanding a table with evidence
from a failed hypothesis comes from
[Angluin on queries and counterexamples](https://www.sciencedirect.com/science/article/pii/0890540187900526).
Here the hypothesis is a linear dynamical system
with integer answers, and our checks are finite.

* Use the earlier ungraded stack functions
  and the [Python procedures](traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too)
  including lists, tuples, strings and bytes.
  Freeze the populations before fitting. Use
  the same symbol set and practice streams as
  before, with the full set of possible ASCII
  codes in the text generator. Keep the numeric
  practice alphabet at −6 to 6. Use the same
  rank limit and the public extraction code.
* Compare the original full table with starting
  small. For the full table use all singleton
  symbols and the same sampling procedure for
  the additional contexts. Start small with the
  first two distinct symbols encountered in
  practice, on both axes, plus the empty suffix.
  Compare keeping that table fixed, adding all
  prefixes and suffixes of each first failed
  example, and adding those of a random practice
  example of the same length instead. Limit
  refinements to six. Skip duplicates. A zero
  first column can be challenged as a constant
  zero predictor. Stop on excess rank, missing
  answers or an unchanged set of contexts.
* Use identical checks on practice. Freeze any
  model passing every prefix. On failure to
  express a transition the prediction fails.
  Count distinct sequence queries throughout
  training including failed functions and
  validation, with a fresh cache per teacher.
  Charge the same full practice streams to each
  method even if it can stop checking early.
  Do not count test queries. On fresh streams
  of length eight and 16 compare every answer
  at the original scale and with integers up to
  magnitude 50. Allow short probes for each
  unfamiliar symbol. Compare the earlier learned
  singleton updates on these same sequences.
  Require complete reference coverage throughout
  for each success.
* I expect active corrections to save at least
  25% of queries vs the full table with at most
  a two point loss in each language. Look for
  three points beyond adding random examples
  on at least one language. If the small fixed
  table suffices, prefer it. Measure extraction
  separately from the ability to choose which
  procedure to trust, and report any attrition
  after passing practice. Prefix `wac`.
  2026-12-27 Pacific.

## Small tables work when the learner can ask again

**Start small, then add tests from examples the
learner got wrong.** On the stack programs this
recovered the full table's 53.23% with 51.98%
fewer teacher queries. On Python procedures it
reached 50.00% vs 51.58% with 82.08% fewer queries.
Keeping the initial table fixed worked poorly.

| How to choose contexts | Stack recovery | Queries vs full | Python recovery | Queries vs full |
|---|---:|---:|---:|---:|
| Full table | 53.23% | 100.00% | 51.58% | 100.00% |
| Small fixed table | 19.35% | 31.45% | 4.21% | 8.68% |
| Expand from random examples of matching length | 52.42% | 50.67% | 47.37% | 19.02% |
| Expand from the mistake | 53.23% | 48.02% | 50.00% | 17.92% |
| Earlier singleton updates | 42.74% | — | 39.47% | — |

Each comparison counts unique sequences sent
to each teacher including the practice tests,
excludes evaluation and requires all test prefixes
to be correct. Weighting each query by length,
the active learner used 46.02% and 24.96% of
the full table's work. Neither metric measures
total time. The singleton comparison uses the
earlier learners which had a different query
protocol.

* Choosing the exact failure missed the target
  of three points over random expansion on both
  machines. The largest difference was on the
  Python text procedures, 75.00% vs 67.19%. Here
  the full table reached 78.12%. The active
  learner used 10.91% of the queries. On lists
  and tuples both expansion rules reached 37.30%
  vs 38.10% with the full table.
* The active learner fit 54.03% in practice on
  stack, 55.26% on Python. The rates on new
  sequences over familiar symbols were 53.23%
  and 51.58%. The last test for numeric inputs
  allows new queries in the chosen contexts for
  unfamiliar integers. For text it tests new
  sequences over the original alphabet. This
  is one draw. Testing a larger fixed table at
  comparable cost could change the conclusion.

See `launch/wac.py`, `wac-transfer.log` and
`wac-results.json`. 2026-12-27 Pacific.

### Before comparing with a more serious fixed choice

Use the same frozen functions. Shuffle the original
practice streams in four new orders. The first
two distinct symbols determine the initial table.
Keep the original active refinement and random
expansion controls. As alternatives, take random
**prefixes and suffixes of practice sequences**
without looking at errors. Keep the initial
contexts and use up to 4, 8, 12 or 16 on
each axis plus the empty suffix. Draw a prefix
length uniformly from one to the full practice
length and use independent sequences for each
axis. Ignore duplicates. Use a fresh fixed
panel of each earlier kind for all orders.

Compare costs and recovery averaged over orders.
Keep the largest fixed size with no more queries
and the smallest one covering the active query
cost. Check individual orders and the text subset
as well. I expect an appropriately sized fixed
table could match the active one within two points.
If it does, prefer that simpler method at the
same cost. In particular, do not credit the
benefit to counterexamples solely because the
large initial table was wasteful. Prefix `wad`.
2026-12-27 Pacific.

### Smaller fixed tables compete on numbers, less on text

**With similar query budgets the choice of tests
mattered most on text.** The active learner there
reached 75.00%, compared with 60.16% for the
cheaper neighboring fixed table and 65.23% for
the first larger table. On the same Python
procedures over lists and tuples it lost slightly
to both neighbors. On stack even the smaller
neighbor came within a point.

![Choosing continuation tests](../reports/learning-value-20261221/choosing-a-continuation.png)

| Procedures | Active | Random expansion | Smaller fixed | Queries | Larger fixed | Queries |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 53.02% | 52.02% | 52.42% | 93.84% | 52.82% | 103.62% |
| Python | 50.00% | 46.05% | 45.13% | 91.38% | 47.11% | 104.37% |
| Lists and tuples | 37.30% | 37.30% | 37.90% | 92.01% | 38.10% | 100.28% |
| Strings and bytes | 75.00% | 63.28% | 60.16% | 99.78% | 65.23% | 116.67% |

The query percentages are relative to the active
learner on that group. The neighboring limits per
axis were 12 and 16 for stack and Python numbers,
8 and 12 for all Python and text. Larger tables
can exceed the rank limit sooner and cost less
than expected. Averages over shuffles of the
same practice streams. The Python advantage over
the first larger fixed table ranged from 2.11
to 3.68 points by order. Against random expansion
of the same length the gains ranged from 2.11 to
5.26 points on Python, 6.25 to 15.62 on text and
0.00 to 1.61 on stack. Text gains include procedures
that count a particular letter or check the last
letter. These tests tell us about the behavior of
these submitted chains including their intermediate
steps. Their distributions can be quite different
from a new population of programs.

The first driver reused the query variable as a
suffix and failed before the comparison. See
`launch/wad.py`, `wad-fixed.log`, then
`launch/wadfix.py`, `wad-queries.log`,
`wad-results.json`. 2026-12-27 Pacific.

## The cost of answering at every step

**Predicting short continuations saved 31.93% CPU
and 31.70% elapsed time**, paying for discovery,
validation, building the tables and running the
service. It saved 19.31% CPU and 19.19% elapsed
against the learned singleton updates. Every trace
matched, including unavailable answers. The original
programs returned values on 99.57% to 99.58% of
prefixes across the three orders.

![Elapsed time for computing all answers as each input arrives](../reports/learning-value-20261221/paying-for-predictions.png)

| Entire job | Learning CPU seconds | Serving CPU seconds | Total CPU seconds | Total elapsed seconds |
|---|---:|---:|---:|---:|
| Execute each program on the growing list | 0.00 | 51.64 | 51.64 | 52.92 |
| Last answer, with the answer for the new symbol alone | 2.89 | 40.68 | 43.57 | 44.74 |
| Answers to selected continuations | 5.38 | 29.77 | 35.15 | 36.15 |

One fit plus median fresh process times. With
learning charged in each order the savings over
direct execution ranged from 31.33% to 36.37%
CPU and 31.21% to 36.41% elapsed. Relative to
the singleton system even the smallest savings
were 18.43% CPU and 18.30% elapsed.

We used the varying list-to-integer procedures
from previously submitted programs, including
incorrect guesses. No grading was available
for choosing procedures. The methods switched
34.68% of procedures in common, 18.55% only
with predictive states and 8.06% only with
singletons. They still paid for original
execution wherever they had no rule. Checking
and installing a replacement requires access
to the teacher on the known alphabet. These
measurements combine differences in coverage,
algorithm and implementation. The predictive
system runs specialized native transitions.
The singleton system combines Python lookups
and a general native interpreter. The effect
of state representation alone remains open.
This measures repeated service after search,
separately from solving new requests.

The initial fit stopped at the Python to native
agreement check. The public machine keeps columns,
while the timing adapter expected rows. No service
score from that run. See `launch/wasjob.py`,
`launch/wasgrid.py`, `was-learn-predict.fit.log`,
`launch/wascheck.py` and `was-boundary.log`.
Transposed once at export, checked random,
constant and alternating inputs and reran
from discovery. See `launch/was2job.py`,
`launch/was2grid.py`, `launch/response_fast.py`,
`launch/response-fast-src/batch.cpp`,
`launch/tick.py`, `launch/tick-src/probe.cpp`,
`was2-live.log`, `was2-results.json` and
`launch/plot-paying-for-predictions.py`.
2026-12-27 Pacific.

## Can independent discoveries share the same memory?

[Learning a state per submitted program](#the-cost-of-answering-at-every-step)
already saves work. A state might include answers
that another program predicts too. If one predicts
both the sum and its square, should another still
maintain a separate sum? [Rabusseau, Balle and
Pineau](https://proceedings.neurips.cc/paper/2017/hash/e655c7716a4b3ea67f48c6322fc42ed6-Abstract.html)
model multiple outputs by a common weighted automaton.
Try exact reduction on programs learned independently,
then try transferring to an unknown program.

### Before identifying shared quantities

* Use the individually validated machines from
  `was2-learn-predict.json`, including every
  symbol from −50 to 50. Start with all possible
  first states side by side. Repeatedly extend
  independent state rows by every symbol, keeping
  a row only when it increases the rational span.
  Check closure under all transitions. Determine
  which **coordinates** suffice to recover every
  other prediction linearly. Use original answers
  first, then auxiliary predictions. Report the
  dimension of current answers, of all independent
  states before and after sharing, and the number
  of nonzero terms in the new update and readout.
  Fit no new teacher. Verify exact initialization,
  intertwining of transitions and agreement on
  new streams. This certifies agreement with the
  linear systems in rational arithmetic, subject to
  the same alphabet. The original procedures are
  still learned approximately, and checks that
  reject fractional or overflowing states can differ.
* Separate exact duplicate coordinates, duplicates
  up to scale and general linear dependence.
  Expect 25% fewer coordinates after sharing and
  at least another 10% of the original dimension
  saved after removing scalar duplicates. An
  increase in update and readout terms could make
  this a poor time trade even if space falls.

### Before transferring to another question

* Use all the varying integer procedures again,
  including the ones the first method failed to
  learn. Split **procedures** at random in thirds
  with three shuffles. For each third build the
  shared state only from other procedures that
  passed the original checks. The procedures
  came from the same search archive. This tests
  transfer of computations, with no exclusion of
  related origins in the archive. No target
  procedure or responses in choosing donor states,
  histories or the coordinate basis.
* Can a new procedure be taught **only by a readout**
  of the donor state? Choose short histories whose
  states span the donors' reachable space, with a
  constant coordinate. Query the new procedure on
  each one. Compute the unique linear readout on
  that space. Score predictions on every prefix
  of independent length 16 streams at magnitudes
  up to 50, including every procedure. Count
  incomplete teachers and any mismatch as failures.
  Require all predictions correct, and report
  constant and alternating inputs separately.
* Compare using the last answer of each independent
  donor alone, with a constant, on the **same**
  queries. Also allow that learner to choose its
  own minimal subset from the shared histories.
  Check whether one donor coordinate with an
  affine rescaling would suffice. Compare with
  random histories at the shared rank and twice
  that rank. Use exact fitting, setting free
  coefficients to zero when needed.
* Predict at least 10% exact transfer on ordinary
  streams and at least five percentage points
  over the current answers on average. Report
  performance after extreme inputs too. If the
  hidden predictions themselves add little, trace
  where successful readouts really come from.
  If transfer looks substantial, test a second
  environment and the need for teacher access.
  No timing or new solve claim from this test.
  Prefixes `wsx` and `wsy`. 2026-12-27 Pacific.

## Several programs can share one smaller state

**69.62% fewer coordinates with exactly the same
linear predictions.** Merely removing duplicates
and rescalings saved 17.72%. Sharing general linear
combinations saved a further 51.90 percentage
points. This measures persistent state per stream,
excluding the model used for updates.

![Space saved and transfer of shared predictions](../reports/learning-value-20261221/sharing-predictions.png)

* Starting from the first response to each possible
  symbol, keep an independent set of reachable states
  and try every symbol on each state added. Use row
  reduction on that span to pick coordinates,
  preferring the current answers. Those occupy
  77.08% of the reduced state. Retain enough of
  the auxiliary predictions to reconstruct the rest.
* Checked that decoding the reduced initial states
  gives all original coordinates. For every symbol,
  updating and then decoding equals decoding and
  then updating as rational matrices. Induction
  gives equality at every length on this alphabet.
  This holds for the learned linear systems. It
  does not prove that an inferred system always
  represents its teacher or that a finite precision
  executor handles all its intermediate values.
  On new random, constant and alternating streams
  every step matched the independent machines.
* Averaging nonzero terms over symbols, the smaller
  transition needs 61.02% fewer terms. Including
  reconstruction of current answers outside the
  basis, it needs 38.05% fewer. Reconstructing
  **all** auxiliary quantities as well would
  instead cost 57.09% more terms, counting a term
  for copying a basis element in that last estimate.
  No timing claim.

See `launch/wsbasis.py`, `launch/wsx.py`,
`wsx-shared.log` and `wsx-results.json`.

## An unseen procedure can use the old state directly

**32.53% of procedures could be learned as a
readout of the others.** Only 1.61 points needed
the extra predictions, below the five points
expected. Choosing which questions to ask gave
no advantage over random here.

| Readout and teaching method | Relative queries | Fits the lesson | New streams | Also pass both stress tests |
|---|---:|---:|---:|---:|
| All state, spanning histories | 100.00% | 95.16% | 32.53% | 28.49% |
| Current answers, same histories | 100.00% | 41.40% | 30.91% | 27.96% |
| Current answers, their own subset | 78.45% | 95.16% | 30.91% | 27.96% |
| All state, random | 100.00% | 58.87% | 32.80% | 28.49% |
| All state, more random | 200.00% | 33.87% | 32.80% | 28.49% |

* Each learner predicts an exact linear combination
  plus a constant. Independent histories make
  interpolation possible for **any** labels when
  the teacher answers. Even doubled random queries
  can miss a direction. They span 98.21% of the
  state on average, and the extra constraints reject
  many accidental fits.
* One donor quantity with a scale and shift could
  account for 19.62% on ordinary streams and 17.20%
  after stress tests. Another 12.90 and 11.29 points
  needed combinations. A simple case computes the
  sum of even entries as the total minus the sum of
  odd entries. In another split let n be the number
  of even entries. A donor tracks n(n−1) and the
  answer after appending zero, n(n+1). Half the
  difference plus one gives n+1, a new requested
  computation. See procedure keys `29` in order
  zero and `157` in order one, and the suffixes
  in `wax-results.json`.
* All the successes came from procedures that
  could also learn a state by themselves. Transfer
  recovered 61.11% of that subset and 0.00% of the
  rest. The related procedures arose in the same
  search archive. This is a different question
  from [finishing an unsolved search](traced-mixing-computations.md#combining-partial-answers-only-offered-repairs).
* Averages over shuffled procedure splits, with
  equal weight for each procedure in each split.
  Ordinary inputs have length 16. Constant and
  alternating inputs have length 32. Require
  every prefix, including the first. Freeze each
  donor set and readouts before fresh checks.

See `launch/wsy.py`, `launch/wsycheck.py`,
`wsy-fit.log`, `wsy-teach.json`,
`wsy-heldout.log`, `wsy-results.json` and
`launch/plot-sharing-predictions.py`.
2026-12-27 Pacific.

### Before transferring to a different language

Can the same state teach readouts of programs
discovered by the [independent Python solver](traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too)?
How can we tell whether a lesson was good?
Interpolation by itself gives poor evidence.

* Freeze the stack donors from the state study.
  Use the same Python chains as before. Include
  lists, tuples, text and bytes, with the same
  numeric inputs as before and the printable
  alphabet from the [active probe study](#smaller-fixed-tables-compete-on-numbers-less-on-text).
  Assign sorted character codes to consecutive
  integers centered at zero, preserving order.
  This keeps every symbol within the original
  alphabet with no more questions to stack donors.
  Restrict reachability to the alphabet in use.
  No task names or target implementations for
  the learner.
* Fit the joint state, current answers, random
  histories and affine single-coordinate controls
  as above. Compare also copying an answer and
  fitting a combination of length and sum. Ask
  the same questions. Remove any readout failing
  an optional check on fresh teaching sequences
  (eight random, plus eight constant or alternating
  at lengths 8 through 32). Measure acceptance,
  confirmation among accepted readouts, and the
  proportion of all procedures recovered. Freeze
  the selection before grading on independent
  random streams and long constant and alternating
  streams. Recheck the same validation rule on
  the earlier stack splits.
* Expect at least 10% complete transfer to Python
  and at least 95% confirmation after checking.
  To pursue learning readouts over this state in
  preference to simple features require five
  points over both the length and sum model and a
  single coordinate. If it mostly recovers familiar
  operations, test whether a nonlinear readout
  learned by program search can do more.
  Prefix `wsz`. 2026-12-27 Pacific.

## Most transferred Python answers appear to use length

**40.00% of the Python procedures passed all fresh
checks with a linear readout of stack computations.**
The same procedures passed with just the current
answers. Every improvement over a single affine
coordinate involved a transformation of length.
The cross-language advantage of the extra
predictions is 0.00 points.

| Information available | Numeric inputs | Text or bytes | Python combined | Stack procedure splits |
|---|---:|---:|---:|---:|
| Copy a current answer | 8.73% | 14.06% | 10.53% | 0.00% |
| Linear function of length and sum | 17.46% | 17.19% | 17.37% | 9.68% |
| One quantity with scale and offset | 23.81% | 25.00% | 24.21% | 17.20% |
| Combine current answers | 35.71% | 48.44% | 40.00% | 27.96% |
| Also use predictions | 35.71% | 48.44% | 40.00% | 28.49% |
| All state on random histories | 35.71% | 48.44% | 40.00% | 28.76% |

* Each rate requires passing the extra checks and
  every fresh prefix including the stress panels.
  The Python target pool includes intermediate
  steps of chains. Related expressions such as
  length, double length and the square of double
  length each receive credit. The query subset
  for the current answers used 77.08% of the
  Python fitting queries and achieved the same
  rates. Random histories are competitive.
* Checking helped greatly on the independent
  histories chosen to span the state. On Python,
  100.00% interpolated the lesson, of which only
  40.00% passed all tests. After the extra checks,
  41.58% were accepted with 96.20% confirmation.
  On stack, acceptance fell from 95.16% to 29.03%
  and confirmation rose from 29.94% to 98.15%.
  Neither lost any correct predictions. With
  double the random histories on Python, fits
  alone reached 98.70% confirmation.
* By domain, 100.00% of accepted numeric Python
  readouts passed, against 91.18% on text and
  bytes. A rare suffix and trimming spaces were
  missed. No claim of reliable equivalence on
  untested inputs.

See `launch/wszt.py`, `launch/wszcheck.py`,
`wsz-learn.log`, `wsz-frozen.json`,
`wsz-grade.log` and `wsz-results.json`.
2026-12-27 Pacific.

### Before testing what remains after simple statistics

This is a **post hoc explanation** picked after
seeing the successes. Can a small fixed menu
account for the whole effect on Python? Compare
a constant, length, its square and its parity,
then add the sum, its square and its parity.
Use the archived spanning histories, extra
checks and grading streams. Include length and
sum alone as an exact replay control. Compare
with a combination of the original answers and
with all predictions on both machines. Predict
at most two points unique to the learned state
on Python but at least five on the stack.

Separately, change only the contents of the
inputs, keeping their lengths fixed. Look for
variation within a length among outputs on
the fresh test sequences. Report solutions
with observed variation as percentages of
all procedures, and also conditional on such
variation. Restrict this diagnostic to teachers
defined everywhere on the panel. Check results
on a second fresh panel as well. An absence of
observed variation is no guarantee of invariance.
No further learning from the programs inspected.
Prefix `wsq`. 2026-12-27 Pacific.

### Simple statistics explain the entire Python transfer

**Length, sum, their squares and their parities
match every Python success.** The explanation
was chosen after seeing which procedures worked.
It is a useful control on what to conclude from
the transfer. The state learned by search recovers
these calculations without being told to track
them. On Python we found no extra ability beyond
this small menu.

| Readout on | Length features | Also sum features | Learned state | Only learned | Only simple |
|---|---:|---:|---:|---:|---:|
| Text or bytes | 48.44% | 48.44% | 48.44% | 0.00% | 0.00% |
| Numeric Python inputs | 26.98% | 35.71% | 35.71% | 0.00% | 0.00% |
| All Python | 34.21% | 40.00% | 40.00% | 0.00% | 0.00% |
| Excluded stack procedures | 12.10% | 17.74% | 28.49% | 12.37% | 1.61% |

**Same length, different content.** Among all
Python procedures, 48.95% were defined throughout
and varied with content at a fixed length. Each
method recovered 5.79% of all procedures in this
way, or 11.83% conditional on that variation.
On stack, 68.55% varied with content. The learned
state recovered 15.05% overall against 5.65% for
the simple features. Conditional rates were
21.96% and 8.24%. The learned state alone found
11.02% of all stack procedures with demonstrated
variation. The simple features found some the
learned state missed.

The earlier panel reproduced, including independent
grades for the length and sum control without
squares or parity. All reported rates repeated on
the new panel. The fits and validation examples
are common across both panels. See
`launch/wsq.py`, `wsq-replay.log` and
`wsq-results.json`. 2026-12-27 Pacific.

### Public state sharing reproduces the evidence

[The standard library implementation](../experiments/traced_fragments/predictive_shared.py)
reproduced the coordinates, witness sequences,
initial predictions and every transition and
answer map in the full calculation, every stack
split and both Python domains. Compared rational
coefficients exactly, including every new joint
readout from the spanning histories and failures
on missing labels. Checked the [runnable example](../docs/GUIDE.md#share-a-state-across-programs)
as well. See `launch/wsp.py`,
`wsp-shared.log` and `wsp-results.json`.

### Before timing the smaller state

Focus on the routines that learned linear updates.
Is maintaining their state together faster than
the same operation on all their independent states?
Compare the existing specialized loop over small
dense machines with a single sparse update that
holds all the independent states, and with the
same sparse engine after `share`. Preserve output
order. A full unreduced matrix is block diagonal.
Both sparse variants discard zero coefficients and
handle outputs available directly as copies.

* Charge each for the common recorded fee of
  discovering and validating the earlier program
  set, then measure all new setup including the
  reduction or conversion, service and consuming
  every output. Also show recurring service costs
  with setup excluded. Report both clocks from
  fresh processes, using precompiled code.
  Use a pilot with reference replay, then 128 and
  1024 batches of length 16 at width 64 in three
  rotated orders with fresh streams. Require exact
  trace agreement including availability.
* Predict 10% lower recurring CPU and elapsed
  on both sizes relative to the unreduced sparse
  system, but expect setup to dominate the short
  job. Require both clocks lower including discovery
  versus both implementations at the longer horizon
  before recommending sharing for speed. The space
  result applies to the dimension of the recurrent
  state. Also check peak process memory. This tests
  a workload requesting all learned outputs at every
  prefix. It excludes routines without predictive
  machines. Prefix `wsb`. 2026-12-27 Pacific.

### Smaller rational state costs more on both clocks

**Keep independent updates for this service.** Relative
to the same sparse engine using separate states, the
smaller system took 7.70% more CPU and 8.30% more elapsed
during the long service. Charging for preparation and
learning increased those penalties to 23.11% and 23.43%.
Savings against the earlier dense loop during service
are explained by the change of engine.

| Job | Executor and state | Service CPU s | Service elapsed s | Paid CPU s | Paid elapsed s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Short | Dense independent | 0.83 | 0.85 | 6.33 | 6.52 | 33.32 |
| Short | Sparse independent | 0.64 | 0.66 | 6.42 | 6.62 | 79.56 |
| Short | Sparse shared | 0.68 | 0.69 | 8.49 | 8.74 | 41.85 |
| Long | Dense independent | 6.87 | 7.05 | 12.36 | 12.70 | 33.22 |
| Long | Sparse independent | 5.27 | 5.40 | 11.05 | 11.37 | 79.57 |
| Long | Sparse shared | 5.68 | 5.85 | 13.61 | 14.03 | 42.07 |

* All systems produced identical complete traces,
  and the pilot agreed with the original programs.
  Sharing lost CPU in every order, even excluding
  setup. Changing the engine alone on the long job
  saved 10.58% CPU and 10.53% elapsed including
  discovery. Peaks are for the fresh service process
  including setup. The sparse unshared path builds
  a temporary dense block diagonal matrix. Neither
  peak memory nor throughput scales directly with
  the number of persistent coordinates.
* Fractional coefficients occurred on 11.37% of
  independent state updates after cancelling common
  divisors. With sharing, 42.43% of the smaller set
  of updates and 27.27% of the output maps required
  division. The absolute number of divisions
  **increased**. This is a possible explanation for
  the slowdown. Counts exclude copies that need no
  division from the numerator.

See `launch/wsbjob.py`, `launch/wsbgrid.py`,
`launch/shared_fast.py`, `launch/shared-fast-src/batch.cpp`,
`launch/response_fast.py`, `many-predictions.log`,
`time-shared-state.log` and `wsb-results.json`.
2026-12-27 Pacific.

### Before learning an integer representation

Try changing the coordinates of the model rather
than specializing the computer further. If the
next state is always integer, can we also **compute**
it using integer combinations alone? Related work
on [learning weighted automata over principal ideal domains](https://strathprints.strath.ac.uk/72497/)
includes learning over integers. Here the source
is a learned rational system with known transitions,
so we can check the result algebraically.

* Generate the integer span of the reachable rows
  in the original state space. Begin with all first
  symbols. Reduce rows by integer operations, using
  a greatest common divisor when one pivot does
  not divide the next. Try every input symbol on
  each generator. If a transition gives a fraction
  the proposed construction fails. If it gives a
  new integer row outside the span, add it and
  repeat. Stop when all images are representable.
  The coordinates are now the integer coefficients
  in the resulting basis. Try centered remainders
  with original answers first. Check one-sided
  remainders and reversed coordinate order as
  sensitivities. Also apply the same transformation
  to each separate procedure.
* Verify that every original initial row and every
  image of every generator is exactly reconstructed.
  Require agreement on fresh streams. If this
  succeeds it shows integrality for the learned
  machines at all lengths in unlimited precision.
  Compare nonzero terms, copies, divisions, scale
  and construction cost. The replacement can be
  larger to evaluate than the old one.
* On success for all procedures, compare separate
  and shared integer updates against the sparse
  independent reference, in the same engine on the
  previous long workload with fresh streams, three
  rotated orders and full charges. Time the primary
  even if another form looks simpler. Repeat the
  rational shared variant. Predict 10% lower
  recurring CPU and elapsed than shared rational.
  To prefer sharing require both clocks lower with
  discovery against both unshared alternatives.
  Analyze the trade even if the new algorithms
  only lower service time. Prefixes `wsi`, `wsj`.
  2026-12-27 Pacific.

### Integer coordinates avoid division, with more terms

**Every procedure admitted integer updates.** The
integer construction made sharing faster than our
rational construction. The best time was still
with separate states. The fully paid advantage
of separate integer over separate rational was
only 1.71% on each clock. The direction of their
recurring CPU difference varied across orders.

| Sparse system | Service CPU s | Service elapsed s | Paid CPU s | Paid elapsed s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Separate rational | 5.23 | 5.36 | 11.01 | 11.33 | 79.43 |
| Separate integer | 5.15 | 5.28 | 10.83 | 11.14 | 58.31 |
| Shared rational | 5.54 | 5.69 | 13.42 | 13.79 | 41.82 |
| Shared integer | 5.22 | 5.35 | 11.30 | 11.63 | 43.50 |

* Recurring savings from the change of basis in
  the shared case were 5.92% CPU and 5.93% elapsed,
  below the prediction. Paid savings of 15.77% and
  15.68% include the faster construction. Sharing
  lost 4.39% and 4.42% against the separate
  integer updates with learning. All pilots and
  fresh streams agreed.
* The new rows are generators of the integer span
  of reachable states. Each first state is a sum
  of generators with integer weights. For every
  symbol, applying the old transition to each
  generator gives another such sum. Checked both
  identities against all original coordinates.
  Consequently no computed coordinate of these
  rational machines can have a fractional value
  after any nonempty history on the alphabet.
  Overflow and teacher agreement remain separate
  questions.
* The shared change of basis brought the average
  update to 144 nonzero terms and the readout to
  178, including 10.14 and 15 copies. Corresponding
  terms were 300.76 and 66 with separate integer
  updates, including 57.91 and 54 copies. Centered
  remainders helped slightly. Rounding down gave
  145.31 and 181 terms. Reversing coordinate order
  gave 207.87 and 371. The largest absolute
  update or output coefficient was 125547 for the
  primary form versus 9802 for reversed order.
  Fewer divisions and fewer stored values do not
  guarantee lower running time.

See `launch/wshull.py`, `launch/wsi.py`,
`wsi-rebuild.log`, `wsi-results.json`,
`launch/wsjjob.py`, `launch/wsjgrid.py`,
`price-integers.log`, `updating-with-integers.log`
and `wsj-results.json`. 2026-12-27 Pacific.

## Can a learned machine undo an earlier item?

After discovering updates by watching a procedure,
can we change an arbitrary item **without** keeping
the whole history or building a tree? [Subtract on
eviction](https://hirzels.com/martin/papers/encyc18-sliding-window.pdf)
works for invertible aggregates. Use algebra to
discover which learned machines allow the same
thing. Compare to the [learned tree algorithms](traced-learning-to-merge-answers.md#tree-updates-still-pay-when-every-answer-is-requested).

### Before detecting a reversible edit

* Take the same frozen independent rational models.
  For each symbol x call its transition A(x) and
  its initial predictions u(x). Find a common row
  e such that u(x) = e A(x). Require invertible
  A(x) for every symbol and check that any pair
  of these matrices commutes. These are sufficient
  conditions. A failure can have another solution.
* When the old entry x changes to y, update the
  final state s to s A(x)⁻¹ A(y), without consulting
  the unchanged entries. The old and new entries
  are provided by the caller. The guarantee is
  relative to the learned rational model in exact
  arithmetic. Check the [integer property](#integer-coordinates-avoid-division-with-more-terms)
  and all matrix identities. If a deletion alone
  reaches a fractional empty state, handle a
  singleton by direct reinitialization.
* Confirm on fresh column replacements and
  fresh independently positioned edits. Compare
  every updated answer with replay of the learned
  machine and original program. Check the complete
  population, acceptance, overlap with the earlier
  tree rules and the share requiring more than an
  answer coordinate. Require 25% of all varying
  integer procedures and 100% trace agreement for
  a timing trial. A timed comparison should charge
  identification, discovery of inverses and initial
  evaluation. Include a restart using the same
  learned matrices, so the effect of undoing is
  separate from the choice of engine. Prefix `wse`.
  2026-12-27 Pacific.

### Some edits need no history

**44.35% of all varying scalar procedures admit
a reversible edit.** Undo the old entry and
incorporate the new one. This takes two state
updates at any position or list length. It needs
the values of the old and new entries and the
current state. There is no tree of partial results.

* Both synchronized and independent edit locations
  gave 100.00% agreement with the original programs.
  Every updated state also matched running the
  learned system on the full edited input. Matrix
  checks established a common start, inverse
  identities and commutation on generators of the
  matrix span. Hence in a product of these updates
  one can move any old entry to the end and cancel
  it there. For length one, restart on the new
  symbol. The implied empty state can be fractional.
* Of the original population 4.03% stopped at a
  singular matrix, 2.42% at an incompatible start
  and 2.42% at noncommuting updates. These are
  first encountered failures. 46.77% lacked a
  validated linear system. The earlier **deployed**
  tree rules cover 39.52%, with 31.45% in common
  and 12.90% unique to undoing. Together they
  could cover 52.42%.
* 42.74% of all procedures qualified with more
  than a single state coordinate. These coordinates
  can hold constants. Stronger evidence comes from
  collisions. In 1.61% overall we observed the
  same current answer and the same edit giving
  different new answers. For the square of the
  sum, both 2 and −2 currently give 4. Replacing
  zero with one gives 9 or 1. Integer division
  of the sum by two also had such collisions.
  These witnesses give a lower bound.

See `launch/wsedit.py`, `launch/wse.py`,
`wse-undo.log`, `wse-results.json` and
`umz-discovery.json`. 2026-12-27 Pacific.

### Before charging for undoing an item

* Start with the routines meeting the algebraic
  checks. Use the earlier uniform column replacement
  workload, 64 independent rows of length 16 with
  64 successive edits to each. Use 32 batches in
  each of three process orders on fresh streams,
  after a pilot. Compare running the original
  procedures, restarting the learned linear
  programs and undoing the old value. Give the
  restart system the eligible set at no charge.
  Both learned systems pay the full earlier
  discovery cost. Charge only the edit system
  for finding eligible procedures and their inverses.
  The two use the same matrix code and report only
  the final outputs per edit, also reporting initial
  answers. Charge input generation, setup and
  consuming every output. Require all traces to
  agree with direct execution.
* Expect 20% less CPU and elapsed with learning
  than direct execution. Require 10% lower paid
  time on both clocks than the learned restart to
  pursue the full mix including procedures without
  a rule. Check the size of the advantage before
  and after the one-time costs. Compare the full
  workload against both the originals and the
  earlier tree approach if the screen passes.
  Prefix `wst`. 2026-12-27 Pacific.

### Undoing the old item is cheaper than a restart

**On the reversible routines, including learning,
undoing saved 24.73% CPU and 24.55% elapsed over
restarting the same learned machines.** Against
the original programs the savings were 69.44%
and 69.30%. The comparison to restarting isolates
the value of retaining the learned state across
edits in the same native engine.

| Method | Service CPU s | Service elapsed s | Paid CPU s | Paid elapsed s |
|---|---:|---:|---:|---:|
| Execute the original procedure | 23.79 | 24.42 | 23.79 | 24.42 |
| Restart the learned system | 4.28 | 4.40 | 9.66 | 9.94 |
| Undo and apply | 1.89 | 1.96 | 7.27 | 7.50 |

Both learners pay for the entire previous
discovery. The service columns include the actual
setup, so only undoing pays for checking the
matrices. Excluding the common earlier discovery,
savings against restart are 55.84% and 55.46%.
All traces matched. Even the smallest paid
savings against the learned restart were 24.60%
CPU and 24.45% elapsed across orders. The earlier
full mix was a longer service over all routines.
These results concern only the eligible 44.35%
of routines.

See `launch/wstjob.py`, `launch/wstgrid.py`,
`launch/edit_fast.py`, `launch/edit-fast-src/batch.cpp`,
`unlearning-an-item.log`, `time-edits.log`
and `wst-results.json`. 2026-12-27 Pacific.

### Before updating the whole collection

Does it help when most requests still need something
more? Use the same point substitutions and ask all
original procedures for an answer initially and
after every edit. Compare the following systems
on fresh inputs, 32 batches in each of three
rotated orders, with a pilot. Require agreement
on every output, including missing values.

* Direct evaluation. Run all original programs.
* Earlier tree method. Update its validated trees,
  execute the remaining procedures as written.
* Restart the learned machines on every edit for
  the **entire** 53.23% with validated predictions.
  Run the remaining procedures as written.
* As for restart, but automatically find reversible
  transitions and undo the old item when possible.
  Charge this system the extra work to decide,
  invert and verify. Include the cost of updating
  any unchanged original procedures in every case.

Charge full recorded discovery for each learner.
Compare CPU and elapsed medians with each control
and check the direction in individual orders.
Expect 15% savings with learning over direct,
at least 10% over trees, and less than 5% over
restarting the same machines. If either clock
loses to restart in any order, treat the saving
from undoing as uncertain on this mix. Compare
the strongest control honestly, even one that
also paid for learning. Prefix `wsf`.
2026-12-27 Pacific.

### Public edit interface matches the learned transitions

The [editor](../experiments/traced_fragments/predictive_edits.py)
made the same eligibility decisions, found the same
common starting rows and gave the same inverses
entry by entry as rational numbers. Every replacement
on new synchronized and independently positioned
edits agreed with restarting, including the full
internal state. Answers matched the original
procedures. Also checked singleton replacement and
the [example](../docs/GUIDE.md#update-an-answer-after-a-replacement).
See `launch/wepub.py`, `wepub-check.log` and
`wepub-results.json`. 2026-12-27 Pacific.

### Undoing helps when all procedures must answer

**Restarting the learned machines already saves 30.07%
CPU and 30.01% elapsed.** Discovering which of those
machines can undo an old value saves a further 4.44%
and 4.53% of the restart bill. The advantage survives
every order on both clocks. All comparisons include
learning and direct execution wherever needed.

![An edit on two lists and the cost of each approach](../reports/learning-value-20261221/undoing-an-item.png)

| System | Service CPU s | With learning CPU s | With learning elapsed s | CPU saved vs direct | Elapsed saved vs direct |
|---|---:|---:|---:|---:|---:|
| Original procedures | 88.98 | 88.98 | 91.24 | — | — |
| Update a tree | 81.16 | 89.32 | 91.57 | −0.38% | −0.36% |
| Restart the learned machines | 56.84 | 62.23 | 63.85 | 30.07% | 30.01% |
| Undo where possible | 54.08 | 59.46 | 60.96 | 33.18% | 33.18% |

* The restart row isolates the benefit of undoing a
  symbol. The bigger difference from running the
  originals includes both **what was learned** and
  the dedicated native execution of the learned machines.
  Relative to trees the final row saved 33.43% on each
  clock. The [earlier tree comparison](traced-learning-to-merge-answers.md#tree-updates-still-pay-when-every-answer-is-requested)
  used four times as many batches to amortize learning.
* These are medians over fresh processes with rotated
  order and fresh input seeds. The CPU savings
  over restart were 3.94%, 3.74% and 4.44%. Elapsed
  savings were 3.91%, 3.79% and 4.53%. The original
  procedures provided an answer 99.07% to 99.08% of
  the time. All traces agreed, including the missing
  values. The edit service includes finding and
  verifying inverses. The full learner charge comes
  from the earlier timed discovery for each method.
* This tests repeated use after practice. Each edit
  replaced the same position in every row with
  independently sampled values. The replacement
  supplies the old value from the stored inputs.
  The workload measures all varying integer routines
  on integer lists from the earlier collection,
  including procedures learned from mistaken proposals.
  It says nothing about accuracy on new dev requests.

See `launch/wsfjob.py`, `launch/wsfgrid.py`,
`launch/plot-undoing-an-item.py`,
`whole-collection.log`, `time-all-edits.log`,
`wsf-results.json`, `was2-results.json`
and `umz-results.json`. 2026-12-27 Pacific.

## Can the earlier advantage survive compiling both learners?

The [service comparison](#the-cost-of-answering-at-every-step)
gave the predictive learner a specialized native
loop. Its rival kept the previous answer and used
a learned program to combine it with the answer on
the new symbol. That program ran through the full
stack interpreter after Python gathered the symbol
answers. The original difference includes these costs.

* Repeat discovery on the original set of varying
  list-to-integer programs. Compile the learned
  scalar updates to straight-line integer operations
  by tracking stack values symbolically. Leave their
  learned algorithms, validation and symbol tables
  unchanged. Use the same batched native interface,
  input lookup, integer checks and output conversion
  as the predictive learner. Charge for generating
  the per-program instructions. Compare against
  the original interpreter and direct execution.
  Check the two new kernels against the earlier
  implementations, including repeated and alternating
  inputs. Reject missing or changed answers.
* Use the earlier workload with new stream seeds.
  Start with a pilot, then rotate order across three
  runs. Keep all routines that did not get an update
  rule on direct execution. Include discovery,
  fitting failures, validation, setup, output
  consumption and process costs. Exclude warm native
  builds and independent replay. On just the routines
  covered by both learners, compare recurring service
  costs with the same routine order, streams and
  output checks.
* Predict that direct compilation recovers at
  least half the earlier **service** difference
  between learners and that scalar state is at
  least as fast as predictive state on the common
  routines. Still expect predictive updates to
  win the full job because they cover more routines.
  Also measure running both learners and preferring
  the scalar rule wherever it works. Require 5%
  savings over the faster individual learner on
  both paid clocks for a recommendation. Report
  the reuse needed to pay for the additional
  learner if the recurring cost is lower.
* This tests the earlier job, where the teacher
  can be queried on a known alphabet. We have
  inspected the learned programs to choose the
  supported instructions. Generalization to
  arbitrary programs is open. No new synthesis
  benchmark, dev or test. Prefix `wat`.
  2026-12-27 Pacific.

## Can the learner predict its own answers about a new symbol?

The [history basis](#predicting-future-answers-recovers-updates-that-a-single-answer-cannot)
selects questions about what might come next. A
second kind of sharing is possible. To process a
new symbol x, the learner normally asks the
teacher about many short sequences containing x.
If two such answers differ by **twice** a third
one on familiar symbols, try asking only for the
independent answers.

* Keep the original histories, continuations,
  training alphabet and eligibility from `wax`.
  Within each procedure take the table with
  familiar symbols as rows and response functions
  as columns. Start with the constant and the
  symbol itself. In order of increasing surrounding
  context length, retain each column linearly
  independent of its predecessors. Fit exact
  rational equations for all other columns.
  Ask the teacher only for the retained entries
  for new symbols. Require integer predictions
  and reconstruct the **whole** machine before
  evaluating any new sequences. No access to
  fresh answers for learning which probes to use.
* Compare to requesting the complete table, to
  centering and sharing only identical variations,
  to omitting the free symbol column, and to
  sharing the basis across procedures. Also try
  filling missing entries of the earlier
  [centered unary program learner](#sharing-differences-improves-recovery-with-less-search)
  from its successes, without consulting a
  teacher on any new symbol. For that comparison
  keep every previously fitted entry and all
  synthesis work. Report within-procedure and
  cross-procedure results separately.
* Count individual new teacher queries per
  symbol relative to acquiring every context,
  including unsuccessful requests. Exclude the
  common prior discovery costs. Report agreement
  with the full responses wherever available
  after freezing predictions. Require every
  prefix on the original familiar, wider and
  stress panels used in `way`. Include all
  original varying scalar procedures in recovery
  rates, including failures of initial discovery.
  Do not equate query savings with time.
* Predict at least 50% fewer new queries and
  unchanged recovery through the wider panel
  within procedures. Require agreement on the
  stress recovery as well before pursuing a
  public implementation. Expect less reliable
  sharing across procedures and at least three
  more points on wide without queries by filling
  in missing programs. No dev or test. Prefix
  `wav`. 2026-12-27 Pacific.

## A few short questions suffice on new integers

**The learner asked 94.03% fewer questions about
new symbols and matched every available response
through the stress panel.** Whole-procedure
recovery stayed at 53.23% through the wider
panel and 48.39% through stress. The learner
chose its questions separately for each procedure.
Giving it no access to the numeric value of
the symbol still saved 91.13%.

For example, for the square of a running sum,
the answers after adding x to different histories
have the form (x + a)². Once the learner knows
the constant and x, it can ask for x², then
predict all the other answers. It fits those
relations on familiar symbols. It never needs
to know the formula for the function.

| How to get response entries | New queries used | Familiar | Wide | Stress | Available entries matched on stress |
|---|---:|---:|---:|---:|---:|
| Ask about every context | 100.00% | 53.23% | 53.23% | 48.39% | 100.00% |
| Share constant differences | 13.48% | 53.23% | 53.23% | 48.39% | 100.00% |
| Linear, starting with a constant | 8.87% | 53.23% | 53.23% | 48.39% | 100.00% |
| Linear, starting with constant and x | **5.97%** | 53.23% | 53.23% | 48.39% | 100.00% |
| One basis across all procedures | 1.88% | 53.23% | 44.35% | 40.32% | 81.91% |
| Earlier centered programs | 0.00% | 45.16% | 40.32% | 36.29% | 81.45% |
| Fill within a procedure | 0.00% | 45.16% | 40.32% | 36.29% | 81.79% |
| Fill across procedures | 0.00% | 53.23% | 41.94% | 37.90% | 85.98% |

The local plan needed no new question for 53.03%
of procedures with a complete training table.
Coverage includes the original failures. Missing
predictions count against agreement when a teacher
answer is available. Filling gaps in the program
learner helped less than predicted. A common
basis across procedures had enough degrees of
freedom to explain every familiar response and
then made many errors outside that range.

These savings concern new teacher calls only.
They exclude learning the original state, fitting
the equations and assembling a machine. See
`launch/wav.py`, `symbol-questions.log`,
`wav-results.json`, `wax-results.json`,
`way-results.json` and `umx-results.json`.
2026-12-27 Pacific.

### Does the same rule work on a different set of procedures?

* Expose the within-procedure planner in the
  public predictive state API. Keep exhaustive
  response tables available as before. Check
  that the public implementation reproduces all
  selected questions, response entries, and
  complete-procedure decisions on the earlier
  study. Verify independent integer and text
  examples, including fractional and missing
  reconstructions. Keep the known limitation
  visible with a case that fits and extrapolates
  incorrectly.
* Then use the separate Python procedures
  from `umr-results.json`. Fit fresh histories
  and suffixes with the same sampler as the
  stack study. For integers use the earlier
  training alphabet and extend to −50 through
  50. For text, shuffle the earlier printable
  characters with seed 9191, reserve the last
  third, and give the learner no numeric
  representation. Use all known singletons as
  possible contexts as in the stack experiment.
  Keep undefined teachers and failed initial
  fits in the denominator.
* Compare extension with every new context to
  extension with the local planner. Test every
  prefix on fresh streams of length 8 and 16
  over familiar symbols and length 16 over the
  full alphabet. Also report the change in
  queries **including** learning the initial
  state and familiar responses. Count teacher
  requests as issued, with repeated sequences.
  Hold back evaluation queries. Expect at least
  50% savings on new contexts in each domain,
  no lost recovery against full acquisition,
  and at least 99% of available responses
  correctly predicted. Inspect any exception.
  No dev or test. Prefix `wqy`. 2026-12-27 Pacific.

## The predictive learner covers more expensive routines

![Timing different state choices with both updates compiled](../reports/learning-value-20261221/comparing-learned-state.png)

**Keep the predictive learner for this workload.**
It saved 32.58% CPU and 32.56% elapsed against
recomputing and 17.56% and 17.46% against compiling
the scalar updates. Even the smallest of the
latter savings was over 16% across repetitions.
This is repeated execution of previously
submitted programs, including incorrect ones.
It does not measure solve rate.

| Implementation | Routines updated | Service CPU s | Service elapsed s | Paid CPU s | Paid elapsed s |
|---|---:|---:|---:|---:|---:|
| Original procedures | 0.00% | 52.25 | 53.79 | 52.25 | 53.79 |
| Last answer, interpreter | 42.74% | 40.49 | 41.64 | 43.31 | 44.55 |
| Last answer, compiled | 42.74% | 39.92 | 41.04 | 42.73 | 43.95 |
| Future answers, compiled | 53.23% | 29.92 | 30.80 | **35.23** | **36.28** |
| Learn both, prefer last answer | 61.29% | **28.52** | **29.35** | 36.63 | 37.75 |

Compiling the scalar programs recovered just
5.44% of the original CPU difference in this
repeat and 5.50% of the elapsed difference.
On the 34.68% of routines where both learners
succeeded, scalar state was faster by 3.16%
CPU and 3.83% elapsed. Both took under a
second for service there. The difference on
the full workload comes primarily from which
other procedures still have to run directly.

Installing both saved a further 4.71% CPU and
4.70% elapsed in service but cost 3.99% and
4.04% more after paying for discovery. At
the measured rates it takes roughly twice
this workload to recover that extra outlay.
The combined learner paid for discovering
both sets of rules independently.

The scalar compiler replaces stack operations
with integer registers. It supports the observed
instructions, including conditional projections.
Both learners use the same symbol lookup, batch
loop and output conversion. All learned rules
matched earlier discovery and all output traces
matched direct execution, including unavailability.
See `launch/watjob.py`, `launch/watgrid.py`,
`launch/watexec.py`, `launch/wat-batch.cpp`,
`wat-check.json`, `wat-live.log`, `wat-results.json`
and `launch/plot-comparing-learned-state.py`.
2026-12-27 Pacific.

## The smaller query set transfers to numbers and text

![Question savings, procedure accuracy and a failed extrapolation](../reports/learning-value-20261221/questions-about-symbols.png)

**The public [query planner](../experiments/traced_fragments/predictive_queries.py)
reproduced all selected contexts and table
responses on the original stack routines.**
All decisions agreed through stress. The
following comparison used the separate
Python population, with fresh contexts and
a split of printable characters for text.
No procedure changed its recovery status.

| Python teacher | New queries saved | Total queries saved | Available entries matched | Familiar | Wider, all questions | Wider, selected |
|---|---:|---:|---:|---:|---:|---:|
| Integers | 98.20% | 33.21% | 99.89% | 39.68% | 38.10% | 38.10% |
| Text | 97.86% | 5.00% | 100.00% | 78.12% | 78.12% | 78.12% |

The initial tables cost much more on text.
Total queries include those tables and the
new symbols, excluding evaluation. The new
query saving counts just the extension.
Whole procedures must answer every tested
prefix. Failed initial discovery stays in the
denominator. The numerical value of a symbol
was available only on the integer problems.

The errors came from the clipped list minimum
and its negation. For any familiar x between
−6 and 6, putting 6 in front of x cannot
change the minimum. At 7 the learner predicted
7 instead of 6, and −7 instead of −6 after
negation. The full acquisition system also
failed to recover these procedures on the
wider panel. Exact agreement on familiar inputs
is insufficient to trust a compressed table.

See the [worked example](../docs/GUIDE.md#predict-the-next-answer-with-fewer-queries),
`launch/wqy.py`, `public-symbol-questions.log`,
`wqy-results.json`, `umr-results.json`,
`launch/wqyinspect.py` and `wqy-exceptions.json`.
2026-12-27 Pacific.

### Does predicting the table save time after paying for the equations?

A teacher query and a rational solve can have
very different costs. Time them together for
the [repeated service job](#the-predictive-learner-covers-more-expensive-routines).
The history matrix is identical for all symbols
of a procedure. A single inverse with integer
numerators can replace repeated elimination.
Use the same arithmetic on both kinds of table.

* Repeat discovery for every varying scalar
  procedure in the service comparison. Compare
  complete acquisition to asking for independent
  entries outside the familiar integers −6 to 6.
  Finish the alphabet −50 to 50. Cross with
  solving separately and computing one inverse
  per history matrix. Normalize each final
  transition to its least denominator. Freeze
  the public planner. Include the full cost of
  generation, any failed fits, all validation
  and process startup. Report separately time
  for acquiring transition tables and compiling
  them, with the cost of planning included.
* Rotate fresh processes across three repetitions,
  with common native builds warm. Check every
  installed machine and original procedure against
  the recent service job and retain the same
  native validation. Count actual queries for
  fitting, independent of their CPU price.
  Require identical installations for timing
  comparisons. Compare the service cost by
  reusing its measured times only if all exported
  rules agree, labeling any such sums as projections.
* Expect 5% less CPU and elapsed on complete
  discovery for the combination versus the
  original implementation. Require at least
  5% savings in both on discovery to change
  the public compiler. Check whether the
  question planner by itself earns its cost
  against the same compiler with full acquisition.
  No dev or test. Prefix `wqz`. 2026-12-27 Pacific.

## Choosing questions also reduces learning time

![The cost reduction from table entries to total learning time](../reports/learning-value-20261221/paying-for-questions.png)

**Use the public planner with the ordinary compiler.**
The learner spent 10.21% less CPU and 10.34% less
elapsed on discovery and validation. The complete
set of learned rules, including every initial value
and transition, matched the original in every repeat.
Selecting questions alone saved at least 9% on
both clocks in every rotation.

| How to learn | Table CPU s | Table elapsed s | Discovery CPU s | Discovery elapsed s |
|---|---:|---:|---:|---:|
| Ask every question | 0.925 | 0.953 | 5.169 | 5.336 |
| Select questions | 0.416 | 0.428 | 4.641 | 4.784 |
| Ask all, invert once | 0.644 | 0.663 | 4.912 | 5.059 |
| Select, invert once | 0.199 | 0.204 | 4.491 | 4.652 |

* The [planner](../experiments/traced_fragments/predictive_queries.py)
  removed 82.18% of queries to get the transitions
  and initial values, or 25.39% including the
  first tables used to choose the state. This
  workload includes the familiar symbols and
  failed fits. The [94.03% saving](#a-few-short-questions-suffice-on-new-integers)
  was for unfamiliar symbols on admitted procedures.
* Inverting once and selecting questions together
  cleared the 5% target with 13.12% CPU and 12.81%
  elapsed savings. The compiler change alone saved
  4.98% and 5.17% with all questions, 3.24% and
  2.75% with selected questions. Neither cleared
  the threshold on both clocks. Keep this change
  experimental.
* Adding the common [measured service cost](#the-predictive-learner-covers-more-expensive-routines)
  projects 1.50% less CPU and 1.53% less elapsed
  for selection alone, 1.93% and 1.89% for both.
  These are projections for a fixed workload of
  repeated execution. No deployment was retimed.

Medians of fresh processes. The table columns
include question planning, teacher execution
for the transitions and compilation. Discovery
includes those steps. See `launch/wqzjob.py`,
`launch/wqzgrid.py`, `wat-learn-predict.json`,
`wqz-results.json`, `wqz-live.log`,
`launch/plot-paying-for-questions.py` and
`pay-for-symbol-questions.log`. 2026-12-27 Pacific.

### Can earlier programs teach us which histories to try first?

A continuation that distinguishes similar histories
for one program may be useful on another. Learn
a short list of tests from previous programs.
Try to share the questions even when the answers
and rules differ. The [active learner](#smaller-fixed-tables-compete-on-numbers-less-on-text)
needed to find its own counterexamples. Here
choose the starting table before observing any
answers from the new teacher.

* Use the [same stack programs and Python tasks](#the-smaller-query-set-transfers-to-numbers-and-text).
  For each population, split into five parts. Shuffle
  stack procedures with seed 91927. Keep Python
  programs with the same first operation together,
  balancing by group size. Rotate which part
  supplies experience. Charge a full discovery
  table on that part. Each other procedure receives
  a smaller table. Keep the public question planner
  for transitions in every arm.
* On complete training tables, choose prefixes and
  suffixes separately. Add the context that increases
  rank for the most training procedures, up to rank
  seven, preferring shorter contexts on ties. Always
  include the empty suffix. Take seven per axis so
  the learner can still detect excess rank. Compare
  to the original order and shuffled contexts at
  equal size with identical experience costs. Also
  compare to a larger shuffled square on every
  procedure, spending the same total budget on
  initial tables without learning. Round side
  length down. Include full tables as reference.
* Score recovery of every prefix on the familiar
  and wider panel jointly. Use the Python setup
  above on all populations with fresh random streams
  (seeds 93250 through 93252). Keep the same
  familiar alphabets and context pools. Average
  outcomes over rotations and track gross wins
  and losses on the later procedures alone. Count
  all teacher queries during fitting, including
  failed fits and transition learning. Also count
  symbols in those queries. This measures data
  efficiency, separate from time or dev solve rate.
* Expect most benefit on text. Look for at least
  two points over equally small shuffled tables
  on later tasks, and a gain over the larger
  allocation on the whole stream at no greater
  total query cost. Require both in at least two
  populations to recommend general use. No dev
  or test. Prefix `wra`. 2026-12-27 Pacific.

## Previous teachers can hide distinctions needed by the next one

**Keep exploring on the new task.** Even a larger
shuffled table cost less than learning the contexts
on the numeric tasks. On Python, prior experience
sometimes favored only singletons and the empty
suffix. No such table can exhibit changes that
require varying the length of a history.

| Source | Full | Original order | Shuffled | Learned | Larger shuffle | Learned queries | Larger queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stack lists | 53.23% | 33.87% | 50.32% | 51.77% | 52.74% | 48.56% | 31.48% |
| Python numbers | 38.10% | 14.60% | 36.19% | 20.48% | 37.62% | 52.33% | 32.80% |
| Python text | 78.12% | 15.62% | 32.19% | 34.69% | 60.62% | 23.88% | 26.27% |

Recovery requires every prefix through the wider
panel. Queries are relative to full acquisition
of the initial table with the same public planner
for transitions. Each rotation paid for all
procedures. The larger shuffle got a similar
budget for the initial table alone.

* On later tasks, wins and losses against shuffled
  contexts at equal size were 2.42% and 0.60% on
  stack, 0.60% and 20.24% on Python numbers,
  13.28% and 10.16% on text. Only text cleared
  the two point target. None beat the larger
  allocation.
* The initial table can also tell us to **stop**.
  On stack the larger shuffle found no usable
  basis in 41.94% of cases against 21.13% for
  learned contexts. This avoided the cost of
  learning many transitions for poor models.
  Charging for input symbols instead of queries
  still favored the larger shuffle on both
  numeric populations.

The stack split can include related routines.
The Python split separates first operations and
its parts have different sizes. Rotations reuse
teachers. See `launch/wra.py`, `teaching-contexts.log`
and `wra-results.json`. 2026-12-27 Pacific.

### Can failures on a few questions choose both histories and continuations?

Use [adaptive cross approximation, Algorithm 1 in Hofreither](https://www.gs.jku.at/pubs/NFNreport55.pdf#page=9)
on the table of answers to prefix plus suffix.
If a prediction fails, query the entire row and
column through the failure. This supplies both a
distinguishing history and a new quantity worth
remembering. Keep the arithmetic exact. A small
set of probes can miss a distinction. The
resulting machine is still a proposal.

* Keep the preceding populations, fresh panels
  from that comparison, context pools, transition
  planner and scoring. Work on each procedure
  separately. Ask the empty suffix for all
  prefixes first, using the first nonzero answer
  to start. For probes pair all prefixes with a
  permutation of the nonempty suffixes. Use two
  permutations in the main comparison, also
  inspect one and four. If a probe has nonzero
  residual, acquire its row and column, update
  the predictions and check the probes again.
  Reject missing answers or rank above six.
* Compare to shuffled rectangles using 25%, 50%
  and 75% of each axis (round up, always include
  the empty suffix) and to the full table. Use
  three paired shuffles starting with 91938. Count
  each requested cell once within the initial
  table, then charge for all transition queries
  as before. Count query lengths separately.
  Report all comparisons even if question costs
  are out of order.
* Look for recovery within one point of full
  discovery using at most half its questions
  on every population. Compare to the cheapest
  fixed rectangle reaching that target. Require
  a further 10% saving against it on at least
  two populations for a general recommendation.
  In particular check text, where rare symbols
  should favor covering each axis. No timing
  claim. No dev or test. Prefix `wrb`.
  2026-12-27 Pacific.

## Crossing through mistakes misses rare interactions

**The main comparison reached the numeric targets
for recovery but missed on text.** Extending a
table along mistakes kept 53.23% on stack using
33.59% of all questions. A fixed half of each
axis came within a point and cost nearly the
same. On Python numbers that fixed choice cost
less. On Python text, even four matchings failed
to expose all the distinctions.

| How to choose entries | Stack recovery | Questions | Python numbers | Questions | Python text | Questions |
|---|---:|---:|---:|---:|---:|---:|
| Full | 53.23% | 100.00% | 38.10% | 100.00% | 78.12% | 100.00% |
| 25% of each axis | 45.43% | 33.78% | 25.40% | 31.30% | 60.42% | 14.45% |
| 50% of each axis | 52.42% | 34.25% | 37.30% | 34.47% | 67.19% | 32.85% |
| 75% of each axis | 53.23% | 61.80% | 38.10% | 62.07% | 67.71% | 61.14% |
| One matching | 52.69% | 37.76% | 37.04% | 42.84% | 67.71% | 14.60% |
| Two matchings | 53.23% | 33.59% | 37.57% | 38.24% | 70.31% | 17.06% |
| Four matchings | 53.23% | 36.84% | 38.10% | 41.75% | 70.83% | 19.64% |

Queries include transitions. The main comparison
used 28.41%, 33.81% and 21.27% of the input
symbols respectively. There were no extra
recoveries over full acquisition in this arm.
Details in `launch/wrb.py`, `probing-pivots.log`
and `wrb-results.json`. 2026-12-27 Pacific.

**Why visiting every row and column can still
fail.** For a count of the letter a plus one,
texts containing a are rare. With an initial
pivot that never contains a, the model predicts
the product of the two separate answers. It
gets the sum plus one right whenever either
side has no a. Only joining two strings that
both contain a reveals the error. Other misses
involved length transformations and vowel counts.

### Can the learner test interactions between distinct behaviors?

After the random probes agree, group histories
by their answers on every chosen continuation.
Likewise group continuations by their answers
on the chosen histories. Try one representative
from each pair of groups to look for a new
mistake. Recompute the groups after gaining a
pivot. The aim is to spend questions on rare
interactions. A [related strategy for changes to individual items](traced-learning-local-changes.md#learning-from-the-axes-misses-both-targets)
still missed some cases.

* Freeze the rule before changing inputs. Keep
  the two initial matchings. Use the first member
  of each group. If testing all the remaining
  pairs of representatives would take more
  questions than two further matchings, stop.
  Keep that limit across all extra rounds. Also
  compare with the same rule using uniformly
  sampled missing cells as its extra questions,
  matching the request size at each decision
  before any divergence. Retain the ordinary
  two and four matching rules and full acquisition.
* Check the preceding example separately. For the
  main comparison regenerate all random histories,
  continuations and probe matchings in each of
  three draws, with seeds starting at 94100 in
  steps of 100. Keep the familiar symbols, then
  separately shuffle which text symbols are
  familiar. Use fresh test sequences each time.
  Reuse the procedures. Keep transition queries
  and failed attempts in the cost. Check for new
  mistakes even where total recovery is unchanged.
* Predict an improvement of at least three points
  over four matchings on text at no greater
  question cost, with recovery within one point
  of full acquisition in every population and
  at most half the questions. Check that new
  gains also beat spending the same amount on
  random pairs. Treat this as the case for a
  public option. Evaluate speed separately if
  warranted. No dev or test. Prefix `wrc`.
  2026-12-27 Pacific.

## Tests between distinct behaviors recover the missed text rules

![Apparent doubling fails when two rare histories meet](../reports/learning-value-20261221/finding-rare-pairs.png)

**Keep an option for expensive teachers.** The learner
groups histories that currently give identical answers.
It does the same for continuations. When a representative
pair disagrees with the prediction, both the history and
the continuation become part of the state. This found
the missing interaction in the count of a plus one.

| Source | Full | Two matchings | Extra random pairs | Four matchings | Distinct pairs | Questions vs full | Symbols vs full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stack lists | 53.23% | 52.96% | 52.96% | 53.23% | 52.96% | 32.44% | 28.37% |
| Python numbers | 38.10% | 37.30% | 37.57% | 38.10% | 37.83% | 37.95% | 34.28% |
| Python text | 78.65% | 70.31% | 70.31% | 73.44% | 78.65% | 18.36% | 23.54% |
| Reshuffled text alphabet | 77.60% | 69.27% | 69.27% | 72.92% | 77.60% | 18.26% | 23.40% |

These are whole procedures correct on all tested
prefixes through the wider panel. Each draw used
fresh probes and test sequences on the same
procedures. The reshuffle is another check on
the text population. All comparisons use the
public planner for transitions.

* Compared with four matchings, testing distinct
  pairs gained 5.21 points using 5.75% fewer
  questions on text, and 4.69 points with 5.86%
  fewer on reshuffled text. The extra random pairs
  drew exactly as many initial challenges, then
  diverged after a discovery. On text their final
  costs were 16.36% and 16.26% of full acquisition.
  The stronger four matching control cost 19.49%
  and 19.40%.
* Every text recovery decision agreed with the
  full method. On each numeric population the loss
  was about 0.27 points. The sparse method missed
  rank five when it only exposed rank four, including
  for a tuple length halved twice. It never recovered
  an additional procedure relative to full acquisition.
  The independent test covers finite sequences.
  Correctness on other inputs is open.

See `launch/wrc.py`, `testing-interactions.log`
`wrc-results.json` and `launch/plot-finding-rare-pairs.py`.
2026-12-27 Pacific.

### Before making sparse discovery available

* Repeat all the last comparison's distinct-pair
  fits with a public implementation. Require
  identical histories and continuations where
  fitted, query and symbol totals, and recovery
  decisions for every procedure. Include the old
  count example. Check against dense integer
  elimination separately on deterministic examples,
  including rejection at excess rank. Prefix `wrd`.
* Time the [earlier stack discovery workload](#choosing-questions-also-reduces-learning-time)
  with the public planner and compiler held fixed.
  Compare dense state discovery with two matchings
  plus distinct pairs, seed zero. Keep the
  original contexts. Alternate fresh processes
  over three repetitions and verify repeated
  installations and both native checks. Expect
  a 5% saving on both clocks for discovery.
  Require identical sets of admitted routines
  for an equal coverage claim. The coordinates
  of a state can differ. Check all output traces
  on the first complete [original service workload](#the-predictive-learner-covers-more-expensive-routines)
  against its saved direct execution if sparse
  discovery finishes. Charge fallback for missing
  rules. No new service timing claim.
* Measure the break-even dependence on teacher
  cost separately by timing acquisition on the
  Python procedures with the same discovery
  methods and original context pools. Keep the
  familiar and wider panels of the [initial transfer study](#the-smaller-query-set-transfers-to-numbers-and-text).
  Charge table acquisition, planning and compilation,
  with evaluation separate. Compare median CPU
  and elapsed over three interleaved repetitions.
  Report recovery differences. A query reduction
  alone need not save time on inexpensive tasks.
  No dev or test. Prefix `wre`. 2026-12-27 Pacific.

## Sparse discovery is faster even after validation on stack

![Discovery cost and accuracy on stack, Python integers and text](../reports/learning-value-20261221/paying-for-histories.png)

**The public implementation reproduced the research
decisions.** It chose the same pivots and asked
the same questions in the same order in each
comparison, with matching costs in queries and
input symbols. All recovery decisions matched.
For the old count example, the audit restored
the random generator after the older protocol's
shuffles. The ordinary default also recovered
the count on its tests. [Run the example](../docs/GUIDE.md#find-which-histories-are-worth-testing).

| Teacher and scope | Full recovery | Sparse recovery | Questions saved | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Stack, complete discovery | 53.23% | 53.23% | 66.36% | 23.04% | 23.63% |
| Python numbers, acquisition | 38.10% | 37.30% | 63.34% | 6.93% | 7.15% |
| Python text, acquisition | 78.12% | 78.12% | 80.99% | 27.90% | 28.50% |

* Both stack learners used the same transition
  planner, ordinary compiler, training inputs
  and final validation. Discovery went from
  4.676 to 3.599 CPU seconds and 4.867 to
  3.717 elapsed. Every repetition saved over
  22% on each clock. They admitted the same
  routines. The [sparse implementation](../experiments/traced_fragments/predictive_cross.py)
  passed both native checks. All outputs including
  missing values on the replayed workload agreed
  with direct execution. This is a different
  comparison from the [savings on transition queries](#choosing-questions-also-reduces-learning-time).
  Do not add the percentages.
* Python times include fitting the rules, without
  subsequent testing or process startup. CPU went
  from 0.856 to 0.797 seconds on numbers and
  1.258 to 0.907 on text. Every repetition saved
  time on both clocks. Halving a length twice
  was lost on numbers. These timings used the
  original contexts and a single probe seed.
  The [independent draws](#tests-between-distinct-behaviors-recover-the-missed-text-rules)
  are a better guide to recovery variation.

Evidence in `launch/wrd.py`, `wrd-results.json`,
`public-behavior-pairs.log`, `launch/wrejob.py`,
`launch/wregrid.py`, `wre-live.log`,
`wre-results.json`, `wat-0-direct.json`,
`wre-traces.json` and `launch/plot-paying-for-histories.py`.
2026-12-27 Pacific.

### Can the learner detect a missing state using only answers it already bought?

A sparse table might agree with every entry
because the representation was fit to those
entries. Applying the learned transitions one
symbol at a time imposes another constraint.
If they do not reproduce those very same
answers, pay for full discovery on that
procedure. Test whether this recovers omitted
distinctions cheaply.

* Compare sparse, dense and sparse with repair.
  Fit from familiar symbols as above. Before
  extending to the wider alphabet, replay all
  observed inputs from identification and
  familiar transition queries. Check the final
  answer on each and require integral prediction
  throughout. If any disagrees, use dense discovery
  with the same contexts, then extend the selected
  machine using the usual planner. Leave failed
  initial fits alone. Also test a cheaper check of
  just the original prefix pool. Give each arm
  its own cache of exact teacher answers. Count
  distinct inputs charged during fitting as well
  as total requests including cache hits. Count
  failed fits. Compare to requesting the same
  fraction of dense retries at random among
  eligible fits, in expectation.
* Revisit the earlier numeric failures separately.
  Then test fresh draws starting at seeds 95100,
  95200 and 95300 with the [distinct pairs protocol](#tests-between-distinct-behaviors-recover-the-missed-text-rules)
  on stack, Python numbers and shuffled text.
  Also draw a separate set of stack teachers
  from the other ungraded 25k practice orders,
  retaining only new practice response patterns
  under the original varying integer criterion.
  These orders share a training corpus. Keep
  repeated draws together when interpreting
  the result.
* Look for no lost full-table recoveries, fewer
  than half the distinct inputs and at least
  half the loss recovered beyond random retry
  on sources with failures. If there is no loss
  to fix, judge only overhead there. This is a
  data efficiency diagnostic. Full replay in
  Python could spend more time than it saves.
  No dev or test. Prefix `wrf`. 2026-12-27 Pacific.

## Replaying the paid inputs can expose a missing state

**On the extra stack procedures, replay erased a
0.76 point deficit.** The learner reused inputs it
had already asked about. When its sequential
predictions disagreed with their answers, it
retried with the full table. The cheaper check
of the outputs on the original prefixes alone
missed the distinction.

| Procedure source | Full | Sparse | Random retry | Replay and retry | Retried | Distinct inputs used | Calls including repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stack | 53.23% | 53.23% | 53.23% | 53.23% | 2.69% | 32.38% | 35.37% |
| Other stack orders | 31.82% | 31.06% | 31.16% | 31.82% | 1.52% | 34.11% | 36.09% |
| Python numbers | 38.10% | 38.10% | 38.10% | 38.10% | 10.05% | 44.05% | 50.13% |
| Python text | 71.88% | 71.88% | 71.88% | 71.88% | 18.75% | 32.31% | 39.18% |

* Recovery matched full discovery procedure by
  procedure. Costs are relative to the full fit,
  averaged over the draws. Random retry gets
  the same probability of retry among successful
  initial fits in expectation. The earlier stack
  and Python misses also both recovered. Retrying
  those cases in isolation used more distinct
  inputs than starting with the full table.
* Evidence of a fresh repair is narrow. It came
  from a single input draw on other stack
  procedures with new practice response patterns,
  still from the same training corpus. In the
  other populations, the new probes left no
  lost recovery to fix. On text, retries increased
  the distinct input budget from 14.07% to 32.31%
  without any additional recovery. Treat this as
  a diagnostic. It does not establish that
  replaying everything is worth the time.

See `launch/wrf.py`, `replay-paid-inputs.log`,
`wrf-results.json`, `cpr1-25000.json` and
`cpr2-25000.json`. 2026-12-27 Pacific.

### Does each coordinate really predict its continuation?

Test an internal consistency check that needs
only the basis and compiled machine. Let H be
the table on pivot histories and suffixes.
Running each pivot history should give the
**entire** corresponding row of H as the state.
If coordinate j predicts suffix s, applying
the transitions for s to an arbitrary state
and reading the first coordinate should return
the original coordinate j. Check this by
multiplying the first unit column backwards
through s and comparing it with unit column j.
Use exact integer products and denominators.
When H is invertible, testing on its rows would
suffice by linearity. This condition alone
cannot validate an unseen input, or guarantee
integral intermediate states on every future
sequence.

* Use either failed identity to request a full
  fit from the same teacher. Compare to each
  identity alone, replay of the pivot grid only
  and replay of every paid query. Record the
  alternatives on each case. No new teacher
  questions to decide. Keep the last study's
  accounting. Revisit the earlier failures and
  use three fresh draws from 96100 in steps of
  100 on all the preceding populations.
* Predict the combined check catches all earlier
  repairable losses. Check for any new losses
  relative to full discovery, and whether it
  requests fewer dense retries than replaying
  everything. Retain a compact check for timing
  only if it catches the earlier cases, uses
  fewer than half the distinct questions of
  full discovery everywhere and loses no fresh
  recoveries. Compare workloads using the
  number of symbol steps needed for each
  decision. No dev or test. Prefix `wrg`.
  2026-12-27 Pacific.

## Checking what the coordinates mean is much cheaper in symbol steps

**Use both directions.** The history check alone
missed a fresh case. The continuation check alone
missed the earlier stack failure. Together they
found every earlier repairable miss. On the fresh
draws the resulting learner agreed with full
discovery on all recovery decisions, using
0.37% to 1.02% as many symbol steps for the
check as replaying all the paid inputs.

| Population | Sparse | Check histories | Check continuations | Both and retry | Distinct inputs vs full | Check steps vs replay |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 53.23% | 53.23% | 53.23% | 53.23% | 32.10% | 0.63% |
| Other stack orders | 30.30% | 31.06% | 31.82% | 31.82% | 34.71% | 0.61% |
| Python numbers | 37.83% | 38.10% | 38.10% | 38.10% | 44.27% | 1.02% |
| Python text | 73.44% | 73.44% | 73.44% | 73.44% | 29.84% | 0.37% |

* Checking only the pivot grid also caught
  all these losses. Testing the two identities
  took 26.40% to 39.60% as many steps as
  that smaller replay. A step is one symbol
  applied to a state or backwards to a column.
  These steps can have different time costs.
* The combined rule requested fewer dense
  retries than full replay on the original
  stack procedures (1.34% vs 2.69%), Python
  numbers (10.32% vs 13.23%) and Python text
  (16.67% vs 18.75%). The rate was the same
  on other stack orders (2.27%). Most text
  retries were unproductive. The check only
  tests specific identities and does not
  establish that full discovery would succeed.

See `launch/wrg.py`, `do-coordinates-predict.log`
and `wrg-results.json`. 2026-12-27 Pacific.

### Before timing consistency and repair

Does the extra work erase the advantage over
a full table? Compare dense, sparse, sparse with
a retry on either failed identity and sparse
with a retry on failed pivot grid replay. Repeat
the [public timing protocol](#sparse-discovery-is-faster-even-after-validation-on-stack),
including validation on stack, fresh processes,
the original contexts, default seed and common
transition planner. Rotate the order over three
repetitions. Charge every requested entry even on
retry. Use no teacher cache in any arm here.

* On Python test the checks on the familiar
  machine before adding the wider symbols.
  On stack test on the compiled machine with
  the full alphabet before final validation.
  Its familiar transitions have the same values.
  Refit on the full starting table after a
  failed check, once. Keep a failed refit as
  a failure. Report accuracy and admission on
  each population. Check learned stack rules
  against the two earlier implementations.
  Repeat the trace audit only for new sets
  of installed rules.
* Require the full learner's decisions and
  5% less CPU and elapsed for a recommendation
  on each population. Expect stack and text
  to pass. Expect the numeric Python result
  to recover the lost rule but to cost time.
  Prefer the simpler pivot grid check unless
  the identities save 5% on both clocks or
  prevent a loss. No dev or test. Prefix
  `wrh`. 2026-12-27 Pacific.

## Repair preserves the speedup on stack and text

![A counter advances early and replay detects the error](../reports/learning-value-20261221/checking-the-basis.png)

**For stack, replay the pivot grid. For text,
check both state identities. For these numeric
Python routines, use the full table when time
matters.** The recommended checks preserved
the full table's recovery while saving over
20% on both clocks on stack and text.

| Teacher | Check before retry | Recovery | Questions saved | CPU saved | Elapsed saved |
|---|---|---:|---:|---:|---:|
| Stack | None | 53.23% | 66.36% | 22.82% | 23.43% |
| Stack | Grid | 53.23% | 63.12% | 20.99% | 20.72% |
| Stack | Identities | 53.23% | 63.12% | 21.20% | 20.95% |
| Python numbers | None | 37.30% | 63.34% | 1.72% | 2.05% |
| Python numbers | Grid | 38.10% | 50.60% | −3.08% | −1.86% |
| Python numbers | Identities | 38.10% | 60.40% | 0.24% | 0.57% |
| Python text | None | 78.12% | 80.99% | 28.33% | 28.55% |
| Python text | Grid | 78.12% | 65.03% | 12.91% | 13.43% |
| Python text | Identities | 78.12% | 80.99% | 27.56% | 27.48% |

Savings use full acquisition with the same
transition planner. As before, the stack times
include validation and process startup. Python
times cover acquisition only. These comparisons
use the original contexts and default seed.
No teacher cache. Use the [fresh draws](#checking-what-the-coordinates-mean-is-much-cheaper-in-symbol-steps)
to judge recovery across contexts.

* Testing the identities saved 0.26% CPU
  and 0.29% elapsed compared to grid replay
  on stack. Both installed exactly the earlier
  [audited sparse rules](#sparse-discovery-is-faster-even-after-validation-on-stack).
  No new service audit was needed.
* On text the corresponding savings were
  16.81% and 16.22%. The identity checks
  requested no retries in this draw, while
  replay requested retries on 14.06%. Both
  recovered all the same procedures. The
  retry rates were much closer in other draws.
  The identity check uses rational algebra on
  continuations. It does not require every
  intermediate state in a continuation to
  be integral. The interpreter does.
* On Python numbers, both checks recovered the
  length rule. The identity check's time advantage
  over full acquisition changed sign across
  repetitions, while grid replay always cost
  more. The timing threshold failed.

See `launch/wrhjob.py`, `launch/wrhgrid.py`,
`wrh-results.json` and `wrh-live.log`.
2026-12-27 Pacific.

### Before exposing the two consistency checks

Reproduce [both checks](#checking-what-the-coordinates-mean-is-much-cheaper-in-symbol-steps)
through the public methods on each prior draw
and the earlier failures. Recompute recovery
using their decisions and the saved outcomes.
Check the original Python timing inputs too.
Expect identical decisions. Where grid replay
alone fails, record whether the result is
missing or is an incorrect integer. Separately
test a fractional intermediate state and an
order-sensitive continuation. No new timing
claim, dev or test. Prefix `wri`.
2026-12-27 Pacific.

## Public checks reproduce every retry decision

The public [grid replay](../experiments/traced_fragments/predictive.py)
and [coordinate test](../experiments/traced_fragments/predictive_cross.py)
reproduced the corresponding private decisions,
including earlier losses. The resulting recoveries
matched full discovery on the preceding draws
and on the Python timing inputs.

Where grid replay alone failed, the interpreter
returned no result. In the original text timing
draw this happened on 14.06% of procedures. In
the numeric Python draw it happened on 7.94%.
All required symbols were present. The rational
continuation identity does not test whether an
intermediate state is integral. This explains
why the grid check retried more often. Passing
either check is insufficient to replace the
teacher on all future inputs.

See [the length example](../docs/GUIDE.md#check-the-state-before-relying-on-it),
[the fractional example](../tests/test_traced_predictive_cross.py),
`launch/wri.py`, `replaying-the-basis.log`,
`wri-results.json` and `launch/plot-checking-the-basis.py`.
2026-12-27 Pacific.

### Can an inconsistent prediction specify the missing memory?

Use [the counterexample construction for weighted automata, Proposition 1](https://www.cs.ox.ac.uk/james.worrell/MA-learning.pdf#page=2)
on mistakes the learner can find in its own
table. The paper uses an equivalence query.
Here the learner never receives one. It can
ask the original program for more answers and
may miss distinctions outside the chosen tests.

* Replay the pivot grid. On the first failed
  word, walk from its singleton. For each step
  from u to ux ask what the teacher says on ux
  followed by each selected suffix. If a prediction
  differs for suffix s, add history u and
  continuation xs. The missing entry is outside
  the old linear prediction, so verify the new
  table gains a rank. Refit, recheck and stop
  on agreement, missing responses or excess rank.
  Keep the existing limit of six and use a cache
  of teacher answers.
* Compare to full discovery, no repair, full
  retry on a grid failure and adding all splits
  of the failed word to the old pivots. Compare
  also to all splits of an unrelated random
  word of the same length. Use up to the
  same remaining number of rounds. Keep the
  transition planner and count all teacher
  questions, including failed fits. Use the
  [last study](#checking-what-the-coordinates-mean-is-much-cheaper-in-symbol-steps)
  for known failures, then fresh draws starting
  at 97100, 97200 and 97300 with the same
  original and additional stack teachers,
  Python numbers and reshuffled text.
* Look for recovery of all earlier misses,
  no fresh losses relative to full acquisition
  and 5% fewer distinct questions than full
  retry on at least two populations. Compare
  to adding all splits before recommending a
  more complicated learner. Report repeat
  calls separately. This is a query diagnostic,
  no time claim, dev or test. Prefix `wrj`.
  2026-12-27 Pacific.

## Matching the length of a failure was enough here

![Recovery and question costs for full and local repairs](../reports/learning-value-20261221/repairing-a-state.png)

**Try all splits before implementing the targeted
rank update.** Adding a history and continuation
at the first disagreement recovered every earlier
miss and matched the full learner's decisions on
fresh draws. So did splitting the whole failed
input, and so did splitting an unrelated sequence
of the same length. All three used the learner's
own error to decide when to repair.

| Source | Sparse recovery | After any repair | Distinct questions saved, one pair | All splits | Random splits |
|---|---:|---:|---:|---:|---:|
| Stack | 53.23% | 53.23% | 1.78% | 1.93% | 1.86% |
| Other stack orders | 31.06% | 31.82% | 2.97% | 2.89% | 2.87% |
| Python numbers | 37.83% | 38.10% | 14.74% | 16.14% | 15.65% |
| Python text | 72.92% | 72.92% | 47.79% | 52.56% | 52.32% |

Savings above are against retrying the full
table on a discrepancy, pooling question costs
across draws. In the figure the reference is
dense discovery from the start. The largest
savings occurred on text, where there was no
recovery loss to fix.

| Calls including repeats, relative to dense | Full retry | One pair | All splits | Random splits |
|---|---:|---:|---:|---:|
| Stack | 33.75% | 33.15% | 32.85% | 32.86% |
| Other stack orders | 35.68% | 34.30% | 34.33% | 34.33% |
| Python numbers | 50.20% | 43.24% | 39.60% | 39.74% |
| Python text | 38.50% | 24.67% | 19.03% | 19.08% |

For example, on a prior missed tuple routine,
the learner predicted zero where the teacher
gave one. It added the history `[4, -1]` and
the continuation `[-5, 3]`. The new row and
column increased rank, as did every completed
targeted update. The extra work of finding that
specific pair did not earn a general advantage
over adding all the splits. Means in this second
table use the within-draw ratios. These are
teacher questions and finite recovery tests.
There is no new timing or dev claim.

See `launch/wrj.py`, `repair-by-splitting.log`,
`wrj-results.json` and `launch/plot-repairing-a-state.py`.
2026-12-27 Pacific.

## Before changing how rare the missing interaction is

**What information is in a failure, beyond its
length?** In the preceding experiment any sequence
of the same length worked. Hold the length fixed
and vary the rarity of a hidden interaction.
Test whether a learner can turn a rare observed
mistake into an exact incremental algorithm. This
is a controlled experiment on new routines, with
no claim about the frequency of this problem in
real stack programs.

* A black box takes a sequence from an alphabet
  of eight symbols. It returns one plus the number
  of overlapping triples whose first, middle and
  last items belong to three secret sets. Each
  set is independently drawn with a fixed size
  of one, two or four. A random triple therefore
  contributes with probability 0.20%, 1.56% or
  12.50%. Changing the sets does not change the
  length of the interaction or the bound on the
  size of the state. Use paired random streams
  from seed 98100 with nested sets.
* Start the ordinary learner with singleton
  histories, the empty suffix and singletons
  as tests. Ask for final answers on the same
  fixed panel of uniformly drawn sequences of
  length 12. Charge the full panel, including
  trials with no mistakes. Use a panel budget of
  64 questions, also check a quarter of that.
  If a prediction fails, add every split of the
  first error as in the preceding study. Compare
  to splits of a fresh random sequence, a shuffled
  version of the failure, and adding a single
  history and test using the [rank argument](https://www.cs.ox.ac.uk/james.worrell/MA-learning.pdf#page=2).
  Repeat on the first remaining error with the
  same limit of six coordinates and at most five
  updates. Cache teacher responses within each
  learner. Compare to the initial learner without
  repair.
* Independently audit the learned state on the
  whole finite alphabet by closing the linear
  span of jointly reachable states of the teacher
  and learner. Require every learned coordinate
  to equal the true result after its selected
  continuation, for all nonempty sequences.
  Audit information cannot trigger a repair.
  Check the reference updates against a direct
  sliding window implementation. Price the
  distinct questions and symbols, including all
  unsuccessful learners and the paid validation.
* Predict at least 10 points more exact recovery
  with the actual failure than unrelated or
  shuffled words at the rarest setting and a
  smaller difference when common. Require a
  positive lower 95% bound versus both controls
  by paired draws. Prefer the rank repair only
  if it saves 10% of distinct queries or symbols
  vs splitting without losing recovery. Report
  the conditional result after a detectable
  error separately. If most remaining losses
  came from never detecting an error, compare
  how the initial test questions are chosen.
  No dev or locked test. Prefix `d28ci`.
  2026-12-29 Pacific.

## A rare failure teaches more than a sequence of the same length

**Keep the order of the error.** When a random
triple triggered the hidden computation with
probability 0.20%, using every split of a failed
test recovered an exact running algorithm 63.28%
of the time. Shuffling that same failure gave
17.58%. Using an unrelated sequence of identical
length gave 6.25%. The advantages were 45.70
points [39.45, 51.95] and 57.03 [50.78, 63.28]
respectively, by paired draws. At 12.50% trigger
probability the corresponding differences were
−0.78 [−2.73, 1.17] and −1.17 [−3.13, 0.39].

| Full validation, exact recovery | 0.20% | 1.56% | 12.50% |
|---|---:|---:|---:|
| Initial tests expose a mistake | 67.97% | 99.61% | 100.00% |
| No repair | 0.00% | 0.00% | 0.00% |
| Split a fresh sequence | 6.25% | 44.92% | 99.61% |
| Shuffle then split | 17.58% | 56.64% | 99.22% |
| All splits of the error | 63.28% | 94.53% | 98.44% |
| One new coordinate per error | 1.17% | 35.55% | 100.00% |

* Among rare cases with a detected mistake, using
  every split succeeded 93.10% of the time. With
  a quarter of the test budget, detection dropped
  to 21.48%, overall recovery to 20.31%, and
  conditional recovery stayed at 94.55%. Missing
  the first error accounted for most failures.
* Adding one coordinate per error saved 36.56%
  of distinct questions and 56.37% of symbols
  at the rare setting but failed almost everywhere.
  It matched **100.00% of the paid validation
  panels** there. Agreement was misleading.
  At the common setting this method passed,
  saving 28.71% of questions and 55.34% of symbols.
  With the rare triggers, the random and shuffled
  controls used 92.97% and 64.71% more distinct
  queries than all splits because they retried.
* Exactness means every coordinate agrees with
  its teacher continuation on every nonempty
  sequence. The separate audit followed integer
  multiples of jointly reachable teacher and
  learned states until they spanned all future
  updates. The positive control initially lacked
  a suffix containing a complete interaction.
  Including it in **that audit alone** restored
  the known rank. All reference machines and
  direct checks passed. This is a synthetic test
  of information and query cost. It has no timing
  or traced solve claim.

[Figure](../reports/learning-value-20261221/rare-interactions.png).
See `launch/d28cigrid.py`, `launch/d28cirare.py`,
`d28ci.log`, `launch/d28cifix.py`,
`launch/d28cirarefix.py`, `d28cifix.log` and
`d28ci-results.json`. 2026-12-29 Pacific.

## Before using a mistake to test repeated use of the computation

There are two problems. A test panel might never
trigger the behavior. After seeing it once, a learner
might still be wrong about what happens the next
time. Test a general rule for each.

* First, vary the initial panel without looking at
  any answer. Choose the highest order of contiguous
  strings for which exhaustive coverage fits the
  panel and sequence length. Use randomized
  [de Bruijn cycles](https://debruijnsequence.org/db/db/db/home)
  to cover them, restarting with a new cycle if
  room remains. Compare uniform random tests.
  Keep the identical word length, both panel costs,
  teacher distributions and search limits as before.
  Use fresh paired draws starting at 99100.
* Use the first error twice in succession as an
  extra test. Ask the routine directly what happens
  on the joined sequence. Do not give the solver
  any expected rule for combining answers. Compare
  one-coordinate repairs using the original tests,
  a new random word of twice the length, two copies
  of the same shuffle of the failure, or the
  failure followed by new random symbols. In each
  case make the extra query only when an initial
  error exists. Append it to validation and charge
  every question. Include the ordinary all-splits
  repair without any extra test.
* Require a 10-point improvement in detecting rare
  errors with coverage versus uniform at the larger
  allowance. For repeating the failure require
  10 points more exact recovery than every
  length-matched control at the rare setting and
  positive paired lower bounds. Check how often
  a learner fits all the tests yet fails the
  independent span audit. Prefer the one-coordinate
  learner only with no loss in exact recovery and
  at least 10% savings in questions or symbols
  against splitting, on all three populations.
  Report tests and learning together. Do not
  assume the rarity result transfers to a task
  with longer dependencies or that the teacher
  actually adds counts. No dev or locked test.
  Prefix `d28cj`. 2026-12-29 Pacific.

## Asking about the same error twice recovers the missing state

**The first failure can supply the next test.**
For the rare triggers, uniform test panels exposed
a problem in 68.75% of routines. Asking once more
about the failed sequence joined to itself led to
exact recovery on **100.00% of the detected cases**.
The same local repair without that test recovered
just 1.17% overall. Covering all short strings at
the same panel budget raised detection by 31.25
points [25.78, 37.11]. With coverage and repetition,
exact recovery reached 100.00% on these draws.

For example, the first rare teacher counted
occurrences of `3 5 0` and added one. On the
sequence `0 3 5 0 3 7 3 7 7 7 0 0` the answer
was two. After a local repair the learner predicted
two, four and eight when given one, two and three
copies. The true answers were two, three and four.
The doubled input exposed the error. Adding a
fourth coordinate corrected all continuations.

| Full panel, exact recovery | Rare | Intermediate | Common |
|---|---:|---:|---:|
| Uniform tests and all splits | 61.72% | 90.63% | 97.66% |
| Uniform tests and repeat | 68.75% | 100.00% | 100.00% |
| Coverage tests and all splits | 92.97% | 93.36% | 99.61% |
| Coverage and local repair | 0.00% | 34.38% | 100.00% |
| Add a random test of double length | 0.00% | 35.16% | 100.00% |
| Add the failure with a random ending | 2.34% | 42.19% | 100.00% |
| Repeat a shuffle of the failure | 6.25% | 50.39% | 100.00% |
| Repeat the actual failure | 100.00% | 100.00% | 100.00% |

* With coverage the rare-case advantage over
  repeating a shuffle was 93.75 [90.63, 96.48]
  points. Against a random ending it was 97.66
  [95.70, 99.22]. It was 100.00 in every paired
  draw against a fresh random test. Against
  all splits it was 7.03 [3.91, 10.16].
  Repetition saved 22.92%, 24.77% and 27.38%
  of distinct teacher questions against splitting,
  including initial validation and failures.
  Corresponding symbol savings were 40.83%,
  46.48% and 53.48%.
* The full allowance enabled coverage of triples.
  At a quarter allowance only pairs were covered.
  On rare triggers, detection and exact recovery
  with repetition both fell to 30.47%, compared
  with 23.05% on uniform questions. The learner
  passed validation yet failed the independent
  audit on 69.53% of the rare teachers with the
  smaller coverage panel. A repetition policy
  still needs to observe something going wrong.
* These are query counts for a synthetic family
  with a common additive update. The independent
  audit checks all sequences for each sampled
  teacher. Perfect recovery on these draws gives
  no guarantee on a new family. No wall time
  or traced dev claim.

[Figure](../reports/learning-value-20261221/repeat-errors.png).
See `launch/d28cjcover.py`, `launch/d28cjgrid.py`,
`d28cj-results.json` and `d28cj.log`.
2026-12-29 Pacific.

## Before testing whether repetition teaches a different update

A single activation cannot distinguish a counter
from a switch. Does repeating the first failed
test help when more evidence should change the
answer in different ways? Hold out the update
rule as well as the symbols. The learner can
query the black box but has no menu of possible
rules. These are generated interactions and
the public learner gets the same rank limit.

* Use a new alphabet of five symbols. A teacher
  starts at one and updates on every occurrence
  of a secret string, including overlaps. Try
  adding one, doubling, toggling between one and
  two, and staying at two after the first match.
  They all give two on the first occurrence.
  Draw patterns of length three and four, with
  the same pattern and initial panel shared by
  the four updates. Use fresh draws from 100100.
* Choose the coverage order from the alphabet
  and panel budget as before. Hold the full test
  budget and length fixed. Include random panels.
  None of these initial panels is told the
  pattern length. Keep the same local repairs,
  their doubled-failure extension, the failure
  with a random ending, the shuffled repeat
  control and the all-splits learner. Conditional
  on finding a mistake compare exact recovery,
  then separately include every draw in the
  recovery and query bills. Check each learned
  suffix prediction for every input in a separate
  audit. Track the matched pattern prefix in the
  audit and use linear closure within each such
  state. Cross-check with direct substring counts.
* Expect the repeat advantage to disappear where
  the local rule already fits, especially doubling.
  Require no loss on any update and at least
  10 points higher recovery than the local
  repair on both toggling and saturation with
  positive paired 95% lower bounds at length
  three for evidence beyond addition. Compare
  to the matched random endings and shuffles
  before crediting repetition. Quantify what
  breaks beyond the order of coverage. Keep the
  cost criterion against all splits from the
  last study. No timing, dev or locked test.
  Prefix `d28ck`. 2026-12-29 Pacific.

## Repetition also teaches a switch but can create a third match

**Repeating an error distinguished updates that
agree on the first occurrence.** When the trigger
fit in the coverage panel, the learner recovered
every tested switch and saturating rule. Doubling
was already the local learner's answer. On longer
triggers the initial tests often missed the
problem. Even after detection, a repeated input
can fail to identify the update.

| Exact recovery with triple coverage | Add | Double | Toggle | Stay at two |
|---|---:|---:|---:|---:|
| Local repair | 1.56% | 100.00% | 1.56% | 1.56% |
| New random test | 1.56% | 100.00% | 1.56% | 1.56% |
| Failure with random ending | 7.81% | 100.00% | 7.81% | 7.81% |
| Repeat shuffled failure | 17.19% | 100.00% | 17.19% | 17.19% |
| Split failure | 91.41% | 100.00% | 91.41% | 92.97% |
| Repeat actual failure | 100.00% | 100.00% | 100.00% | 100.00% |
| Questions saved vs splitting | 30.12% | 41.28% | 30.12% | 30.15% |
| Symbols saved vs splitting | 44.75% | 54.98% | 44.75% | 44.11% |

* Adding, toggling and saturating each gained
  98.44 points [96.09, 100.00] over local
  repair and 82.81 [75.78, 89.06] over
  shuffled repetition. Uniform tests also
  exposed 100.00% of the length-three cases
  and the repeat policy recovered 100.00%
  on every update. The conclusion here is
  about **what to ask after an error**.
* At length four the same coverage panels
  exposed 55.47% of cases on each update.
  Repetition recovered 100.00% conditional
  on detection and 55.47% overall. The
  remaining 44.53% passed validation falsely.
  It saved 16.85% to 25.96% of questions
  and 28.82% to 40.03% of symbols over
  splitting. Random panels gave 59.38% overall
  recovery for adding and saturation, 58.59%
  for doubling and 57.81% for toggling.
  Conditional recovery for the latter two
  was 98.68% and 98.67%. On random panels
  splitting reached 59.38% for doubling.
  Repetition missed the no-loss criterion
  there.
* For example, a toggle teacher at seed 100140
  watches for `4 2 0 4`. The failing sequence
  begins with `0 4` and ends with `4 2`.
  Joining copies introduces another match at
  the boundary, so both tests should give two.
  The fitted rule gave four for `4 2 0 4 4 2 0 4`,
  where the answer should be one. A doubling
  rule at seed 100123 learned to fire for
  `1 1 1 2` as well as `0 1 1 2`. Shortening
  a failure or varying its context would test
  these other possible mistakes.
* Answers came from direct counts of overlapping
  substrings. The separate audit tracks the
  longest suffix matching a proper pattern
  prefix. Within each such state it checks a
  spanning set of scaled joint teacher and
  learner states against every learned suffix
  prediction. It includes all nonempty sequences
  for each sampled teacher. Paired draws reuse
  patterns across updates. No timing or dev
  conclusions.

[Figure](../reports/learning-value-20261221/second-occurrence.png).
See `launch/d28ckaux.py`, `launch/d28ckgrid.py`,
`d28ck-results.json` and `d28ck.log`.
2026-12-29 Pacific.

## Before asking real programs about a repeated mistake

Does a black-box learner need the large fixed
table of histories and continuations? Use the
[same programs and scoring](#matching-the-length-of-a-failure-was-enough-here)
from stack and Python numbers and text. Include
the other stack orders. Use fresh draws from
101100, 101200 and 101300. The solver can query
the discovered programs. It cannot read their
implementations. Reuse the independent tests at
lengths eight and sixteen on familiar symbols
and at sixteen including unseen symbols.
Require every prefix on all tests for success.
Predicting a response on new symbols uses the
same question planner throughout.

* Compare full and sparse discovery with a retry
  on the original grid discrepancy. Use a cheap
  starting point for incremental discovery. Give
  it just single-symbol histories and suffixes
  including the empty suffix. Keep the same
  rank limit. Include no repair, local repair,
  splitting the error and local repair augmented
  with a repetition, shuffle or random ending
  on the first error. Validate on a fixed
  coverage panel as in the last study. Include
  the starting questions and new-symbol queries
  in the bill. Also allow the small learner to
  start with the first available nonzero answer
  from validation if every singleton is zero.
  Record separately what this changes. Missing
  observations offer no positive evidence.
* Compare held-out recovery and questions with
  each family contributing separately. Report
  false acceptance on the validation panel,
  losses and gains against dense discovery. To
  prefer the active method require no loss of
  successful routines against the validated
  sparse learner and at least 10% savings in
  distinct questions on both stack and text.
  To attribute the effect to repetition require
  at least one percentage point more recovery
  than local repair and the same-length controls
  on two families. Expect greater benefit on
  length-sensitive computations. Test end-to-end
  timing only after a favorable query comparison.
  No dev or locked test. Prefix `d28cm`.
  2026-12-29 Pacific.

## Repetition does not help the programs found by search

**Keep sparse discovery with a retry.** Starting
with single-symbol questions and adding a
coordinate at each failure worked well on stack.
It asked more questions than the existing sparse
learner. Doubling the length of a question could
also exceed the bounded teacher's resources.
The advantage of repeating synthetic mistakes
did not transfer.

| Held-out recovery | Stack | Other stack orders | Python numbers | Python text |
|---|---:|---:|---:|---:|
| Full table | 53.23% | 31.82% | 38.10% | 71.88% |
| Sparse with retry | 53.23% | 31.82% | 38.10% | 71.88% |
| Single-symbol start, no repair | 29.84% | 15.91% | 8.73% | 18.75% |
| Local repair | 53.23% | 31.82% | 35.71% | 69.79% |
| Split the whole failure | 50.81% | 25.00% | 35.71% | 69.79% |
| Repeat, shuffle or add a random ending | 49.19% | 22.73% | 35.71% | 69.79% |
| Repeat without a nonzero start from validation | 44.35% | 22.73% | 26.19% | 58.85% |
| Repeat, change in questions vs retry | +30.79% | +42.94% | −5.52% | +108.35% |
| Repeat, change in symbols vs retry | +30.61% | +42.87% | −8.09% | +41.44% |

* In the incremental learners, validation rejects
  a missing answer. Where a working stack rule
  failed this check after repetition, the
  bounded teacher gave no answer 100.00% of
  the time. Replaying those exact inputs with
  the ordinary interpreter produced an integer
  in 100.00% of cases. This also happened with
  the shuffled and random-ending tests. Before
  applying the admission rule, the fitted
  machines with repetition recovered 53.23%
  and 31.82%, the same as local repair.
  An abstention can rule out useful work if
  the learner has no second way to check.
* Against the full table, repetition lost 4.03
  and 9.09 points of successful stack rules
  with no additions. It lost 2.38 points on
  numbers and 3.13 on text, gaining 1.04 on
  text. Among all trials with repetition,
  the share passing validation then failing
  the independent tests was 0.00% on both
  stack groups, 4.76% on numbers and 7.81%
  on text. Local repair alone gave 1.08%,
  0.00%, 9.52% and 17.19%, respectively.
* The initial coverage panels span pairs on
  numbers and individual symbols on text.
  When all singletons returned zero, a nonzero
  validation answer could initialize the
  learner. This mattered more than repeating
  an error. Validation and extending to new
  symbols count in query costs. Success on
  finite independent tests requires agreement
  at every prefix. It does not imply exact
  equivalence on arbitrary inputs. As the
  query screen failed, no timing trial followed.

[Figure](../reports/learning-value-20261221/repeating-real-errors.png).
See `launch/d28cmgrid.py`, `launch/d28cmaudit.py`,
`d28cm-results.json`, `d28cm-audit.json`,
`d28cm.log` and `d28cmaudit.log`. The launch
terminal disconnected, and the service completed
with a successful time receipt.
2026-12-29 Pacific.
