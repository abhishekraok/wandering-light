# Can a learner update a long answer by comparing short ones?

## Before learning updates from overlaps

**Ask an old program about single items and neighboring
pairs.** Can the learner answer for a whole input
without any more help? A program learned through search
can generate this data even when nobody knows whether
it solved its original problem. Learning to compute its
behavior is a separate objective from passing a new
synthesis task.

Suppose the output for the sequence so far is a list,
the last input is `a` and the next input is `b`.
Compare the old program's answers to `[a]` and `[a,b]`.
Cross out their common prefix. If the first remainder
is a suffix of the running answer, delete it and append
the second remainder. Otherwise this model has failed.
Try the reverse direction too, using the other end
of the output. For a scalar, add the answer for the
pair and subtract the answer for the overlap. For
example, a procedure taking consecutive differences
has an empty answer on a singleton and its answer on
a pair tells us exactly what to append.

The motivation comes from
[local string functions](https://www.jeffreyheinz.net/classes/25S/637/materials/Lambert-Heinz-2023-ACISLF.pdf)
and [learning transducers](https://grfia.dlsi.ua.es/repositori/grfia/pubs/107/transducer%20learning.pdf).
For a function whose output is an opening, one
contribution per neighboring pair and a closing, the
opening depends only on the first item, and the closing
only on the last. The short and long computations end
with the same closing. Both replace it by the same
pair contribution followed by the new closing. Any
extra common prefix that gets crossed out leaves the
edit unchanged. This is a sufficient condition.
A test on finite inputs cannot certify this property.

### What to measure

* Use the ungraded [stack inventory](traced-learning-updates.md)
  from 25k practice. Keep its distinct varying list
  outputs as well as integer outputs. List elements
  can themselves be lists. Use the same coverage
  rule and representatives. Compare to first
  submissions from the [Python chains](traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too).
  As in that study, include intermediate steps from
  submissions. Add every prefix returning lists,
  tuples, strings or bytes. Preserve the type of the
  output. Filter and deduplicate within input domain
  on the same practice panel. Keep partial functions
  in the denominator. No hidden checks or reference
  programs during learning.
* Consider literal concatenation of singleton outputs
  in either order or their sum. Include keeping only
  the first or last as trivial controls. Next learn
  an edit per new symbol, from comparing `[b]` to
  `[b,b]`. Finally allow the previous item to matter
  by comparing `[a]` with `[a,b]`. Pick the first
  rule passing its training checks, simplest first.
  Fit without inspecting the instructor's code. Check
  every transition on a small alphabet and train on
  streams over that alphabet. Freeze before evaluation.
  Unsupported results or a failed suffix test reject
  a rule. Separate the value of the larger table and
  of allowing changes at the other end.
* Evaluate on fresh streams on the small alphabet,
  then extend the tables with the **same frozen rule**
  using short queries on a wider alphabet. Include
  all integers from −50 to 50 or the printable
  characters from the earlier evaluation. Make these
  tables before seeing test answers. Check ordinary
  streams of length 16, constant and alternating
  streams of length 32, including every prefix.
  Require full agreement. Count any missing teacher
  answer as failure. Score every procedure, also
  show confirmation among proposals. Record queries
  for table construction separately. Count a distinct
  input only once per teacher. A short table may
  answer the shortest prefixes directly.
* Expect the changes to matter most on sequences.
  Require at least five points beyond direct singleton
  controls on stack list outputs and on one Python
  sequence group after extension, including the
  patterned inputs. Look for at least two points
  beyond using only the new symbol to justify the
  full table. Estimate the cost of the additional
  queries. Only consider adoption after measuring a
  live workload including discovery. No dev or test.

Prefix `wxs` in `checkpoints/learning-value-20261221/`
in the main checkout. 2026-12-27 Pacific.

## Most stack list answers that could be updated needed only singletons

**Neighboring pairs helped on text. They were rarely
needed elsewhere.** Comparing the output on a new
symbol with the output on two copies already captured
every extra confirmed scalar update. That also
accounted for the entire gain on stack lists. Keep
the small table for this workload.

| Original input and output | Direct | Also repeated symbol | All, end edits only | All, either end | Confirmed among final proposals |
|---|---:|---:|---:|---:|---:|
| Stack to list | 41.67% | 44.23% | 39.74% | 44.23% | 97.18% |
| Python numbers to sequence | 4.29% | 7.14% | 2.86% | 8.57% | 100.00% |
| Python text to sequence | 33.33% | 37.59% | 31.91% | 41.84% | 100.00% |
| Stack to integer | 22.58% | 31.45% | 31.45% | 31.45% | 100.00% |
| Python numbers to integer | 6.35% | 17.46% | 17.46% | 17.46% | 100.00% |
| Python text to integer | 21.88% | 39.06% | 39.06% | 39.06% | 100.00% |

* Direct includes first or last alone and concatenation
  in either order, or addition. The end-only comparison
  excludes prepending even in the direct control.
  Every recovery passed **every prefix** in all four
  panels. The lost stack list answers were unavailable
  on patterned sequences at length 32. No disagreement
  on ordinary streams at either alphabet size. Across
  all stack list routines, 26.92% of the teachers had
  unavailable answers on some tests.
* Examples in Python include dropping the first item
  with the repeated-symbol rule, and dropping the
  first item of a reversed list with the pair rule.
  In the latter, prepend the previous input when the
  next one arrives. The text rule for title case
  depends on what preceded the new character.
* The table training panel covered all pairs as well
  as every prefix of practice streams over a small
  alphabet. This is **separate** from identifying
  the eligible procedures. Extending only selected
  tables to the full alphabet raised the question
  cost on sequence outputs by the following amounts.
  The reference bill is distinct test inputs, once
  per original procedure. These are question counts
  expressed as percentages, with no time claim.

| Sequence outputs | Small training panel | Extension without pairs | Extension with pairs |
|---|---:|---:|---:|
| Stack | 10.33% | 0.76% | 1.95% |
| Python numbers | 10.41% | 0.16% | 2.82% |
| Python text | 10.61% | 0.64% | 7.77% |

Stack eligibility and all scalar Python identities
matched the earlier inventories. The Python sequence
comparison treats the outer result type as fixed per
chain and preserves nested item types. See
`launch/wxsbase.py`, `launch/wxs.py`,
`launch/wxscheck.py`, `wxs-frozen.json`,
`wxs-results.json`, `wxs-freeze.log` and
`wxs-validate.log`. 2026-12-27 Pacific.

### Before learning how to extend a table

The number of pairs grows quadratically with the
alphabet. Does the learner actually have to ask
about all of them? Suppose appending a letter
to a word depends on whether the previous symbol
was a letter. The learner could discover **classes
of prior inputs** by comparing what changes when
the next symbol changes.

* For the pair rules selected above, arrange the
  old observations with the previous symbol as row
  and the new one as column. Choose an anchor column.
  Replace each row by its list of edits from the
  anchor answer, reversing sequence outputs for
  front edits. Group identical rows. Use greedily
  chosen additional columns to distinguish every
  pair of classes. Identify a new row by asking
  only the anchor and those columns. Ask about a
  new column for one representative of each class.
  Apply the representative's edits to the new row's
  own anchor. Reject unknown classes or impossible
  edits. Compare to grouping raw answers, and to
  using only one class with edits.
* Evaluate every unseen pair prediction as well as
  all earlier checks with a new seed. Keep the model
  frozen before auditing any unrequested cell.
  Use the original first anchor and two other choices.
  Require 100% agreement on complete extensions and
  at least 75% fewer new queries on the expensive
  rules, charging singles too. Only the pair learners
  need this method. Show the diluted savings including
  earlier eligibility costs where available. No speed
  or representativeness claim for this selected set.
* If it works, test on a more diverse population
  without selecting for pair dependence. Try a table
  of arbitrary input chunks, including scalar answers
  from the [earlier rectangles](traced-learning-analogies.md).
  Seek generalization beyond a single common edit.
  The method needs enough examples to reveal the
  possible classes. Small subsets can miss one.

Prefix `wxt`. 2026-12-27 Pacific.

## Grouping by changes reproduces the learned text rules cheaply

**Asking 4.93% of the new questions sufficed for
the same fully confirmed procedures.** Every completed
table matched all entries. The learner refused the
stack extension on which the original later failed
to return some long answers. It also lost the usable
short answers from that table. This was a deliberately
narrow test, restricted to the procedures that needed
neighboring pairs.

| How to identify rows | New question bill | Completed table | Every cell exact, including refusals as failures | Full sequence checks |
|---|---:|---:|---:|---:|
| Query all extensions | 100.00% | 100.00% | 100.00% | 87.50% |
| Match raw rows | 13.18% | 0.00% | 0.00% | 0.00% |
| Assume one edit per column | 2.71% | 62.50% | 50.00% | 50.00% |
| Learn classes of edits | 4.93% | 87.50% | 87.50% | 87.50% |

![How the title-case learner completed rows](../reports/learning-value-20261221/learning-the-change.png)

For example, title case needed two classes. Starting
from the output for each row with an anchor column,
compare the changes when the column varies. Prior
characters that produce different initial outputs
can nevertheless share the **same changes**. The
learner asks one additional distinguishing question
about a new row and pays to fill each new column
only on a representative of each class. Title case
cost 4.59% of the full extension. The choice of
anchor made no difference to aggregate recovery
or query cost here.

| Saving on distinct teacher questions | Stack | Python numbers | Python text |
|---|---:|---:|---:|
| Pair rule extensions only | 86.09% | 97.39% | 96.33% |
| Include learning all sequence rules | 8.33% | 19.57% | 37.36% |
| Include screening and all scalar rules too | 2.78% | 4.12% | 16.66% |

The last row includes the input panel for every
original program considered, including discarded
candidates, reusing each distinct input within a
teacher. All costs here exclude the original synthesis
of the programs. The experiment also asked the
unrequested questions to audit the decisions.
No timing claim.

See `launch/wxtbase.py`, `launch/wxt.py`,
`launch/wxtcheck.py`, `launch/wxtbill.py`,
`wxt-frozen.json`, `wxt-results.json`,
`wxt-bills.json` and `wxt-account.log`.
2026-12-27 Pacific.

### Before filling tables of arbitrary computations

Replace adjacent items with entire lists or
independent function arguments. Can a learner
save work on an unfamiliar function by first
learning the **relationships between its answers**?

* Use every earlier stack and Python sequence and
  scalar procedure above, with a chunk on each
  axis. Separately take the multidimensional
  integer-output stack programs of the
  [analogy experiment](traced-learning-analogies.md#all-the-confirmed-rules-are-the-same)
  with the first argument on one axis and the
  remaining arguments on the other.
* Give every teacher a grid with a core, a
  calibration region and a wider deployment around
  it. Use 8 then 12 then 36 distinct choices per
  axis. The initial 12 use the earlier small
  alphabet and lengths up to six. The rest use
  the broad alphabet and lengths up to 16. Enumerate
  independent choices on the two axes with fixed
  seeds and charge the full initial square.
  No old programs inspected by the learner.
* Fit the core, require exact predictions throughout
  the calibration square and keep that rule. Use
  classes of edits. For sequences test changes at
  either end. Order qualifying rules by estimated
  number of queries, preferring changes at the end
  on a tie. Compare to one common change or raw
  row identity. Require actual predictions on
  calibration and deployment. Reject incomplete
  tables. Round off a rejected job by computing
  every cell directly. A wrong accepted table counts
  as a failure, including missing teacher answers.
  Audit every request independently after decisions.
* Measure exact recovery over **all** teachers,
  confirmation among completed predictions, and
  distinct question savings across both successful
  and failed jobs. Include calibration, missing
  classes and fallback. Report by domain. Expect
  strong savings but weak extra coverage for
  multiple classes. Look for at least 95% confirmation
  with at least 15% fewer questions in both machines,
  and three extra points of recovery over the single
  edit to credit the classes. Before measuring time,
  address any clear problem with false acceptances.

Prefix `wxu`. 2026-12-27 Pacific.

## A reliable edit on small inputs can fail after the inputs change

**Check on the new inputs.** Learning classes saved
33.66% of questions on stack programs and 38.87%
on Python chains. Only 94.27% and 90.91% of the
accepted tables were fully correct. Neither cleared
the 95% requirement. Using a single edit was safer,
with 98.08% and 96.72% confirmed. It left a noticeable
gap in recovery on Python.

| Inputs | Raw rows | One change per column | Learned changes | Confirmed among accepted, learned | Questions saved, learned |
|---|---:|---:|---:|---:|---:|
| Stack list chunks | 1.43% | 38.57% | 40.00% | 91.80% | 36.97% |
| Separate stack arguments | 0.68% | 32.88% | 34.93% | 97.14% | 30.48% |
| Python numeric chunks | 7.65% | 15.31% | 25.51% | 86.21% | 24.30% |
| Python text chunks | 17.56% | 42.93% | 58.54% | 93.02% | 52.80% |

The first three columns require predicting part of
the table, then passing every cell, over **all**
procedures. Returning to direct execution avoids
a bad answer but earns no recovery credit. The
question bills include fallback, all initial cells
and any mistakes. Every input tuple is charged once
per procedure. Screening the historical inventory
and auditing predictions are separate costs.

* Among accepted tables with errors on the stack,
  61.54% had missing teacher answers. All the Python
  errors involved wrong values. Some have very few
  witnesses. The palindrome tests on text missed
  on just 0.08% of their cells.
* A first audit stopped when writing two different
  fields under the same name. Preserved its log.
  The corrected audit reproduced the frozen decisions
  and requested inputs from their recipes, then
  independently executed complete tables. See
  `launch/wxu.py`, `launch/wxucheck.py`,
  `launch/wxuverify.py`, `wxu-frozen.json`,
  `wxu-results.json`, `wxu-validate.log` and
  `wxu-replay.log`. 2026-12-27 Pacific.

### Before challenging a completed table

Can the learner afford to **try to refute its own
predictions on the new inputs**? An entire grid
of repeated answers is weak evidence of a constant
function. These procedures showed variation when
included. Also, most invalid predictions in the
earlier test had many witnesses.

* Keep the learner unchanged. Primary is learned
  changes, reject a constant predicted grid, then
  test two disjoint random permutations of new
  columns against the new rows. A permutation
  assigns every new row one new column and checks
  every new column once. Fall back to direct
  execution on any failure. Include costs to
  identify classes and validate all predictions.
  Compare to the single-change rule under the
  same checks.
* Also try no checks with and without the constant
  rule, permutation checks alone, equally many
  uniformly sampled new cells, and several new
  columns on every new row. For the last, also
  sample a new row across all new columns, keeping
  the overall check budget fixed. Test agreement
  of two independent models, one grouping rows
  and one grouping columns, charging their union
  of actual queries. Predictions must agree
  everywhere. Give none of those checks access
  to the audit.
* Three fresh independent grid seeds on every
  earlier teacher with the same width and length
  rules. Freeze before audit. Keep the two machines
  separate. Require at least 99% exact tables among
  acceptances in aggregate per machine, at least
  98% in each draw and at least 15% fewer questions
  than direct to proceed to a timing test. Prefer
  one change if the advantage from multiple classes
  falls below three points of confirmed recovery.
  Report the cost of stronger checks and why a
  rule rejects. No universal correctness claim.

Prefix `wxv`. 2026-12-27 Pacific.

## Testing predictions on new rows and columns catches most errors

**One shared change plus checks passed on both
machines.** With several classes the primary rule
passed on stack programs but missed on Python.
Checking the transposed prediction too did not
resolve rare interactions. Before timing the richer
learner, try a rule for which changes to trust.

| Machine | Check with learned classes | Every table cell exact over all teachers | Confirmed among accepted | Questions saved |
|---|---|---:|---:|---:|
| Stack | None | 38.05% | 96.03% | 33.57% |
| Stack | Variation and permutations | 38.05% | 100.00% | 30.88% |
| Stack | Variation and uniform | 38.05% | 100.00% | 30.88% |
| Stack | Variation and crossing lines | 38.05% | 98.49% | 31.34% |
| Stack | Transpose agrees | 37.18% | 98.00% | 32.19% |
| Python | None | 41.90% | 93.85% | 37.30% |
| Python | Permutations | 41.90% | 98.44% | 34.13% |
| Python | Variation and permutations | 40.48% | 98.38% | 32.97% |
| Python | Variation and uniform | 40.48% | 98.38% | 32.98% |
| Python | Variation and crossing lines | 40.48% | 97.40% | 33.30% |
| Python | Transpose agrees | 39.32% | 96.93% | 34.08% |

* Variation and permutations is primary. One shared
  change with these checks recovered 35.55% on stack
  and 27.60% on Python with 100.00% confirmation in
  every draw. It saved 28.96% and 22.49% of questions.
  The multiple-class advantage in recovery was 2.50
  and 12.88 points. The primary confirmation rates
  on Python were 98.80%, 99.40% and 96.89% by draw.
  The missed changes were on case tests in text. All
  were wrong values, none unavailable. The checks
  share positions across teachers within a draw.
* Failing the calibration square accounted for 42.31%
  of stack decisions and 45.89% of Python decisions.
  An unrecognized class cost another 1.81% and 8.56%.
  Actual challenges caused fallback on 1.57% and 2.08%
  respectively. Measured over all teachers. Returning
  to the original program can still give no answer.
  At least one reference value was missing on 26.81%
  of the stack grids and 0.25% of Python grids.
* The audited unit is an entire procedure on one
  grid. All cells of accepted predictions have to
  agree. These are distinct-query estimates, charging
  fallback in full. The audit shared identical calls
  across alternatives while recording the separate
  questions required. Time each alternative on its
  own with a fresh memo.

See `launch/wxv.py`, `launch/wxvcheck.py`,
`wxv-frozen.json`, `wxv-results.json`,
`wxv-freeze.log` and `wxv-validate.log`.
2026-12-27 Pacific.

### Before requiring evidence that a change can produce a new value

A learned class can look useful when it simply
copies one of two old values. Rare exceptions
can be hard to detect this way. Restrict the
extra classes. Keep the same variation rule and
permutation checks throughout.

* **Primary**. If the table uses multiple classes,
  require that at least one predicted value is
  absent from all the answers already observed
  when building it, before the challenges. Keep
  single-class fits. Also test requiring more
  distinct predicted values than classes. No extra
  teaching calls. Compare to always assuming a single
  class, to unrestricted classes and to refusing
  constant predictions alone.
* Keep the population and grid structure. Test
  on three fresh draws and use independent challenge
  schedules by procedure. Same 99% aggregate and
  98% worst draw confirmation, at least 15% fewer
  questions per machine. Prefer one change unless
  the primary adds three points to strict recovery
  on a machine while meeting the other criteria.
  The single-change learner has already earned a
  timing test. Check its replication too.

Prefix `wxw`. 2026-12-27 Pacific.

## Requiring novel answers reduces the Python advantage

**Time the simple rule on both and add novel
changes on Python.** The primary restriction met
the confirmation bar on both machines. Its extra
recovery over a single change was 2.33 points on
stack and 4.74 on Python. Neither method was exact.
They made the **same** remaining mistakes.

| Machine | Change policy, with checks | Recovered | Confirmed among accepted | Worst draw confirmation | Questions saved |
|---|---|---:|---:|---:|---:|
| Stack | Single | 35.72% | 99.84% | 99.51% | 29.15% |
| Stack | Learned classes | 38.34% | 99.85% | 99.53% | 31.16% |
| Stack | Require novel output | 38.05% | 99.85% | 99.53% | 30.94% |
| Stack | More values than classes | 38.05% | 99.85% | 99.53% | 30.94% |
| Python | Single | 28.26% | 99.42% | 98.29% | 23.16% |
| Python | Learned classes | 40.40% | 98.78% | 98.14% | 32.83% |
| Python | Require novel output | 33.00% | 99.50% | 98.54% | 26.84% |
| Python | More values than classes | 33.42% | 99.26% | 98.57% | 27.22% |

Every remaining error for the primary and simple
rules was a disagreement on a defined value. On
Python the error occurred in tests of whether the
input contained a space. The wrong outputs only
affected 0.54% of cells on each faulty Python grid
and 0.46% on the faulty stack grid. It is easy for
a few random questions to miss the intersection
of two rare conditions. Timing a new draw cannot
establish correctness in general. Seek a check
that targets these interactions.

See `launch/wxw.py`, `launch/wxwcheck.py`,
`wxw-frozen.json`, `wxw-results.json`,
`wxw-freeze.log` and `wxw-validate.log`.
2026-12-27 Pacific.

### Before paying for table completion

The question count neglects the cost of computing
edits, detecting new classes and managing a program's
execution. Can a learner **produce all the actual
answers sooner**? Use the single-change rule first.
It needs just one common edit for each column, so
it has a particularly simple implementation. Compare
to the multiple-class novelty rule where it passes
the previous test.

* Use the same programs, grid sizes, order of choices
  and independent permutation checks as the latest
  confirmation test. Use three new draws. Execute
  each arm on its own in a fresh process, reversing
  the order on the middle draw. Give each a cold
  memo within a procedure. Charge the initial grid,
  identifying the rule, challenges and full fallback
  when needed. In fallback keep all true calls already
  made. No unqueried answer can enter the prediction.
* The job starts with the historical inventory and
  requests a **materialized** answer for every cell
  in every table. Include startup, input construction
  and all learning. Time through returning the answers
  in memory, with evidence serialization and independent
  audit afterwards. Give direct execution the same
  deduplication by actual inputs with one batch per
  procedure. Use the ordinary Python typed executor
  and the native stack probe. Use the original output
  types for Python, without forcing the direct baseline
  to encode every token. A stack list can be returned
  as its tuple of immutable items. All answers are
  read-only. Keep unavailable results in place.
  Check both contents and types.
* Compare total CPU and monotonic elapsed separately
  on stack and Python. Check the paid inputs,
  decisions and answers against the reference learner
  and direct execution. Require **every answer** to
  agree with direct execution, including missing
  values. A missed prediction is a failure even if
  the aggregate quality was high earlier. Require
  median savings of at least 5% on each clock with
  lower costs in every draw to recommend the method
  on that machine. If the first draw finds a
  disagreement or both clocks rise by more than 20%,
  stop the corresponding timing comparison to
  diagnose it. Keep the reference audit. Timings
  can depend on serialization and the executor.
  Measure the cost of that interface before inferring
  a more general speed advantage.

Prefix `wxx`. 2026-12-27 Pacific.

## Predicting values pays with independent stack calls

**Saved 32.67% CPU and 32.53% elapsed on the stack
machine. Direct execution was faster on Python.**
All materialized outputs agreed with direct execution,
including unavailable results. This is a timing result
for fresh draws and the specific execution interface.
The [earlier errors](#requiring-novel-answers-reduces-the-python-advantage)
still rule out unconditional substitution.

| Machine and method | CPU seconds | Elapsed seconds | Fewer questions | CPU vs direct | Elapsed vs direct |
|---|---:|---:|---:|---:|---:|
| Stack direct | 20.02 | 20.58 | — | — | — |
| Stack single change | 13.48 | 13.88 | 29.20% | −32.67% | −32.53% |
| Python direct | 0.93 | 0.96 | — | — | — |
| Python single change | 1.14 | 1.17 | 23.37% | +22.71% | +22.73% |
| Python learned classes with novelty | 1.41 | 1.44 | 27.24% | +51.11% | +51.10% |

* The stack medians include module imports, program loading
  and input preparation. Clocks start at entry to
  the Python script, after interpreter startup. Individual CPU savings ranged from
  32.67% to 33.45%, elapsed from 32.53% to 33.33%.
  Median peak memory through materialization fell
  26.50%. Python stopped at the registered slowdown
  limit after the first comparison for both methods.
  Completing an entire batch in the typed executor
  costs very little relative to managing that grid.
* Each program received its own invocation and could
  reuse exact inputs. Evidence hashing, serialization
  and replay followed the measured job. The audit
  independently rebuilt each proposal on typed
  observations. Selection, distinct input bills and
  ordered answer digests matched for every table.
  All timings refer to the preparation and delivery
  of these answers, separate from discovering the
  historical programs.

See `launch/wxxjob.py`, `launch/wxxgrid.py`,
`launch/wxxcheck.py`, `wxx-timed.json`,
`wxx-verified.json`, `wxx-verify.log` and
`paying-for-table-completion.log`. 2026-12-27 Pacific.

### Before sharing the calls across teachers

Some of the gain could come from repeatedly
encoding the same inputs. Within a workload, every
stack teacher with the same signature gets the
same inputs. Can a direct evaluator simply evaluate
them together? Are the question savings still useful
after exploiting this?

* Reuse the earlier native batch executor,
  `launch/lmpbatch.py`. Pack queries once per group
  of programs taking the same inputs. Compare direct
  execution of the whole grid and the simple learned
  change. Share paid work across the initial batches,
  put rejections with the same outstanding calls
  together and still challenge each learned procedure
  independently. Reuse genuine results, including on
  fallback. Charge all stages. No changes to any
  request, program, decision or answer allowed.
* On the same grids as the previous timed test,
  include a separate baseline using the same batch
  API but evaluating one teacher at a time with
  input objects reused. Distinguish savings from
  sharing objects, encoding and native execution,
  to the extent the backends permit. A different
  encoder can change costs on its own. Use fresh
  processes with warmed native code, rotate the
  order, compare first to the direct batched method.
  Reconcile all bills and outputs with the earlier
  audit. Same thresholds, lower both clocks in
  every draw and at least 5% saved at the median.
  Expect the advantage over direct to shrink.
* Keep this a timing sensitivity test on fixed
  workloads, with **no** general guarantee that
  unobserved cells will be correct. If the timing
  advantage holds, seek targeted tests for the
  rare errors on new grids before offering a
  runnable learner.

Prefix `wxy`. 2026-12-27 Pacific.

### Before testing rare intersections

In the space-check error above a scalar procedure
behaved as though the two independent effects
could be added. If either side contains a space
the value is one. Only an input with spaces **on
both sides** distinguishes addition from the real
behavior. Can we learn where such cases might be
without knowing the meaning of the procedure?

* Use only the paid observations and the predicted
  table. Group new rows by their predicted answers
  and likewise for columns. Prefer a test at the
  intersection of **infrequent row and column
  patterns**. Keep the first random permutation of
  new positions. For the second sweep, independently
  shuffle ties on each axis and then pair the rarest
  row with the rarest column, and so on. Use the
  same number of distinct cells as before, replacing
  duplicate cells by random unused ones.
* Compare the old two random permutations, a second
  sweep favoring rarely predicted **values**, and
  covering rare pairs of row and column patterns
  first, one cell per pair. Also test the union
  of the old questions and one sweep for rare pairs
  at extra cost. Primary is the matched-budget
  sorted sweep. Include the constant restriction.
  Test one shared change and the multiple-class rule
  requiring novel answers, the timing finalists.
* Run on fresh draws in two regimes. Ordinary as
  before and a stress condition with less variety
  among initial observations and more shared items
  across axes. For stress use at most three items per
  initial chunk. Include some reversed copies from
  the left side on the right for chunk inputs.
  Keep the original ranges of values, strictly
  distinct entries per axis and the same grid
  dimensions. Three independent grids per regime.
  Freeze decisions before auditing. On the earlier
  mistaken grids separately, check which tests
  could have caught the errors. No tuning there.
* Require at least half the old false acceptances
  caught on fresh grids with no new misses to credit
  targeted checks. Show the pooled numbers by machine
  and regime. Require at least 99% confirmation and
  15% fewer questions on both machines. A single
  wrong value stops any claim of preserving results.
  This is about the reliability of empirical prediction
  with known errors. No deployment on the locked test.

Prefix `wxz`. 2026-12-27 Pacific.

## The learned change saves more time after sharing the inputs

**Sharing inputs and execution is the larger gain.**
A grouped direct run saved 72.71% CPU and 72.81%
elapsed compared with the [independent calls](#predicting-values-pays-with-independent-stack-calls).
Learning one common change per column then saved
**another 17.01% CPU and 16.82% elapsed** while
returning every answer identically in these runs.
The earlier reliability caveat still applies.

![Cost of producing every answer in a grid](../reports/learning-value-20261221/paying-for-a-table.png)

| Method for stack programs | CPU seconds | Elapsed seconds | Peak MiB |
|---|---:|---:|---:|
| Earlier direct probe | 20.02 | 20.58 | 198.83 |
| Share input objects, evaluate separately | 11.17 | 11.53 | 192.52 |
| Also batch programs | 5.46 | 5.59 | 230.84 |
| Batch and predict | 4.53 | 4.65 | 212.99 |

* The batch API with shared input objects saved
  44.19% CPU and 43.97% elapsed even when evaluating
  one program at a time. That comparison changes
  both the interface and preparation of values.
  Grouping by input signature shares the encoding
  and native execution setup too. The experiment
  does not isolate each contribution separately.
* Held inputs, decisions, number of distinct
  requests paid per program, and every ordered
  answer digest matched the independent audit
  for the corresponding strategy. CPU savings from
  prediction ranged from 16.75% to 19.49%, elapsed
  from 16.75% to 19.45%. Checks specific to each
  learner can break a large batch into smaller jobs.
  Each failed learner used direct calls for only
  its remaining inputs. This result concerns a grid
  of requests to programs that have already been
  discovered, separate from solving a new PBE task.

See `launch/wxybank.py`, `launch/wxyjob.py`,
`launch/wxygrid.py`, `wxy-results.json` and
`sharing-table-inputs.log`. 2026-12-27 Pacific.

## Rare intersections catch some errors but miss others

**Keep both random permutations.** Replacing the
second one by pairing infrequent patterns caught
40.00% of the single-change learner's false
acceptances in Python, short of the 50% target.
It also introduced errors on stack. The more complex
learner caught all the earlier Python errors in
the new comparison, but also lost perfect confirmation
on stack. All mistakes were wrong values on defined
inputs. No policy here warrants a correctness guarantee.

| Check, single change | Stack confirmation | Stack questions saved | Python confirmation | Python questions saved |
|---|---:|---:|---:|---:|
| Two random permutations | 100.00% | 29.06% | 99.27% | 23.34% |
| Second favors rare rows and columns | 99.92% | 29.08% | 99.56% | 23.27% |
| Second favors rare outputs | 100.00% | 29.06% | 99.42% | 23.30% |
| Second covers rare pairs of patterns | 100.00% | 29.06% | 99.42% | 23.30% |
| Add rare pairs to both permutations | 100.00% | 28.40% | 99.56% | 22.74% |

* All checks recovered 35.66% of all stack tables
  and 28.43% of Python tables with one shared change.
  In the ordinary condition the primary check confirmed
  99.84% on stack and 99.42% on Python. With shorter
  initial lists and reversed chunks across axes
  the rates were 100.00% and 99.71%. Among the richer
  novel-change proposals it confirmed 99.85% on stack
  and 100.00% on Python across the two conditions,
  against 100.00% and 99.88% respectively for the
  original questions.
* Replaying just the earlier mistakes, targeting
  infrequent patterns would have caught the Python
  space tests but still missed the stack error.
  This is separate from the new grids above.
* The waiting shell stopped during the audit.
  The capped service continued independently and
  finished every draw and all replays. See
  `launch/wxz.py`, `launch/wxzcheck.py`,
  `wxz-frozen.json`, `wxz-results.json`,
  `wxz-freeze.log`, `wxz-validate.log`
  and `uncommon-interactions.log`.
  2026-12-27 Pacific.

### Can the initial square disappear?

For a scalar procedure with separate effects of
the two inputs one can fill the entire grid from
the first row and column. For a sequence answer
one can **try** the same thing with edits at either
end. The earlier learner still used an initial
square to decide whether to try. Remove it. The
work to ask about the first row, first column and
a fixed number of diagonals grows with the sides
of the grid. The delivered table still has to
contain every cell.

* Compare **one change with no training square**
  to the checked single-change rule with the
  calibration square. Apply both to the same fresh
  inputs. For each direction, take the change from
  the top left answer to every answer in the first
  row. Apply it to each answer in the first column.
  Keep only varying predictions with complete
  answers, including the axes. If two directions
  fit the checks but disagree anywhere, decline.
  Always use true calls for remaining inputs on
  rejection. No unbilled teacher calls.
* Challenge all the other rows and columns in
  two random matchings as before. Also try a
  **third** matching, pairing infrequent observed
  answers on each axis. Break ties with independent
  shuffles. Refuse if the prediction contradicts
  any paid answer, including another position with
  the same underlying input. Primary is three
  matchings. Compare with an additional random
  matching instead. The extra sweep can repeat
  a previous observation. Charge distinct requests.
* On three new ordinary and three new stress grids
  report complete table agreement for each machine,
  confirmed recoveries, and distinct queries saved.
  Compare with the previous one-change rule with
  the training square and two random matchings.
  Use the same challenge seeding convention for
  each teacher. Require 99% confirmed among
  acceptances on each machine in each regime and
  an extra two points of overall savings at no
  more than a point lost in confirmed recovery.
  Previously seen mistakes are motivation. This
  comparison uses new inputs. No exact substitution
  claim or default use in any solver.

Prefix `wya`. 2026-12-27 Pacific.

## Learning from the axes misses both targets

**The initial square changed no confirmed recoveries.**
The smaller learner with the extra rare matching and
the previous learner recovered exactly the same tables
in this comparison. Going from the old rule to the
primary one saved 26.67% → 28.27% of all distinct
calls including fallback, short of the extra two
points required. The Python stress grids also missed
the 99% reliability target.

| Inputs and executor | Confirmed tables among all requests | Confirmed among accepted, previous → new | Distinct questions saved, previous → new |
|---|---:|---:|---:|
| Ordinary stack | 35.61% | 100.00% → 100.00% | 29.01% → 30.82% |
| Stress stack | 35.55% | 100.00% → 100.00% | 28.96% → 30.78% |
| Ordinary Python | 28.43% | 99.42% → 100.00% | 23.30% → 24.61% |
| Stress Python | 28.10% | 97.69% → 98.54% | 23.44% → 24.68% |

The residual errors with the rare matching were
incorrect values on text procedures in the same
stress draw. One favorable draw can easily hide
them. The same learner with two random sweeps only
saved 29.19% but had 97.69% precision on Python
stress and 99.84% on stack stress. A third random
sweep saved 28.33%, reaching 97.97% and 100.00%.
Keep the learner experimental. This measures
questions on fixed training procedures, with no
claim about elapsed time or synthesis accuracy.

Reproduce from the [evidence index](../docs/GUIDE.md#resume-the-traced-learning-experiments).
`launch/wya.py` froze choices and table digests in
`wya-frozen.json`. `launch/wyacheck.py` replayed the
choices, verified the digests and checked every cell
in `wya-results.json`. 2026-12-27 Pacific.
