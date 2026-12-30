# Can a learner discover the contents of an unknown function?

[Recognizing anonymous calls](traced-learning-from-call-counts.md)
assumed that each mystery function was
already in the candidate set. Now give the
instructor functions it invented through
search. Their implementations are missing
from the student's language. Can a learner
discover how to implement them from the
ordinary work they do for other programs?

## Before counting work at two levels

Consider a profiler that can count both
library calls and the operations they
invoke. The lower counter gives **totals**
over a batch. It cannot say which program,
let alone which function, used an operation.
Each call to a given function does a fixed
amount of each kind of work. That assumption
is plausible for a straight-line expression
at the level of primitive calls. It need not
hold for instruction counts inside a loop.

For example, one batch reports two calls
to A and one to B. Another reports one to
A and two to B. Each batch counts three
additions, and only the second counts two
reversals where the first counted one.
These totals require A to add once and B
to add and reverse once each. They leave
open which order B used and what it read.

* Use the [verified practice and learned
  libraries](traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation)
  separately outside each training source
  fold. Reproduce the instructor, compress
  the paths and count the calls. Omit input
  copies. Inside an invention count its
  primitive operations, with a reused
  argument computed by the caller only
  once. At the upper level give every name
  a stable opaque ID. At the lower level
  identify primitive names. Neither channel
  gives values, order, wiring, signatures,
  definitions or an indication of which
  names are inventions.
* Remove all programs with just one call
  after compression. Aggregate both sets of
  counters over batches of eight programs.
  Keep the last partial batch. Compare
  individual programs, batches of 32 and
  one grand total. Also test keeping simple
  programs. Shuffle with 894205, 894206 and
  894207. Measure the effect of observing
  just one kind of work by counting all
  primitive calls together.
* Infer the nonnegative integer count for
  each operation and function. Compare
  direct division where a batch isolates a
  function, repeated subtraction when a
  function becomes known, and propagating
  lower and upper bounds in every sum.
  A single function can be settled even
  when the rest remain unknown. Check
  against enumeration on small systems.
  Verify after freezing that every bound
  contains the true count. Count names
  absent from the data as unresolved.
* Seek exact contents for 75% of the
  inventions, covering 85% of the calls to
  inventions in the instructor's correct
  100k solutions on excluded sources.
  Seek ten points over repeated subtraction
  in this last measure. If coverage holds,
  test constructing executable functions
  using only the possible ingredients, call
  interfaces and the visible answers to
  whole programs. The instructor gets
  charged for finding its own solutions.
  This stage measures identifiability alone.
  No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`
in the main checkout, prefix `d28kg`.
2026-12-29 Pacific.

## Totals can identify the ingredients of an invention

![Learning from batched counters](../reports/learning-value-20261221/learning-ingredients-from-totals.png)

**Bounds alone identified 49.07% of the
inventions, covering 63.69% of their later
calls.** This missed both coverage targets
with the counters batched in eights. Direct
division and repeated subtraction both gave
0.00% on these calls. Counting each program
separately raised coverage to 85.86%, every
later call to an invention that had appeared
in these lessons. The learner read no
examples or solutions.

* Each batch gives an upper bound on how
  often each named primitive occurs in a
  function. In particular, an absent primitive
  cannot occur at all. If the total exceeds
  what all the other functions could use,
  the difference raises a lower bound. Repeat
  until nothing changes.
* Removing programs that made a single
  library call left only 78.47% of inventions
  represented. With those programs included,
  the batched comparison reached 92.48% of
  all inventions and **99.58% of later calls**
  against 99.75% from individual programs.
  This condition also supplies more batches.
  With larger groups of 32 both comparisons
  fell to 0.00% on these calls.
* Keeping only the sum across primitive
  kinds identified even the **size** of an
  invention for 0.00% of later calls in
  batches of eight. The separate counters
  carry useful information beyond cost.
  Across shuffles without simple programs,
  coverage varied from 59.49% to 65.86%.
* Later calls are from correct solutions
  by the original instructor on excluded
  training sources. These are ingredient
  counts, with order and argument use still
  unknown. Rebuilt instructor fits, checked
  bounds by small exhaustive tests and
  verified every true count after freezing.
  Registration `ebaa6c60`. See
  `d28kg-results.json`, `launch/d28kgteach.py`,
  `launch/d28kgfit.py`, `launch/d28kglearn.py`,
  `launch/d28kgscore.py`, `d28kg.log`,
  `d28kglearn.log` and `d28kgscore.log` in
  the same directory. 2026-12-29 Pacific.

## Before reasoning about several counters together

The simple bounds treated every primitive
independently. But a call must do something.
Every function in this experiment contains
at least one operation. This links the
counters for different primitives. Also, an
equality hidden across batches could settle
a count that no single batch can settle.

* Use the same counters and shuffles. Focus
  on the groups of eight with no single-call
  lessons. Repeat for groups of 32, and with
  simple programs included. Verify all counts
  and check against exhaustive toy problems.
  As before count missing functions against
  coverage. No additional observations.
* Add just the condition that each function
  uses at least one operation. Then explicitly
  track how many extra calls each function
  makes beyond the first. The excess work
  per batch is known by subtraction. Impose
  both the batch equations and the sum of
  each function's ingredient counts.
* Separately use exact linear elimination
  on the unknown entries of each primitive
  after the earlier bounds. Fix the variables
  independent of any free variables. Try
  elimination with the excess constraints as
  well. Compare CPU including all deductions.
  This identifies only forced values. It may
  miss deductions combining several kinds of
  evidence.
* Seek 80% coverage of later calls with
  groups of eight, or at least half the
  calls with 32, before trying more changes
  to this solver. Prefer the least expensive
  variant within a point of the best on
  the primary comparison. Use the individual
  and all-program conditions to study code
  recovery even if the harder cases remain
  unresolved. Training only. Prefix `d28kh`.
  2026-12-29 Pacific.

## Reasoning across batches adds little

![Linking counters](../reports/learning-value-20261221/linking-counters.png)

**Require each call to do some work.**
This alone raised coverage of later calls to
inventions from 63.69% to 64.80% with the
counters batched in eights. Keeping track of
how much work each function did beyond its
first operation reached the same coverage.
Also eliminating unknowns across batches
reached 65.01%. Stop spending more on
deductions from these totals.

* The simple condition identified the exact
  ingredients of 50.58% of the inventions.
  Coverage of later calls varied from 60.38%
  to 67.64% across shuffles. It also had the
  lowest CPU time here. The joint method used
  24.84% more. Short jobs, descriptive timings.
* Increasing the batch size to 32 left at
  most 0.51% coverage without single-call
  programs, and 3.10% with them. These
  procedures can leave deductions on the
  table. They establish no impossibility
  result. Keeping single-call programs at
  the smaller batch size gave 99.58% with
  every method.
* Reproduced all previous bounds. Checked
  coupled examples by independent enumeration
  and verified every count after freezing.
  Registration `81a1caa8`. See
  `d28kh-results.json`, `launch/d28khfit.py`,
  `launch/d28khlearn.py`, `launch/d28khscore.py`,
  `d28kh.log` and `d28khscore.log` in the same
  directory. 2026-12-29 Pacific.

## Before assembling executable functions

Suppose the counters reveal one addition
and one multiplication. The unknown
function could square the input and add
the input to that result. It could
also double the input and multiply the
result by the input. A larger
program that uses the function could
distinguish these choices.

* Use the nonempty rule with the same batches
  of eight. Include all programs in the
  primary comparison. Repeat without single
  calls and compare individual counters in
  that condition. Cross-check the counters
  against the earlier runs. The student now
  also sees each program's external examples
  and the anonymous upper counts for that
  program. Still hide which function did
  which work and all connections, intermediate
  results and definitions. No price model.
* Enumerate possible trees containing each
  resolved set of ingredients. Bind at most
  two formal arguments at the leaves, each
  read with a consistent type and possibly
  repeated. Include constants. Compare
  knowing the input signatures of the
  functions with inferring those signatures
  too. Allow up to six operations per
  definition and 4096 possible bodies per
  name. Omit oversize or unresolved names
  from learning and keep them in scoring.
* Compare ingredients alone to filtering
  implementations through whole programs.
  Use the [narrow order](traced-where-to-spend-the-first-compute.md#starting-with-narrow-inputs-improves-synthesis).
  Check one example at a time with common
  wiring, up to 10k individual applications
  per program. Skip programs containing an
  omitted function. Keep only completed
  refinements. As a control, remove single
  calls from the example stage but keep them
  in the batch totals. Freeze before checking
  assignments and original expressions.
* Count a definition only when the surviving
  tree is unique up to renaming arguments and
  exchanging explicitly commutative operands.
  There can still be equivalent trees with
  different structures. Verify the retained
  instructor explanations and executable
  behavior on the original inputs. As before
  report coverage on inventions, weighted too
  by calls on excluded correct solutions.
  Seek 75% of these calls without signatures,
  ten points over ingredients alone, and
  60% with single-call examples withheld.
  If coverage holds, try teaching fresh
  synthesis without profiles. Training only.
  Prefix `d28ki`. 2026-12-29 Pacific.

## Whole answers identify the code inside a new function

![Recovering a new function from the program that used it](../reports/learning-value-20261221/inferring-the-new-functions.png)

**The combinations of operations alone
identified functions covering 8.92% of
later calls to inventions. Answers to
whole programs raised this to 73.33%.**
The learner saw neither the number of
arguments of the hidden functions nor
their types. The result missed the 75%
target. Giving the signatures raised
recovery to 89.00% from 32.99% before
using the answers.

* Primary coverage ranged from 73.12%
  to 73.50% across batches. Giving the
  inventions equal weight gave 71.41%
  without signatures and 82.18% with them.
  Including primitive calls in the later
  workload gave 92.58% and 96.36%.
* Withholding single-call examples left
  67.09% coverage of calls to inventions.
  Also removing them from the totals
  reduced coverage to 52.48%. Counting
  each remaining program separately
  recovered 67.13%. The counter can do
  useful work without any values at the
  intermediate steps.
* This is structural recovery. The student
  identified one tree up to renaming the
  arguments and swapping commutative
  operands. The compact bodies read at
  most two distinct arguments. Candidate
  limits and unresolved ingredients left
  99.32% of later invention calls eligible
  in the primary comparison. Connecting
  the calls used 0.22% of the individual
  execution allowance. Generating the
  choices and preparing the profiles
  still cost 60.04% of discovery CPU.
* Verified the original tree and input
  assignments in every completed refinement
  and replayed the normalized implementations
  inside their original training programs.
  Checked earlier counters and instructor
  models. Later calls are still those of
  the instructor. Registration `bc8f9737`.
  See `d28ki-results.json`, `launch/d28kiteach.py`,
  `launch/d28kibodies.py`, `launch/d28kiengine.py`,
  `launch/d28kilearn.py`, `launch/d28kiaudit.py`,
  `launch/d28kiscore.py`, `d28ki.log`,
  `d28kilearn.log` and `d28kiscore.log`
  in the same directory. 2026-12-29 Pacific.

## Before choosing how many arguments a function needs

Without signatures the learner can discover
an exact relationship among some alternatives.
Any caller that reads one input twice could
instead use a two-argument function and
supply the same value twice. For example,
both squaring and multiplying could explain
such an observation. The opposite direction
fails as soon as the caller needs a product
of unequal values.

* Use only the surviving trees in the frozen
  learner without signatures. Keep a singleton
  unchanged. Where several remain, compare
  accepting a unique member of smallest arity,
  accepting one of largest arity and abstaining.
  Try a stricter choice. Require every other
  candidate to become the smaller tree on
  identifying two parameters of the same type,
  with the same allowance for commutativity.
  Compare with guessing uniformly among the
  survivors in expectation. Use no instructor
  data to break ties.
* Count structurally right and wrong proposals
  on later calls to inventions. Also measure
  the consequences for primitive calls and
  the full workload. Compare correct additions
  minus wrong ones including unsupported calls
  in the denominator. Separately check how often
  only these argument identifications prevent
  structural recovery. Keep every condition and
  shuffle. Focus on the prespecified primary
  profile stream with batches of eight.
* Seek five additional points of correct
  recovery on inventions with at most one
  point of error there and less than a point
  of error overall. Try a synthesis learner
  with this rule only if it meets all three
  requirements. Otherwise keep singletons
  when testing transfer from the successful
  condition with known signatures. No dev or test.
  Prefix `d28kj`. 2026-12-29 Pacific.

## Identifying two arguments can recover a missing function

![Using a repeated argument as evidence](../reports/learning-value-20261221/when-two-arguments-are-one.png)

**The stricter rule reached 89.00% on
later calls to inventions without signatures,
matching recovery with them.** It selected
the smaller function only where setting both
arguments equal made every larger candidate
identical to it. This added 15.67 percentage
points of coverage. It made no structural
errors on inventions. Try it in synthesis.

* There is no guarantee. With equal weight
  per primitive name, 0.16% were assigned
  incorrectly. They had no calls among
  the later correct answers. Over all later
  calls, the rule gave 96.36% correct and
  0.00% wrong. The rest were unresolved.
  The rule could still expose a new solver
  to a wrong function.
* Choosing the unique smallest signature
  also covered 89.00%. Preferring the largest
  gave 73.33% correct with 15.54% wrong on
  inventions. Sampling uniformly would give
  85.52% correct with 13.80% wrong.
* Without examples from single calls,
  keeping their contribution to the batch
  counters, the strict rule identified 75.63%
  versus 67.09% from unambiguous evidence.
  The smallest signature gave 81.61% but
  introduced 0.76% errors. Dropping the
  single calls from both channels gave
  58.00% with either new rule, exactly the
  result with known signatures.
* Frozen decisions verified before scoring.
  All rates of use are from correct
  instructor solutions on excluded training
  sources. Registration `4c99f89f`. See
  `d28kj-results.json`, `launch/d28kjdecision.py`,
  `launch/d28kjlearn.py`, `launch/d28kjscore.py`,
  `d28kj.log` and `d28kjscore.log` in the
  same directory. 2026-12-29 Pacific.

## Before synthesizing new programs with the missing functions

Try transferring the compression the
instructor learned. At practice time the
student sees upper counts and external
examples by program, and lower counts by
batch of eight. At deployment there is
only the new question. Earlier [recovery
through wired programs](traced-learning-from-callers.md#the-recovered-library-retains-less-than-half-the-gain-on-ordinary-synthesis)
had access to a fitted model. Here the
student must fit prices too.

* Use the all-program comparison. Repeat
  the original grouping, then use fresh
  batch shuffles 894210 and 894211. Keep
  the same opaque names. Fit the PCG
  model on counts of recognized calls.
  Use the corresponding primitive directly
  for ordinary operations. Merge identical
  recovered functions. When a function
  remains unknown, use its primitive
  counts if determined and omit that
  vote otherwise.
* Compare the stricter rule for tying
  arguments with requiring one surviving
  tree, giving input signatures, and
  using only the inferred ingredients
  as votes for primitives. Also compare
  knowing all definitions with the same
  argument and menu ordering, the original
  model, a primitive fit on original names
  and fixed search. Rebuild every model and
  check the original decisions, exclusions,
  data boundaries and deployment grades.
* Use 100k on excluded training sources.
  Average groupings before pairing by
  source. Require a point over votes for
  ingredients, a positive paired lower
  bound and a gain at 4+. Seek 75% of
  the gain from complete definitions,
  relative to ingredient votes. Inspect
  changes against requiring uniqueness,
  wrong answers and use of inventions inside
  larger programs. Time gathering profiles,
  reconstruction, fit, search and grading
  on top of the paid instructor practice.
  Descriptive costs first. If competitive,
  test against longer fixed search paying
  all costs. No dev or locked test.
  Prefix `d28kk`. 2026-12-29 Pacific.

## Much of the solve gain is still missing

![Using inferred functions to answer new requests](../reports/learning-value-20261221/synthesis-after-inference.png)

**Identifying 88.83% of later calls to
inventions retained just 42.35% of their
solve gain.** The reference for the gain
is the change from primitive votes to all
definitions in canonical order. This is
close to [the earlier result with wiring](traced-learning-from-callers.md#the-recovered-library-retains-less-than-half-the-gain-on-ordinary-synthesis).
Look at the answers that still differ.

| What practice reveals | Solved | Solved at 4+ | Wrong |
|---|---:|---:|---:|
| No practice | 69.80% | 51.83% | 18.36% |
| Original primitive names | 74.18% | 58.57% | 18.85% |
| Inferred ingredients only | 74.17% | 58.33% | 18.83% |
| Unique surviving definitions | 74.35% | 58.90% | 18.41% |
| Also tie repeated arguments | 74.75% | 59.04% | 18.22% |
| Unique with signatures given | 74.78% | 59.04% | 18.18% |
| Complete definitions in canonical order | 75.55% | 61.10% | 17.49% |
| Original programs and compressor | 75.74% | 61.52% | 17.29% |

* The gain over ingredients was 0.58
  percentage points [−0.34, 1.51] overall
  and 0.70 [−1.08, 2.46] at 4+. Tying
  arguments added 0.41 [−0.07, 0.91].
  Of the wins over ingredients, 79.22%
  used an invention alongside another call.
  The gap below complete definitions was
  0.80 [0.23, 1.38] overall and 2.06
  [0.75, 3.46] at 4+.
* Same 100k deployment limit on excluded
  training sources. Rates averaged over
  groupings before pairing by source. Including
  practice, teaching, learning and grading,
  the tie rule used 0.09% less CPU and 3.04%
  more elapsed than ingredients, 3.54% more
  elapsed than retaining programs. One timing
  per grouping. Fixed search cost far less.
  The result misses the screen for a longer
  fixed comparison.
* Rebuilt the observations and models, checked
  inputs to each learner and verified deployment
  grades. The [standalone count learner](../docs/GUIDE.md#identify-operations-from-batch-totals)
  agreed on 100% of the recovered contents
  in a separate replay. No dev or locked test.
  Registration `b869a342`. The first fit read a
  digest under the wrong key. Restarted with
  `d28kkb`. The monitor disconnected, but the
  capped run finished with successful exit. The
  first analysis assumed a zero entry was stored
  explicitly. Repeated scoring on unchanged runs.
  See `d28kkb-results.json`, `d28kkb-bills.json`,
  `d28kkb-public.json`, `launch/d28kkteach.py`,
  `launch/d28kklearn2.py`, `launch/d28kkgrid2.py`,
  `launch/d28kkscore2.py`, `launch/d28kkpubcheck.py`,
  `d28kkb.log`, `d28kkscore2.log` and
  `d28kkpubcheck.log`. 2026-12-29 Pacific.

## Before carrying several possible definitions forward

Is each missing answer blocked by a missing
function, or did the rest of the search change
enough to lose it? Reconstruct the available
trees after tying arguments, for each grouping
in the previous deployment. Map the saved
calls back to canonical trees. Where complete
definitions solve and the learner fails, I
expect over half the wins to use an unavailable
tree. Check 4+ separately and distinguish wrong
answers from blanks. Compare to the reverse
losses and to answers both solve.

For each unresolved function consider keeping
all surviving trees if at most eight remain.
Count a win as covered only if every missing
tree in that answer is available. Track growth
relative to the complete library. If this would
cover at least half the blocked wins for at most
double the library, test splitting each ambiguous
call's vote across its surviving trees. Otherwise
look at whether the missing function lacked
ingredients, exceeded an enumeration limit or
remained ambiguous. These are descriptive checks
on previous decisions, with no new solves or
cost claim. Prefix `d28kl`. 2026-12-29 Pacific.

## Many losses involve a function with just two possible meanings

![Why the recovered solver differs](../reports/learning-value-20261221/which-answers-need-missing-functions.png)

**56.41% of the complete library's wins
used a missing definition**, against 4.66%
of the answers both systems solved. This
rose to 64.91% at 4+. Overall the complete
library alone solved 1.27% of requests,
while the learner alone solved 0.47%.

* Among complete wins, 87.18% displaced
  a wrong answer. Missing functions appeared
  in 64.71% of these corrections and 0.00%
  of the blanks filled. The learner's wins
  used an extra definition 0.00% of the time.
  A missing function here means a missing
  call with that exact tree, up to argument
  renaming and commutative exchange. Primitive
  expansions or other answers may work.
* For complete wins using a missing function,
  allowing both possibilities when just two
  remained would restore every required tree
  in 75.00% of cases. Allowing up to eight
  restores 88.64% overall and 97.30% at 4+.
  The resulting set has 104.18% of the size
  of the complete library, up from 82.58%.
  Allowing more did nothing here.
* 90.91% of blocked wins involved ambiguity,
  6.82% a name absent in practice and 4.55%
  incomplete ingredient counts. Reasons can
  overlap. No blocked win required a tree
  beyond an enumeration limit or correction
  of a mistaken commitment.
* Rebuilt the choices and checked the
  archived deployment results before mapping
  each action back to its saved definition.
  Pooled over groupings. Restoring an expression still leaves
  search to find it. Registration
  `c59c86ca`. See `d28kl-results.json`,
  `launch/d28klscore.py` and `d28kl.log`.
  2026-12-29 Pacific.

## Before splitting credit across possible implementations

When a name has several meanings consistent
with practice, give each an equal fraction of
its calls and let the next search decide which
function to use. Keep the previous tie rule
and every other feature of the learner. Use
the [public implementation](../docs/GUIDE.md#identify-operations-from-batch-totals)
for the first step.

* Split votes only when at most eight
  trees survive. Also try two. Compare to
  drawing a single consistent implementation
  per name uniformly at random up to eight,
  giving the learner the right choice among
  those trees, and keeping the tie rule alone.
  In every case merge duplicates and fall back
  to the previous rule for missing votes.
* Reuse all groupings and the 100k exclusion
  protocol. Verify input boundaries, fitted
  prices, grading and replication of the tie
  rule. Compare solves paired by source after
  averaging groupings. Check wrong submissions,
  4+ and whether the earlier blocked wins are
  recovered. Compare to the saved ingredient
  and complete reference fits. Describe costs.
* I expect sharing votes up to eight to
  recover at least half the 0.80 point gap
  to complete definitions and improve at 4+,
  with no more wrong answers. Require a point
  and a positive paired lower bound over
  ingredients to try paying all costs against
  longer fixed search. No dev or locked test.
  Prefix `d28km`. 2026-12-29 Pacific.

## Keeping uncertain functions recovers most of the gap

![Letting search use several meanings of one name](../reports/learning-value-20261221/choosing-uncertain-functions.png)

**Allowing several possible implementations
closed 65.31% of the gap to complete definitions.**
Simply picking one at random worked at least
as well here. A function that differs from
the original tree can still be useful.

| Handling an unresolved name | Solved | Solved at 4+ | Wrong | Recovered |
|---|---:|---:|---:|---:|
| Omit the definition | 74.75% | 59.04% | 18.22% | 0.00% |
| Draw one remaining tree | 75.35% | 60.91% | 17.62% | 90.91% |
| Split if two remain | 75.30% | 60.81% | 17.62% | 63.64% |
| Split if up to eight remain | 75.27% | 60.86% | 17.70% | 70.45% |
| Supply the right tree among them | 75.35% | 60.91% | 17.63% | 90.91% |
| Supply all definitions | 75.55% | 61.10% | 17.49% | — |

* Recovered means the share of the previous
  blocked wins now solved. Drawing one made
  just 47.73% of their exact expressions
  available. New trees absent in the complete
  library appeared in 2.76% of correct
  submissions under this rule.
* Splitting up to eight added 0.52 points
  [0.02, 1.04] over omission, 1.83 [0.57,
  3.16] at 4+. Relative to ingredients alone
  the lift was 1.10 [0.14, 2.09] overall
  and 2.53 [0.60, 4.52] at 4+. This retains
  80.00% of the lift from complete definitions.
  The difference from drawing one was −0.08
  [−0.34, 0.16]. There is no clear advantage
  to splitting over committing. The draw and
  supplied-choice solve rates agreed even
  at the paired interval endpoints.
* Same excluded training sources at 100k,
  groupings averaged before pairing by
  generating program. Including practice,
  observation and grading, sharing cost
  1.34% more CPU and 1.48% more elapsed
  than omission in these single timings.
  Repeat with a covering control. Reproduced
  the original prices with the public count
  learner. Rebuilt the observation data,
  checked inputs to each learner and verified
  the new prices, programs and grades.
* Registration `38665967`. See
  `d28km-results.json`, `d28km-bills.json`,
  `launch/d28kmrecover.py`, `launch/d28kmlearn.py`,
  `launch/d28kmgrid.py`, `launch/d28kmscore.py`,
  `d28km.log` and `d28kmscore.log`. No dev or
  locked test. 2026-12-29 Pacific.

## Before giving fixed search the entire training bill

Use the new [standalone count learner](../docs/GUIDE.md#identify-operations-from-batch-totals)
inside the student without signatures.
Keep the repeated-argument rule. For the
remaining short menus split the votes up to
eight as in the primary comparison.
Repeat with the original grouping and
894210. Verify implementation order,
arrays, answers and grades.

* Charge the instructor's verified practice,
  compressing the solutions, recording both
  sets of counters, recovering the ingredients
  and bodies, fitting prices, answering the
  excluded questions at 100k and grading.
  Use the repeated timed practice with the
  same submissions. Generate the recordings
  from those archives. Repeat the other steps
  in separate processes, rotating with the
  original program learner, ingredient votes
  alone on the original grouping and fixed
  search.
* Start fixed search at 650k. Increase to
  700k, 750k, 800k, 900k, 1M and double until
  it covers both students' median summed
  CPU and elapsed. Also check 600k if 650k
  exceeds both by 10%. Freeze the first
  covering limit tested before grading the
  comparison. These sources have appeared
  in previous budget studies.
* For the original grouping also give the
  ingredient-only solver longer search until
  it covers both clocks for splitting on that
  grouping. Start at 100k and step by 25k to
  200k, then 250k, 300k and double. Reuse
  its fit and charge it each time. Require
  a positive paired lower bound here to credit
  using invented functions at covered cost.
* Seek half a percentage point and a
  positive paired lower bound over the
  covering control for the original grouping
  without a loss at 4+. Check agreement on
  the direction with 894210. Use the same
  fixed control to report the value of
  keeping the original programs. No dev or
  locked test. Prefix `d28kn`. 2026-12-29
  Pacific.

## Before checking whether different definitions really disagree

Picking randomly among plausible definitions
matched being told which one was intended.
Is this genuine robustness to uncertainty?
With a second kind of ambiguity, a different
syntax could always give the same answer.

* Take the previously frozen inferred choices,
  draws and answers. Inspect all differences
  against using the correct choice, including
  which new trees were actually used. Compare
  by semantic meaning on a new input panel.
  Check all permutations matching argument
  types. Distinguish shared failure, one-sided
  failure and different values on joint successes.
* Use small integer and list inputs drawn
  independently of the corpus. Include empty,
  repeated and ordered lists, signs, zeros,
  pairs of like and unlike arguments and
  lists of pairs. Separately execute both
  functions on the actual operands of calls
  in correct submissions from the previous
  draw. No changes to search or selection.
* I expect at least half the drawn functions
  used in place of the correct one to agree
  on the panel up to permutation. If so, try
  recognizing these aliases at learning time.
  Otherwise check where the examples disagree.
  Do not infer equivalence from a finite test.
  Keep unused alternatives visible separately.
  No dev or locked test. Prefix `d28ko`.
  2026-12-29 Pacific.

## Different code often agrees where it is used

![Which alternative implementations behave alike](../reports/learning-value-20261221/where-functions-agree.png)

**46.15% of the changed definitions used
in correct answers matched on the whole
new panel.** This falls short of half.
On compatible signatures, the original
function gave the same answer on 98.57%
of the actual calls. These statements
have different denominators.

* The random draw used the intended syntax
  for 35.80% of unresolved names. Against
  giving the right choices, 96.92% of final
  programs and 100.00% of solve decisions
  agreed. Paired within each grouping.
  Alternate choices appeared in 3.30% of
  correct programs, including cases where
  another name mapped to the same definition.
  3.92% of the affected programs had such
  a collision.
* For used alternatives, 30.77% agreed
  on joint successes but showed one-sided
  failures on the new panel. Sorting before
  removing duplicates failed on a list of
  identical pairs. Deduplicating first left
  a singleton and avoided the comparison.
  With equal weight per distinct pair of
  definitions, 50.00% matched across the
  panel. There is no equivalence guarantee.
* **A different function can fit a different
  purpose.** On 5.13% of used alternatives
  the values differed even on arguments in
  successful programs. One proposal computed
  `2x − 1` where the original function was
  `2(x − 1)`. Search used the new function
  after squaring its input. With correct
  choices, it used the equivalent `(x+x) − 1`
  after squaring.
* 17.95% of used alternatives changed arity.
  Tying their arguments matched the original
  on this panel. Yet in 63.64% of uses, by
  submission and changed name, the inputs
  actually differed on some shown example.
  This suggests [deliberately releasing
  argument ties](traced-generalizing-arguments.md).
* Counts by changed name, training exclusion
  and grouping unless stated otherwise. For
  compatible signatures, picked the argument
  permutation minimizing disagreement on the
  panel before testing the shown operands.
  Equal failures counted as agreement, but
  required a common success. Replayed affected
  correct solutions. No feedback to search.
  Registration `accc9a0d`. See `d28ko-results.json`,
  `d28koextra-cases.json`, `launch/d28koscore.py`,
  `launch/d28kocases.py`, `d28ko.log` and
  `d28koextra.log`. 2026-12-29 Pacific.

## Even the function definitions can be learned at covered cost

![Paying for both teacher and student](../reports/learning-value-20261221/full-cost-of-uncertain-functions.png)

**75.35% solved versus 73.70% for longer
fixed search.** Including the instructor's
practice, the learner used 19.17% less CPU
and 3.73% less elapsed. The comparison with
longer search using the inferred ingredients
alone remains uncertain overall. Keep the
original programs when available.

| Practice information | Deployment | Solved | 4+ steps | Wrong |
|---|---:|---:|---:|---:|
| None | 650k | 73.70% | 58.01% | 20.12% |
| Ingredient votes alone | 100k | 74.09% | 58.43% | 18.80% |
| Ingredient votes alone | 125k | 74.48% | 58.57% | 18.85% |
| Ingredient votes alone | 150k | 74.62% | 58.85% | 18.95% |
| Recover functions and split votes | 100k | 75.35% | 61.10% | 17.58% |
| Repeat with different grouping | 100k | 75.21% | 60.67% | 17.83% |
| Original programs | 100k | 75.74% | 61.52% | 17.29% |

* Relative to the fixed solver the primary
  gain was 1.66 points [0.30, 3.00] overall
  and 3.09 [0.57, 5.61] at 4+. With batch
  seed 894210, 1.51 [0.19, 2.86] overall
  and 2.67 [0.14, 5.18] at 4+. With original
  programs it was 2.05 [0.71, 3.39] overall,
  saving 19.64% CPU and 8.33% elapsed.
* Ingredient votes at 125k were 0.22% short
  on elapsed. At 150k they covered the job.
  The inferred library used 7.45% less CPU
  and 3.36% less elapsed at a gain of 0.73
  points [−0.30, 1.78] overall and 2.25
  [0.27, 4.30] at 4+. The overall comparison
  misses the criterion for attributing the
  advantage to executable inventions.
* Reused training sources excluded by
  generating program. Intervals paired by
  source. Median summed CPU and elapsed,
  charging the repeated archived practice,
  recording profiles, reconstruction, fit,
  search and grading. Trials ran in separate
  processes with rotated orders. Both
  controls covered the primary learner on
  both clocks in every corresponding repeat.
  Fixed the covering limits before comparing
  grades. Rechecked the observations, models,
  search outcomes and independent replay.
  The first analysis summed times in a
  different order for longer ingredient runs.
  Repeated it with the original grouping of
  additions to check exact agreement.
* Registration `accc9a0d`. See
  `d28kn-bills.json`, `d28kn-results.json`,
  `launch/d28knteach.py`, `launch/d28knlearn.py`,
  `launch/d28kmrecover.py`, `launch/d28kngrid.py`,
  `launch/d28knscore2.py`, `d28kn.log`,
  `d28knscore.log` and `d28knscore2.log`.
  No dev or locked test. 2026-12-29 Pacific.
