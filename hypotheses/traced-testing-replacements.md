# Can competing programs teach a learner how to test a replacement?

## Before asking for an example on which programs disagree

A program discovered by search becomes a teacher
when we try to replace it with a faster procedure.
It may be wrong on the original task. Here the goal
is to preserve what it actually computes, including
missing answers.

[Random tests](traced-learning-orders.md#random-validation-confuses-counting-with-presence)
missed some failures on rare symbols. A learner could
find a useful test by trying other ways to combine
the same evidence. This uses the idea of
[distinguishing inputs](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/10/program_synthesis_now.pdf#page=114).
Can it learn a wider set of replacements at the same
time? In particular let a procedure compete with
another even if the learner rarely uses the latter.

* Take the entire frozen population from
  [programs found in search](traced-learning-local-changes.md).
  Only answers to teacher queries are available.
  Try summarizing an input by combining responses
  to its individual items. Keep the first, keep
  the last, minimize or maximize the input or its
  response, add numbers or concatenate answers in
  either direction. Keep the earlier procedure for
  inferring a hidden priority if simple choices fail
  but an order is possible. Reject missing or
  inconsistent teachers. Include constants but no
  empty streams. Evaluate stack, Python numbers and
  text separately. No reference answers or dev.
* Query all individual symbols and the same initial
  random pairs and reversals as in the priority
  study. Drop contradicted models immediately. Order
  the priority rules before addition. For the
  surviving simple hypotheses, look for a pair
  generating the most disagreement, measured by the
  number of pairs of models that give different
  answers. Ask the teacher, reuse its response for
  all survivors and repeat. Break ties using a
  seeded permutation. Reserve up to eight pair
  queries, falling back to random ones if the
  survivors agree. Include a control with only
  random pairs and another repeating individual
  symbols in random order. All methods keep the
  same further checks on pairs and longer streams.
  Also measure choosing addition before priority.
* Freeze decisions on three shuffles, including the
  earlier seed, before auditing every ordered pair
  and fresh prefixes on ordinary, constant and
  alternating streams. Count any missing answer
  as a failure of an installed rule. Track questions,
  symbols, confirmed fraction of all procedures,
  correctness among replacements and disagreement
  with the original priority proposal. Retain
  unsuccessful teachers in every bill. Show results
  restricted to the old offers as well as all new
  ones. Only the tests on new procedures and fresh
  draws can inform generality. Pooled repetitions
  are sensitivity checks on the same population.
* I expect actively separating alternatives to beat
  random validation on correctness for text without
  losing confirmed coverage, and recovering the
  rejected counters by addition to improve coverage.
  For a live comparison require all installations
  to pass the audit on every draw and at least 10%
  confirmed coverage in a domain. If every method
  passes, prefer random validation. If only
  ordering the rules matters, try learning that
  ordering. If even active queries miss errors,
  investigate whether the class of alternative
  programs included the right behavior. Treat all
  finite checks as empirical. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28ed`. 2026-12-29 Pacific.

## Competing models expose counting errors but share a blind spot

![Testing substitutions on every teacher](../reports/learning-value-20261221/competing-replacements.png)

**Keep the old programs.** Asking about disagreements
raised precision on text from 85.84% to 88.59% and on
stack from 97.55% to 99.08%. Even the latter misses
the criterion for installing these replacements. These
percentages compare procedures found by search with
their proposed replacements. They measure agreement
with the program, irrespective of whether it originally
solved a synthesis task.

| Domain | Active recovery | Random recovery | Repeat recovery | Random with addition preferred | Questions | Symbols |
|---|---:|---:|---:|---:|---:|---:|
| Python text | 36.59% | 35.45% | 35.45% | 35.93% | 2.67% | 3.79% |
| Python numbers | 22.96% | 22.96% | 22.96% | 22.96% | 1.82% | 2.03% |
| Stack | 38.57% | 37.98% | 37.98% | 38.57% | 2.34% | 3.05% |

Recovery includes every teacher. The cost columns
compare active testing with querying every singleton
and pair. Means over shuffles of the same population.
Addition first matched active testing on stack and
closed part of the gap on text. With active testing
changing priority after the checks had no effect.

* On text the learner retained 100% of the previous
  correct replacements and repaired 40.00% of
  previous failures. On stack it retained and
  repaired 100% of the corresponding groups. The
  wider library made additional mistakes. The new
  recoveries outside the old offers were 28.78%
  of text teachers, 5.61% on numbers and 33.57%
  on stack.
* **The test lengths mattered.** The old panel
  used lengths 1, 2 and 16. A procedure counting
  the set bits of its input length returns one on
  every test, then two at length 3. On numbers all
  remaining active failures involved length. On
  text 62.07% of failures first appeared beyond
  pairs. The pair failures included counters plus
  an offset. Neither addition of singleton responses
  nor a priority rule can reproduce these in general.
* On stack all remaining failures included missing
  teacher answers. The audit counts these as
  failures too. No finite panel certifies equivalence.

Rebuilt replacements from frozen decisions and
checked every ordered pair and fresh prefix panels.
See `d28ed-frozen.json`, `d28ed-results.json`,
`launch/d28edgrid.py`, `launch/d28edlaw.py` and
`launch/wxsbase.py`. 2026-12-29 Pacific.

## Before changing the lengths and the competing programs

Two different things went wrong. Some teachers had no
correct replacement in the proposed class. Others
never saw a question that could refute **any** of the
contenders. Test these explanations separately on
the same inventory, then repeat on fresh training
orders and fresh checks. A fix motivated by observed
failures is a diagnostic on this inventory.

* For integer outputs, learn which constant to
  subtract when combining singleton answers. For
  example if combining the responses to x and y
  gives their sum minus c, try adding the responses
  to a whole stream and subtracting c for every
  item after the first. Infer c from the first paid
  pair. Require consistency on all observations.
  Prefer the old rule on a tie. Keep the older
  order learner, including refusals.
* Separately replace the length 16 checks with one
  random sequence at every length from 2 to 32,
  omitting 15 to keep their total symbol budget at
  512. Use the same singletons, random pairs and
  checks for every method up to this point. Compare
  to spending those symbols on independently random
  lengths bounded by 32. Measure actual counts after
  deduplication. Also try using the reserved pair
  queries to repeat items with uncommon singleton
  answers first. Do not choose a test by inspecting
  the teacher's implementation.
* Cross the extra contender with the length change.
  Use the same first training seed to check original
  proposal parity, plus new seeds. Freeze the chosen
  procedures before testing. Retain the earlier audit
  for diagnosis. For confirmation add new random,
  repeated, and alternating sequences, testing all
  prefixes through 32. Test a longer panel through
  64 separately to expose sensitivity to resource
  bounds. Report teacher failures apart from value
  mismatches, keeping both in the denominator.
* Expect length variation to remove the remaining
  numeric errors and the extra model to recover the
  offset counters on text. For a live cost test
  require 100% precision on every draw through 32
  and at least 10% confirmed coverage per domain.
  Prefer the simplest tested rule meeting these
  conditions. Compare active against random and
  repetition before attributing value to disagreement.
  No dev or locked test. Prefix `d28ek`.
  2026-12-29 Pacific.

## Vary lengths and repeat inputs with uncommon responses

![Choosing tests for program replacements](../reports/learning-value-20261221/testing-lengths-and-rare-responses.png)

**A simple testing rule passed on all three
domains.** Ask every input for its answer alone.
Repeat items whose answers are uncommon. Spend
the longer checks on varied lengths. At the same
symbol allowance this gave 100.00% precision on
every training draw through length 32. Drawing
lengths randomly gave the same scores. The
method still needs a comparison that charges for
learning, including all of the rejected proposals.

For example, a procedure that returns one plus
the number of occurrences of a particular symbol
can look like a maximum until that symbol appears
twice. It has an unusual answer alone. The extra
model estimates the constant to subtract on each
addition from a single pair and requires consistency
with the rest. In this example it subtracts one.

| Programs | Fixed length precision | Varied precision | Confirmed coverage | Coverage with offset | Precision with offset through 64 |
|---|---:|---:|---:|---:|---:|
| Python text | 92.59% | 100.00% | 36.59% | 41.95% | 100.00% |
| Python numbers | 86.54% | 100.00% | 22.96% | 30.10% | 100.00% |
| Stack | 99.08% | 100.00% | 38.57% | 42.50% | 97.48% |

* The first four columns stop at length 32.
  Precision is the fraction of replacements
  passing every check. Coverage counts successes
  as a fraction of **all** programs. On longer
  streams some stack procedures stopped answering.
  This affected 1.07% of the whole stack inventory
  among those with replacements. No proposed
  replacement disagreed with an available answer
  in this condition.
* With the offset and spread of lengths, queries
  that maximized disagreement tied repeating inputs
  with rare answers. The latter used 3.05%, 2.24%
  and 2.46% of the questions needed to ask every
  singleton and ordered pair, or 4.59%, 2.89% and
  3.33% of the symbols. Leaving all pairs random
  reduced precision to 94.19% on text and 98.88%
  on stack. Without the offset, disagreement
  achieved only 96.15% on text.
* Reproduced the first training draw of the earlier
  learner, including decisions and query digests.
  The varied lengths omitted 15. Random lengths
  used independent uniform draws conditioned on
  the same total. Actual bills count distinct
  queries after early exits. Checked the frozen
  choices on all pairs, the previous panel and
  fresh prefixes of random, repeated and alternating
  inputs. These are checks on the same procedures
  that motivated the changes. They neither prove
  equivalence nor measure the original synthesis
  solve rate. See `d28ek-frozen.json`,
  `d28ek-results.json`, `launch/d28eklaw.py`
  and `launch/d28ekgrid.py`. 2026-12-29 Pacific.

## Before timing replacements without preselection

Does it pay to identify a simpler computation
when the original program may not admit one?

* Keep the entire frozen population used above.
  Run the same warmed teacher interface as in
  [the earlier timing test](traced-learning-orders.md#learning-pays-for-repeated-prefix-requests).
  Use independently generated width 16 streams
  in batches of 64. Serve every prefix or just the
  last answer. Charge for one or eight batches.
  Include forming prefixes, conversions and
  materializing the outputs. Compare complete
  outputs to direct execution, counting any
  disagreement or change in missingness against
  the learner. Keep direct failures in the bill.
* Compare batched direct calls to varied lengths
  with uncommon repeats and the original choice
  of replacements. Also time the same learner
  with the constant offset and a simpler control
  with neither the offset nor the hidden priority.
  Give that control the same natural input and
  output ordering hypotheses. Fall back to direct
  calls on refusals. No access to implementation
  during identification. Include every query,
  all per-program fitting and all validation.
  Time the teacher and learner with the same
  warmed worker convention, outside caller input
  generation, startup and independent checking.
  Identify afresh in each job, with the first
  training order and fresh shuffles. Verify the
  first draw against the earlier decisions.
* Expect the longer prefix job to save time.
  Require exact agreement across draws, including
  all available responses. Use median elapsed and
  CPU over four rotations. For a useful replacement
  system require at least 10% saving on both clocks
  over direct in a domain. For extra complexity
  require a further 5% over the simpler learner
  at the same accuracy. Show the short jobs and
  final-only requests too. Keep track of the
  fraction of execution time on programs we can
  actually replace. If a useful method emerges
  check transfer to unseen compositions before
  considering deployment. No dev or locked test.
  Prefix `d28en` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Learning a replacement pays on repeated prefixes

![Complete jobs with learning and validation](../reports/learning-value-20261221/replacing-search-programs.png)

**The simple catalogue saved 31.66% CPU on
stack programs and 14.24% on numbers with all
returned results unchanged.** This charges for
trying to replace every program, including the
ones that could not be simplified. These gains
apply when clients ask for the output after
each new item. Asking only for the final result
still saved 13.69% CPU and 13.63% elapsed
on stack, while the Python jobs took longer.

| Domain | Replace | CPU | Elapsed | Short elapsed | Final only | Disagreement |
|---|---:|---:|---:|---:|---:|---:|
| Python text | 35.12% | −29.90% | −30.04% | +5.37% | +30.81% | 0.49% |
| Python numbers | 22.96% | −14.24% | −14.04% | +21.89% | +50.45% | 0.00% |
| Stack | 38.57% | −31.66% | −31.69% | −16.43% | −13.63% | 0.00% |

* The first cost columns are median changes
  relative to direct prefix execution. The
  short job uses the first 12.50% of requests.
  The final column before disagreement gives
  the longer job's elapsed change when callers
  need only the last prefix. The simple model
  uses natural order on the inputs or their
  singleton responses, first, last, addition
  and concatenation in either direction. It
  covered 20.01% of direct prefix time on
  numbers and 34.84% on stack. Across the
  entire prefix workload, 0.05% of numeric
  outputs and 1.24% of stack outputs were
  unavailable from the original teacher.
  These missing answers were preserved. On
  final-only stack requests 6.12% of outputs
  were unavailable, also unchanged.
* An inferred hidden order added less than 2%
  over the simple method on each long prefix
  job. Adding a learned offset as well saved
  17.00% on numbers and 34.80% on stack
  relative to direct elapsed. Neither gained
  another 5% over the simpler method.
* **Do not use the text result.** All
  methods changed outputs on 0.49% of text
  program jobs. On a new training draw a
  routine that tested the first character
  could masquerade as one testing the largest
  character. The same error persisted through
  output conversions. Repeating an input
  cannot identify which position matters.
  The failure affected both prefix and
  final-only requests.
* Each method ran in fresh workers on
  the same new width 16 streams. Prices
  exclude worker startup and external
  checks. Compared every batch by a digest
  of all results and checked the first
  identification draw against the frozen
  decisions. During the stack measurements,
  diagnostics used disjoint physical cores.
  Include transfer to new programs before
  considering an application. See
  `d28en-results.json`, `d28en.log`,
  `launch/d28enlaw.py`, `launch/d28encell.py`
  and `launch/d28engrid.py`. 2026-12-29 Pacific.

## Before asking about order as well as repetition

The live text failure suggests a general issue.
For a rare symbol, a rule that inspects the first
item and a rule that returns the label of the
largest item agree on every repetition of that
symbol. Putting a common item next to it, then
reversing the pair, can distinguish them. Does
testing the form of the rule suffice without
asking the teacher about every ordered pair?

* First compare the earlier testing protocols
  to a simple change. For the first uncommon
  output and a different common output, ask
  about the corresponding symbols in **both**
  orders. Fill the remaining reserved slots
  with the previous rare repeats. Keep the
  length spread, alphabet and symbol budget.
* Separately try to distinguish **all** surviving
  rules in the finite catalogue. Two priority
  orders with known labels can only disagree
  if they reverse the order of some pair with
  different labels. Otherwise the winners on
  any sequence must have the same label. Use
  this to look for that pair. First and last
  can be separated from an order by reversing
  a pair. An idempotent rule gives the singleton
  answer on a repetition, unlike addition
  or concatenation except on their fixed points.
  Adding different offsets gives different
  pair answers. For concatenation in opposite
  orders, a disagreeing pair must not commute.
  If every pair commutes, all reorderings have
  the same result. Check this construction
  exhaustively on small generated cases and
  against the true pairwise predictions on
  the training draws.
* At each step separate two remaining rules,
  query the program, then discard every rule
  that fails the query. Stop once the remaining
  class agrees on all pairs. This only identifies
  programs **inside** the proposed class. Use
  the same validation on diverse lengths, leave
  the learned priority fallback unchanged and
  track any decisions outside this assumption.
  Include a variant that fills unused witness
  slots with uncommon repetitions. Compare with
  random, the original rare repeats and maximum
  disagreement. No inspection of implementations
  while identifying programs.
* Use the original unselected inventory and
  identification orders from timing. Include
  new shuffles and new output checks through
  length 32, all ordered pairs and random,
  constant and alternating streams. Check
  every method on exactly the same inputs.
  Score precision, confirmed coverage among all
  teachers, teacher refusals and query cost.
  Test the simpler catalogue without hidden
  order or offset as well as the larger one
  with both. Report any disagreements with
  the original installed decisions as a check.
* Expect ordered contrasts to fix text on the
  known programs. For transfer require 100%
  precision in all orders through 32, coverage
  of at least 10% and at most a point lost
  against rare repetition on any domain.
  Favor the simple rule if it passes. Test
  on new compositions before using a method
  on a new task. No dev or locked test.
  Prefix `d28ep`. 2026-12-29 Pacific.

## Asking about both orders fixes the text error

![Testing order and repetition](../reports/learning-value-20261221/order-and-repetition.png)

**Use the simple catalogue.** Pick inputs
that give an unusual and a common answer in
isolation. Query that pair in both orders and
use the other reserved queries on repeated
items. Precision through length 32 reached
100.00% on every draw, covering 35.12% of
text, 22.96% of numeric and 38.57% of stack
programs. The method spent respectively
2.60%, 1.82% and 2.30% of the queries in
a complete singleton and pair table.

| Test on text | Simple mean precision | Worst | Larger mean precision | Worst |
|---|---:|---:|---:|---:|
| Random | 94.83% | 88.00% | 95.49% | 89.53% |
| Repeat uncommon inputs | 98.96% | 94.44% | 99.13% | 95.35% |
| Most disagreement | 97.50% | 96.00% | 100.00% | 100.00% |
| Separate surviving rules | 97.50% | 96.00% | 100.00% | 100.00% |
| Separate, then repeat | 100.00% | 100.00% | 100.00% | 100.00% |
| Both orders, then repeat | 100.00% | 100.00% | 100.00% | 100.00% |

* An input chosen to distinguish candidates
  still cannot refute the last remaining rule
  when the truth lies outside the catalogue.
  Repetition helped here. The larger learner
  included the hidden order and constant
  adjustment. With both orders it reached
  41.95%, 30.10% and 42.50% coverage, all at
  100.00% precision.
* Verified candidate separation on small
  alphabets and the actual pair predictions
  on training draws. Reproduced the installed
  decisions from the timing study with the old
  rule. The new results include fresh shuffles
  and validation streams on the same teachers.
  This is a diagnostic. There is no new timing
  measurement or guarantee on other programs.

See `d28ep-frozen.json`, `d28ep-results.json`,
`launch/d28epgrid.py`, `launch/d28epwitness.py`
and `launch/d28eplaw.py`. 2026-12-29 Pacific.

## Before trying the learner on new teachers

**Does any useful speedup survive a change
of programs?** The original inventory came
from limited, ungraded discovery. Construct new
teachers from earlier deeper and retried
training searches. Do not select them for
being replaceable.

* On stack take submitted programs for
  a list of integers from the untrained
  100k practice pass and the corresponding
  first deployments on excluded training
  sources at 100k and 400k, including the
  learned functions themselves when unary
  on lists. On typed Python take eligible
  prefixes of the programs in both training
  streams, all available shuffles at higher
  stock limits and after retries from 256
  or 512 attempts. As before exclude chains
  through hashing and keep integer and sequence
  results only. Do not use their original grades
  or the locked test.
* Build a fresh narrow-alphabet screening set
  using streams of length eight and their
  prefixes. Require complete responses on
  at least 12.50% of streams and some variation
  over complete streams. Discard older code
  and duplicates of previous behavior or each
  other on the whole panel, including refusals.
  Keep the first qualifying representative
  by a fixed order. Freeze the inventory
  before measuring identification. Show the
  proportion surviving each filter.
* On new teachers, repeat the catalogue
  comparison on the full alphabet. Check every
  ordered pair and new prefix panels through
  32, separately through 64. Use random,
  repeated and alternating streams. Confirm
  that the measured model matches every
  paid observation and report missing teacher
  responses separately. Show both catalogues
  with rare repetition, ordered contrast,
  distinguishing witnesses and the combined
  check. Use the earlier shuffles and
  fresh shuffles. Never select a variant by
  the results of transfer.
* Carry the simplest eligible method from
  the previous comparison. Require at least
  10% coverage and 100% precision on every
  draw through length 32 in a domain for
  a timing test there. If no eligible method
  transfers, check whether a wrong decision
  reflects limited tests, a missing contender
  or a resource limit. Identical responses
  on this panel still do not establish
  equivalence. Evidence under `d28er` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## New programs allow fewer replacements

![Learning from deeper and retried searches](../reports/learning-value-20261221/replace-new-programs.png)

**Time the simple learner on new numeric and
stack programs.** On stack programs the share
of verified replacements fell from 38.57% to
18.40%. On Python numbers it fell from 22.96%
to 16.67%. Text fell from 35.12% to 8.33%,
below the threshold. This is a harder population
by construction. It excludes previous behavior.

| Surviving share of distinct candidate programs | Text | Numbers | Stack |
|---|---:|---:|---:|
| New code | 19.65% | 25.00% | 62.92% |
| Enough complete streams | 19.65% | 25.00% | 55.36% |
| Some variation | 17.89% | 20.48% | 54.31% |
| New answers on the narrow panel | 12.32% | 16.49% | 25.31% |
| First representative per response | 10.56% | 15.96% | 21.97% |

Programs came from practice and deployment on
training sources and from both Python streams as
planned. Kept earlier syntactic forms and responses
out, including raw programs before the old inventory
was filtered. Selected in lexical order on program
text within a domain. The learner then saw only
responses on a wider alphabet. No access to the
original grades during selection or identification.

| Test | Text coverage | Numeric coverage | Stack coverage | Worst precision on stack |
|---|---:|---:|---:|---:|
| Repeat unusual items | 8.33% | 16.67% | 18.40% | 100.00% |
| Contrast and repeat | 8.33% | 16.67% | 18.40% | 100.00% |
| Separate possible rules | 8.33% | 16.67% | 18.40% | 92.00% |
| Separate and repeat | 8.33% | 16.67% | 18.40% | 100.00% |

* These are verified replacements through length
  32 with the simple catalogue. Text and numbers
  reached 100.00% precision on every draw. The
  larger catalogue gave 13.89%, 20.00% and 18.40%
  coverage for each test with the same precision
  profile. Keeping the original selection, the
  simple contrast and repeat learner used 2.28%,
  1.72% and 1.93% of the complete singleton and
  pair table respectively. Checked every paid
  prediction, every ordered pair and independent
  panels with random, repeated and alternating
  sequences. Using a cache between methods during
  this diagnostic has no bearing on the timed test.
* A separator alone missed a count of copies of an
  extreme value. Repeating −50 changed an answer
  from 2 to 3. A priority rule could never do that.
  Through 64, contrast and repetition kept 100.00%
  precision on Python. Stack precision dropped to
  95.65% and coverage to 17.60% entirely because
  of missing teacher responses. The first failure
  at length 62 used 2,070 fuel on the project
  interpreter. The native teacher allows 2,048.
  An initial replay check assumed equal availability.
  Checked that assumption explicitly after it failed
  and kept the refusal as a failure. No general
  equivalence claim.
* See `d28er-inventory.json`, `d28er-frozen.json`,
  `d28er-results.json`, `d28erw-detail.json`,
  `launch/d28ercollect.py`, `launch/d28ergrid.py`
  and `launch/d28erfull.py` under the same checkpoint
  directory. `launch/d28erconfirm.py` also confirmed
  the same inventory after applying output type
  checks to partial streams. 2026-12-29 Pacific.

## Before timing the learner on new programs

Keep the [earlier timing comparison](#before-timing-replacements-without-preselection)
on the entire new population in each eligible
domain. Use the simple catalogue with ordered
contrast then repetitions against batched direct
execution. Compare fresh workers in alternating
order. Verify each identification against the
frozen draw, including a fresh shuffle from the
transfer study. Do not drop any unavailable
answers. Use fresh width 16 streams with the same
alphabet and batch sizes. Include every discovery,
validation, fallback, conversion and returned
value, excluding startup, caller input creation
and independent checking.

Expect the stack prefix job to retain 10% savings
in median CPU and elapsed over four rotations.
Require this on both clocks and exact output
agreement for any claim. Report numeric lists,
final-only jobs, the shorter workload and direct
cost share again. If savings vanish, distinguish
fewer eligible programs from those programs being
cheaper in the first place. No dev or test.
Prefix `d28ev`, 2026-12-29 Pacific.

## The saving transfers when every prefix matters

![Whole cost on new programs](../reports/learning-value-20261221/cost-on-new-programs.png)

**On new stack programs, learning saved 12.98%
CPU and 12.93% elapsed time** with every answer
and missing response preserved. This clears the
target for repeated prefixes. The numeric Python
result falls short. Run the original program
directly for final answers at this workload.

| Domain and requests | Direct CPU share replaced | Learning cost | CPU change | Elapsed change | Short elapsed change |
|---|---:|---:|---:|---:|---:|
| Stack prefixes | 15.24% | 1.52% | −12.98% | −12.93% | −3.77% |
| Stack final | 14.66% | 15.46% | +1.04% | +1.10% | +106.10% |
| Numeric prefixes | 14.03% | 5.59% | −7.59% | −7.57% | +24.96% |
| Numeric final | 16.44% | 68.63% | +59.73% | +60.06% | +532.82% |

* The first column charges the direct CPU share
  consumed by programs that the learner replaced.
  Learning cost uses the same workload's direct
  elapsed time as its denominator. The short
  column uses the first 12.50% of the requests
  after paying for all discovery. Excluding
  discovery, elapsed fell 14.49% and 13.15%
  for stack and numeric prefixes respectively.
* New programs gave fewer opportunities, and
  the 18.40% of stack programs replaced were
  cheaper than average. Their share of direct
  prefix CPU fell from 34.84% to 15.24%. The
  16.67% replaced on numbers were also cheaper
  than average. The direct stack probe gave no
  answer on 4.34% of prefix and 16.80% of final
  requests. The shortcut preserved those refusals
  at width 16. The length 62 failure above still
  rules out unrestricted use.
* Median over alternating runs. Checked every
  identification against the frozen transfer
  decisions and compared digests of all outputs.
  This measures a warmed interface with conversions
  and batch submission. A native caller that
  builds the input once for many programs could
  change the savings. These are execution costs
  after search, separate from solving new examples.
  See `d28ev-results.json`, `d28ev.log`,
  `launch/d28evcell.py`, `launch/d28evgrid.py`
  and `launch/d28eplaw.py`. 2026-12-29 Pacific.

## Before sharing inputs across the original programs

Are the apparent gains mostly repeated work
at the interface? [Prior comparisons](#the-saving-transfers-when-every-prefix-matters)
called each original separately. Here allow
all original programs to see a newly arrived
batch at the same time.

* Use the previously frozen new stack programs
  and prefix requests. Keep the same batches,
  rotations and observed teacher responses.
  Compare running all programs by the existing
  native bank with using it for only the programs
  the learner could not replace. The bank builds
  each batch of input stacks once, shares the
  interned values across programs and decodes
  repeated answers once. Return every value in
  the original caller format. Check direct
  results against independent calls and check
  learning decisions against the frozen method.
* Start with the same identification and
  learned updates as before. Then have the bank
  answer initial common singleton and pair
  questions in one pass during discovery too.
  Charge all grouping, identification, validation,
  conversion and reordering. Keep the learned
  recurrence in Python for this comparison. Do
  not give the learner the teacher code. Time the
  complete job in fresh workers, with the
  interpreter already compiled, rotating all
  orders. Report the short job too.
* Expect a smaller advantage. Require the same
  outputs and refusals and 10% less median CPU
  and elapsed time for a cost result. Separate
  the cost share of programs the learner can
  replace by measuring their joint omission on
  the same bank. This is a diagnostic bound with
  missing answers. If the gap is too small,
  the next question is coverage of expensive
  programs. No solve claim, dev or test. Prefix
  `d28ex` under the same checkpoint directory.
  2026-12-29 Pacific.

## Shared inputs narrow the gain

![Timing after sharing input conversions and answer decoding](../reports/learning-value-20261221/replacements-after-batching.png)

**Learning still saves time on the new stack
prefix programs, narrowly missing the 10%
criterion on CPU.** All complete methods returned
the same outputs and refusals as independent
execution and the same choices as before. The
previous comparison saved 12.98% CPU. With the
shared evaluator, even simply omitting the
programs that were replaced saved only 12.45%.

| Discovery | Full CPU | Full elapsed | Service elapsed | Short elapsed |
|---|---:|---:|---:|---:|
| Separate calls | −8.68% | −8.73% | −12.37% | +14.33% |
| Share initial questions | −9.92% | −10.02% | −12.76% | +6.05% |
| Skip programs, incomplete | −12.45% | −12.49% | −12.49% | −12.03% |

* All changes compare to the same direct native
  bank. Discovery and installing shortcuts cost
  3.54% of direct elapsed time or 2.57% with
  shared initial questions. Service excludes that
  cost. The short job includes it on 12.50% of the
  requests. Omitting answers is only a diagnostic.
  Separate timings have enough variation for
  measured service to look slightly cheaper than
  skipping programs altogether.
* With shared questions, savings varied from
  9.17% to 11.65% CPU and 9.52% to 11.66%
  elapsed across rotations. No basis for a sharp
  distinction around 10%. During this comparison
  an independent replay used separate physical
  cores. The bank shared inputs and decoded
  values across all direct calls and fallbacks.
  Learned updates ran in Python. Timed all
  grouping and reordering, excluding independent
  checks and worker startup. Use the same direct
  bank when testing richer updates.
* See `d28ex-results.json`, `d28ex.log`,
  `launch/d28exgrid.py`, `launch/d28excell.py`
  and `launch/lmpbatch.py`. 2026-12-29 Pacific.

## Before grouping repeats into one computation

The separator missed a count that varied even
when the same extreme value won. What if the
state kept **groups of equal items**? Learn how
the response to a group changes when the same
item occurs again. Then combine the summaries.
This draws on [list homomorphisms](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/8DB1295DC8EB3C4942FB635C439B016E/S0956796800001908a.pdf/div-class-title-functional-pearls-div.pdf).
The state can contain counts and order in
addition to the current answer.

* Retain the simple contrast and repetition
  method through a first fit. On a refusal,
  consider the items or groups of equal items
  in order of first or last occurrence or in
  increasing or decreasing input or singleton
  response order. Return one group's result
  or combine groups by sum, extrema or
  concatenation. Keep a control that only
  sorts the original items and combines their
  singleton responses. Also try a single copy
  per group.
* Let the augmented learner see each item
  alone and doubled. For numbers extrapolate
  the difference for each additional copy.
  For sequences learn a repeated prefix or
  suffix edit that adds to the answer. Use
  grouping by item. Give each nontrivial
  proposal the same visible validation checks
  as before, plus repetitions with another
  symbol on either side and inside a pair.
  Keep those probes fixed across group
  methods. Use a predetermined first valid
  rule. Require exact replay of all observations.
  No program code or grades for identification.
* Use old and new teachers in all three domains
  with the four shuffles in the transfer timing
  study. Verify against the previous decisions
  and use fresh panels and every ordered pair
  through 32, with 64 as separate stress.
  Also check both directions of duplicate probes
  with a different item. Track errors, refusals,
  queries and the share of direct prefix CPU
  spent on recovered programs when recorded.
  Report the incremental results with earlier
  methods preserved. No dev or test.
* Expect learning the change on repetition to
  be most useful for integer responses. Require
  at least 3 points of new coverage or 5 points
  of additional direct CPU share on new teachers
  with 100% precision on the new proposals in
  every rotation through 32 before timing.
  Credit learning repetition only for a gain
  beyond sorting and a single copy per group.
  Prefix `d28fa`. 2026-12-29 Pacific.

## Learning the response to a repeat has little reach

![Extra coverage from groups and repetitions](../reports/learning-value-20261221/learning-counts.png)

**Keep the simpler learner.** The new stack
case is instructive. The program returns one
plus the number of occurrences of the largest
item. Combine the response to one copy with the
change on a second copy, then take the group
with the largest input. This inference used only
queries. It brings coverage from 18.40% to
19.20%, reaching just 0.57% more of direct
prefix CPU while raising queries by 113.68%.

| Programs | Simple | Sort | One per group | Learn repeats | Extra queries |
|---|---:|---:|---:|---:|---:|
| New stack | 18.40% | 0.00% | 0.00% | 0.80% | +113.68% |
| New numeric | 16.67% | 0.00% | 0.00% | 0.00% | +161.31% |
| New text | 8.33% | 0.00% | 0.00% | 0.00% | +123.51% |
| Earlier stack | 38.57% | 0.00% | 2.14% | 0.00% | +71.77% |
| Earlier numeric | 22.96% | 0.51% | 2.04% | 0.00% | +138.06% |
| Earlier text | 35.12% | 0.49% | 0.98% | 1.46% | +77.01% |

* Coverage through 32, averaged over the same
  shuffled symbol orders. After Simple, each
  proposal adds to the previous columns. The
  learner retained every earlier decision to
  install a replacement. All extra proposals
  passed through 32, including duplicate and
  ordered probes. The repeated edits that helped
  were numeric, including counts on text.
* At lengths above 32 through 64, all the
  extra replacements on earlier stack programs
  encountered a missing teacher response.
  The other additions passed. The added queries
  include refusals. Direct CPU share comes from
  the individual prefix timings. No new timing
  comparison passed the entry criteria.
* Under `checkpoints/learning-value-20261221/`
  see `d28fa-frozen.json`, `d28fa-checked.json`,
  `d28fa-results.json`, `d28fatoy.log`,
  `launch/d28falaw.py`, `launch/d28fagrid.py`
  and `launch/d28fasum.py`. Registration
  `a819cd87`. 2026-12-29 Pacific.
