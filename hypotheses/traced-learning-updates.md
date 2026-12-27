# Can a learner turn an answer into a rule for updating it?

## Before learning from prefixes, 2026-12-27 Pacific

If a function computes a result on an entire list,
it can make its own lessons. Given the answer so far
and the next item, what should the answer be now?
An update can be cheaper than doing all the work
again. It can also be useful with a different
initial value, on another list or inside another
program.

This follows the question of [synthesizing online
algorithms from batch programs](https://arxiv.org/abs/2404.04743).
Here use only the behavior of algorithms discovered
through search. The output is the only state initially.
We can detect when this is insufficient by seeing
the same state and item lead to different results.
The [earlier elementwise study](traced-solving-inferred-questions.md)
extracted examples for separate items of a requested
list. This question concerns the dependence across
items in a program the learner already has.

* Use all distinct submitted program bodies taking
  one list of integers in order zero of ungraded
  25k practice. Add the final inventions taking a
  list. Use no grades, hidden examples or reference
  programs. Test on randomly generated integer
  streams. Start with the result on the first
  item and learn transitions from then on. Keep
  programs defined over all nonempty prefixes on
  at least eight training streams, with a stable
  state type, varying outputs and no contradictions
  among the examples. Separate ignoring the new
  item or the old state. Report both distinct
  programs and distinct observed behaviors.
* Use 64 streams of length eight with items uniform
  from −6 to 6. Draw independent streams of the
  same length, then length 16 with items from −12
  to 12. Use the original solver to [learn from
  examples](traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
  under 25k per task. Try direct, count and count
  with calls. Present one representative per
  distinct training behavior. No names, code
  inspection or teacher action frequencies in the
  pupil. Check every learned update in a **free
  rollout**, feeding its own answer into the next
  step, on every complete stream, requiring at
  least eight usable streams per panel. Also look
  for a direct call from the original vocabulary,
  allowing arguments in either order or repeated.
  Include returning either argument without a call.
* I expect the output alone to fail on some common
  functions, and single calls to explain many
  successes. Look for at least 10% of distinct
  varying behaviors passing both new panels with
  updates depending on state and item, beyond any
  matching direct call. Check computational cost
  across prefixes if there are such successes.
  An empirical update need not agree everywhere.
* Separately screen potential use in **new** search
  by trying folds with different starting states.
  Include all basic binary calls even if no
  nontrivial update is found. Freeze that check
  separately before searching training tune. No
  dev or test. Prefix `ufx` under
  `checkpoints/learning-value-20261221/`.

## Different answers can use the same update

**Adding one to a sum of absolute values changes
the starting answer. It leaves the learned update
unchanged.** In both cases the discovered program
combines the previous answer `s` and new item `x`
as `s + abs(x)`. Another program filters a list
before summing the positive terms. Its update
is `max(s, s + x)`. No filter is needed.

Across distinct behaviors on the practice panel,
88.12% were defined on enough complete streams and
87.50% also varied. Among the latter, 32.86% had
a contradiction. For example, different prefixes
can have the same result, yet behave differently
on adding the same item. 8.93% had a direct
primitive transition. The submitted programs
included all first fits, good or bad.

| Pupil | Fit | Fresh streams | Uses both arguments | Also beyond a single operation |
|---|---:|---:|---:|---:|
| Direct | 18.21% | 17.86% | 9.29% | 6.79% |
| Count calls | 20.71% | 20.36% | 11.79% | 9.29% |
| Count and call | 18.93% | 18.57% | 10.00% | 7.50% |

All columns use the same varying behaviors as
denominator. The last columns require passing both
fresh panels and witnessing different results when
only the state or only the item changes. The best
9.29% falls short of the 10% prediction. The loss
from fitting to fresh testing in that comparison
was an original computation with no complete
long test stream. The new computation is only
checked against the old program on its valid
domain. No implication about the intended answer
to a request. See `launch/ufx.py`, `learn-to-update.log`
and `ufx-results.json`. 2026-12-27 Pacific.

### Before paying for incremental computation

Test a use case where the caller needs the entire
sequence of answers. Use counting without new calls.
Rebuild all candidates and lessons, and validate the
nontrivial updates on the earlier panels as above.
Time the entire discovery and validation process.
The original answers from 25k practice are available
to both methods. Give both the same previously
installed compiler and warm native code, with fresh
processes including startup and delivery of results.

* Freeze the successful subset. For **each** of
  these routines, start independent streams of length
  16, now uniform on −50 to 50. Call the original
  program on every new prefix, or use it for the
  first item and then only the proposed update. Use
  the same ordinary native probe interface on each
  arrival. Compare every result. Check separately
  on longer, constant and alternating streams.
  Require all outputs on streams where the original
  succeeds throughout. Check agreement with the
  bounded Python implementation on the first batch.
* Report how much repetition it would take to cover
  the full discovery bill on **both** CPU and elapsed.
  Start with a batch of 64 independent streams per
  routine. If both clocks show operating savings,
  measure a complete job at the next power of two
  batches above 1.5 times projected break-even, capped
  at 256. Use fresh streams, rotating the order of
  execution for median costs. Report failures even
  if a route is fast. I expect a win for scalar results
  and less for lists. Require 10% net savings on both
  clocks for the collection to claim a clear gain at
  that reuse level. This cannot show that it pays
  to learn if the caller needs just the final value.
  Prefix `ufc`. 2026-12-27 Pacific.

### A missing answer can look fast

The learned list routine that prepends a positive
item failed on larger integers. The Python interpreter
and the native implementation agreed on **all**
pilot traces, including the failures. On adding
50 to the stream `−30, 17, −14, 35, −24, 24`,
the teacher adds 50 to the front. The proposed
update tries to generate the interval from 50 to
50. It exceeds the probe's execution budget. Only
67.19% of pilot streams completed for this routine.
There were no mismatched defined results in this
pilot. See `launch/ufccheck.py`, `ufc-check.json`
and `ufc-pilot-{direct,next}.json`.

### Before selecting an update

Some updates do more work than the original. Try
a general rule. Time each proposed update and the
original on a calibration panel matching the old
length 16, range −12 to 12 check. Require correct
answers, at least 10% median savings on both clocks
over three repetitions, and fall back to the
original whenever an update returns no answer.
Run the original for any routine that does not
qualify. Charge the full discovery, calibration,
fallback and delivery work. Keep every routine in
the workload. Reuse the batch size chosen by the
previous comparison. Fit once, compare in three
fresh process pairs in alternating order on new
draws, and check length 32 with varied, constant
and alternating items again. Repeat the independent
Python check for both arms on the first deployment
batch. I expect this to clear the same 10% net
bar for prefix workloads with agreement on every
complete reference stream. This includes no remedy
for an update that returns a plausible wrong answer.
Prefix `ufg`.

### Before using the updates for new requests

Can an update first learned on one set of examples
solve a new request by running it over a different
sequence or starting answer? Check the opportunity
on training tune, with the ungraded order zero
learner as the reference at 10k and 100k. No dev.
Score the **union with** correct reference answers,
so the gain assumes perfect choice. Freeze the
proposals before accessing hidden examples. Keep
first matches as a comparison.

* Try each update over a list argument or a list
  obtained in one call to an original operation
  on input arguments. Start with a compatible
  raw argument, zero, one, minus one or an empty
  list. Include starting with the first element
  or a singleton made from it, and scanning the
  tail. Collapse equivalent inputs on the visible
  examples. Require a single final value and
  replay the whole answer.
* Compare the nontrivial updates to reductions
  with binary operations from the original and
  learned libraries. Include swapped inputs. Also
  try an ordinary single application of the update
  where possible. Report unique contributions
  beyond the reference and other proposals. A
  correct answer here need not use a correct
  sequential interpretation of the original
  routine.
* I expect little left for folds. Look for two
  more points overall or three on requests with
  at least four steps to try a live version. Ask
  for half a point attributable to learning the
  update before paying for discovery in a solver.
  Count only programs also accepted by the Python
  grader. Prefix `ufp`. 2026-12-27 Pacific.

### All learned updates together fail the execution test

Median CPU fell by 11.59% and elapsed by 11.55%
including discovery, yet only 96.97% of the list
traces matched. **Reject the speedup.** Every
routine was defined on every primary reference
stream. The same list update failed across all
replicates and all stresses. The first deployment
batch also matched the independent Python
implementation including the failure. Scalar
traces matched throughout and took 44.87% less
CPU during use. The longer stress tests had
91.67% coverage for list routines. Missing
reference streams give no evidence of agreement.

These are independently drawn jobs at the
predeclared cap of 256 batches. The original
programs were already available. Discovering
updates cost 8.41 CPU and 8.65 elapsed seconds.
See `launch/ufcjob.py`, `launch/ufcgrid.py`,
`ufc-results.json`, `launch/ufc0check.py` and
`ufc-first-check.json`. 2026-12-27 Pacific.

### Before learning what to remember

**If different histories with the same answer react
differently to the same item, no deterministic
update of that answer alone can work.** This
suggests finding another program that distinguishes
those histories. The language of hypotheses is
the collection of earlier solutions. This follows
the interest in independent component synthesis in
[AutoLifter](https://arxiv.org/abs/2202.12193)
and online algorithms in
[Opera](https://arxiv.org/abs/2404.04743).
Here all the candidate state computations and
targets come from prior search on ordinary requests.
There is no symbolic proof of equivalence.

* Take every distinct varying **integer** output
  with a contradiction on the original practice
  streams. Restrict the memory to one or two integers.
  Select from every previously tested integer update
  from the counting learner that passed both new
  panels. Initialize each from its program on a
  singleton. Run without looking back and learn
  how to read out the intended result from the
  current state. No teacher syntax, no full history
  after the initial item, no access to later items.
* Choose states defined when the target is defined
  on complete practice streams. Reject candidates
  with any identical states requiring different
  answers. Rank the others by the number of stored
  integers, then by the number of distinct states
  they assign to practice prefixes, preferring
  fewer. Break ties by earlier discovery. Try
  the first three candidates, in order. Learn
  each readout by examples with uniform prices
  and up to 25k attempts. Stop at the first
  complete practice fit. Compare with random order
  among admissible states (three seeds), only one
  integer, and only states with an available
  primitive update. Check how often searching
  for states alone removes the contradiction.
* Freeze before evaluating the resulting programs
  in free rollout. New short and long panels as in
  the first study with fresh seeds, then a wider
  length 16, range −50 to 50 panel. Count an
  insufficient test as unconfirmed. Look for
  at least 20% recovery on both new short and
  long panels among the contradictory scalar
  targets. Ask for five points over primitive
  updates or random ordering to pursue the added
  learning or ranking. Check the total work for
  any useful incremental computations. No claim
  about solves on new requests. Prefix `ufm`.
  2026-12-27 Pacific.

### Choosing by cost preserves answers and pays for discovery

**The learner used 10.06% less CPU and 10.15% less
elapsed time including discovery.** It kept 73.08% of
the proposed updates. It used the original routine for
the rest, including the one that ran out of fuel.
All primary results matched on 100% reference coverage.
So did the longer stress tests wherever the original
was defined throughout. Fallback after a failed update
was never invoked. The policy succeeded by declining to
make some changes in the first place.

![Learned updates after each new item, including the cost of discovering them](../reports/learning-value-20261221/updating-an-answer.png)

| Workload | CPU saving | Elapsed saving |
|---|---:|---:|
| Scalar answers, during use | 46.78% | 46.64% |
| Lists, during use | 4.20% | 4.46% |
| Entire collection, including learning | 10.06% | 10.15% |

The median elapsed time went from 102.49 s to
92.08 s including 11.03 s to discover, test and
select updates. This just clears the 10% bar.
Across individual pairs the saving was 10.15% to
10.94% on elapsed and 10.06% to 11.01% on CPU.
The projected crossover is about 133 batches of
the workload defined above. These estimates share
one discovery bill. The per-routine choices depend
on local timings. The Python interpreter independently
confirmed every first-batch answer on both routes.
It charged 63.47% less fuel for scalar answers and
25.27% less for lists there.

This measures repeated demands for **every prefix
answer** on programs that search had previously
found, using generated streams of length 16. The
baseline reruns those programs from the beginning.
We have no evidence here of a saving if the caller
only needs the final answer, of correctness for
unseen domains, or of a new solve on traced dev.

See `launch/ufgjob.py`, `launch/ufggrid.py`,
`launch/ufgcheck.py`, `ufg-discovery.json`,
`ufg-results.json`, `ufg-check.json` and
`launch/plot-updating-an-answer.py`.
2026-12-27 Pacific.

### Changing what the learner remembers

**A running mean loses information. The learner
found an update for the sum, an update for the
length, and a program that divides them.** On a
different task it remembered the minimum and maximum
and subtracted them. The original programs were
queried as functions throughout. The learner had
no access to their implementations when choosing
representations or fitting readouts.

| State choices | Admit an unambiguous state | Learn the readout | Both new panels | Also wider values |
|---|---:|---:|---:|---:|
| One integer | 21.67% | 18.33% | 15.00% | 15.00% |
| Up to two, prefer fewer distinct states | 53.33% | 35.00% | 31.67% | 31.67% |
| Up to two, random order | 53.33% | 32.78% | 31.11% | 30.56% |
| Up to two, only primitive updates | 51.67% | 40.00% | 36.67% | 36.67% |

All rates are relative to the **contradictory varying
scalar functions** on the practice panel. No
deterministic rule for the current answer and the
next item can reproduce these observations.
The second integer accounts for 16.67 points of
verified recovery using the ranking. Limiting the
choice to simple updates worked best here. The
ranking on its own had little value over random
ordering. The primitive restriction can help because
only the first three candidates are tried. Every
test result matched an independent Python rollout.

See `launch/ufm.py`, `ufm-results.json`,
`launch/ufmcheck.py` and `ufm-checked.json`.
2026-12-27 Pacific.

### The additional solutions would all replace submitted programs

**The folds could add 2.75 points with perfect choice
and zero by filling in unanswered requests.** This
clears the opportunity screen but makes the problem
one of choosing between competing programs. The
same discrepancy appears at both search depths.

| Training tune | Original | Union with folds | Union at 4+ | Gain unique to learned updates |
|---|---:|---:|---:|---:|
| 10k | 67.70% | 70.45% | 51.33% → 53.10% | +1.03 points |
| 100k | 72.16% | 74.91% | 61.95% → 63.72% | +1.03 points |

The unique gain excludes primitive and library
folds and applying the new update without a loop.
It drops to zero at 4+. All additional answers
required a transformed list. For example, the
learned rule for counting zeros, fed the original
list with each item decremented, counts ones.
With initial value −1 this implements a count of
ones minus one. Some apparent wins on related
questions may only fit by accident. New answers
require agreement with the Python grader on all
examples. Every proposed program replayed on the
visible pairs. Only 25.43% of requests had a
correct first fold, versus 30.93% with any fold.
The union using first folds adds only 1.03 points.

See `launch/ufp.py`, `launch/ufpcheck.py`,
`ufp-offers.json` and `ufp-grade.json`.
The initial study counted distinct behavior on
practice inputs. These groups were 92.75% as
numerous as the distinct program bodies. Weighting
each group by its number of bodies, its representative
found a nontrivial update passing both new panels
for 6.98% by direct learning, 9.30% by counting and
7.64% by counting with calls, among varying bodies.
Only the representative was checked on the new panels.

### Before admitting the learned updates to search

Add the new folds as ordinary available functions to
the original 25k ungraded learner, using the standard
price 13 for new inventions with no examples. Keep the
rest of the learned policy unchanged. Let every fold
compete with other expressions both during synthesis
and as an answer. Test a caller-specified initial
value and initialization from the first item. Compare
adding the successful nontrivial updates against
adding just the learned steps without a fold, against
folds of the original and previously learned binary
operations, and against no addition. Also try the
two sources of folds together. No new fitting on
tune. Verify all grades independently.

Start at 10k and 100k on training tune using the same
order as the opportunity check. Look for at least
half a point with learned folds over the original
and over steps alone at one budget, with no loss at
the other, to compare across training folds. Screen
before paying for learning. Full costs must include
the time to find and validate the updates if the
screen passes. I expect too little benefit given
the short original answers. Prefix `ufl`.

### Ordinary search preferred too many wrong folds

| Available additions | 10k solved | 100k solved | 100k wrong | 100k solved at 4+ |
|---|---:|---:|---:|---:|
| None | 67.70% | 72.16% | 20.96% | 61.95% |
| Single calls to updates | 67.70% | 71.48% | 20.96% | 60.18% |
| Folds of learned updates | 67.35% | 70.79% | 21.99% | 59.29% |
| Folds of existing operations | 66.67% | 69.76% | 21.65% | 56.64% |
| Both sources of folds | 67.01% | 70.10% | 21.31% | 57.52% |

At 10k the learned folds gained 0.34 points of
new answers but lost 0.69. At 100k they appeared
in correct submissions on 1.03% of requests.
The original solver had answered **all** of these
correctly already. Of the lost answers at 100k,
75% were replaced by a wrong call to a learned
fold. The remainder went unanswered. Stop before paying to discover
the updates. Keep them for the streaming use case.
One practice order on training tune, every grade
independently replayed. See `launch/ufl.py`,
`ufl-results.json`, `audit-ufl-10000.json` and
`audit-ufl-100000.json`. 2026-12-27 Pacific.

### Before sharing state among different requests

Does hidden state pay when many routines observe
one stream? The same length and sum suffice for
several answers. Rebuild the primitive subset of
the previous state study from ungraded answers.
Charge discovery of states, conflicts, readouts
and validation. Keep the entire recovered set
that passed the original, fresh and wider checks.
Use only the simple transitions. Since their code
is already identified by direct operation matching,
omit teaching the transitions by search if that
reproduces the original choices and behavior.
Keep the search for readouts and check against the
earlier inclusion decisions.

* Evaluate new streams of length 16, range −50
  to 50. After each item report **every** output.
  Compare the original functions, shared summaries
  recalculated from each prefix, and summaries
  maintained by the update rules. Batch routines
  with common arguments for all methods. Include
  preparation, execution, receipt and delivery of
  every result. Verify all defined streams, then
  check longer, alternating and constant inputs.
* Use one pilot batch of 64 streams for discovery
  costing. If the incremental implementation saves
  on both clocks in service, compare complete jobs
  at the next power of two above 1.5 times the
  projected break-even point capped at 256
  batches, with fresh seeds for three rotating
  process orders. Charge all learning to each
  learned alternative once. I expect sharing
  to help, but state maintenance and readout
  dispatch may cost most of the gain. Require 10%
  net on both clocks versus the originals and a
  separate operating gain over shared recomputation
  to credit the incremental part. This uses the
  programming tasks to obtain an initial collection
  of functions. No new search on tune or dev.
  Prefix `ufs`. 2026-12-27 Pacific.

### Sharing is cheaper than updating through separate calls

**The learned representation worked. It cost 20.99%
more elapsed after paying for learning.** In service
alone, calling the updates was still 5.14% slower
on elapsed than recomputing the shared quantities
and then calling the learned readouts.

| Method | CPU seconds during use | Elapsed seconds during use | CPU change with learning | Elapsed change with learning |
|---|---:|---:|---:|---:|
| Original programs | 24.72 | 25.33 | — | — |
| Recompute shared quantities | 21.76 | 22.31 | +16.35% | +16.46% |
| Update shared quantities | 22.84 | 23.46 | +20.71% | +20.99% |

The learner recovered the same primitive state
set, candidate orders, successful readouts and
assignments as before. Learning and validation
took 7.00 CPU and 7.19 elapsed seconds. All output
traces agreed at 100% reference coverage for the
primary workload. Stress coverage was 90.91%
with every defined reference trace matching.
Each call crossed the Python boundary, sharing
one call among routines with identical operands.
The pilot suggested a crossover around 254
batches but the full run at 256 failed. In one
of the three orders even recomputing shared
quantities cost more than the original in service.

The terminal stopped waiting during the second
order. The isolated service completed all orders,
with success codes and verified artifacts for
each child. No cells were discarded. See
`launch/ufsjob.py`, `launch/ufsgrid.py`,
`ufs-discovery.json`, `ufs-results.json`
and `pay-for-state.log`. 2026-12-27 Pacific.

### Before running the learned programs together

The earlier implementation dispatches a native
call for each group of arguments at every item,
converts each intermediate back to Python and
passes it across again. What if an execution
engine could see the whole computation?

Build a generic acyclic graph of calls within
one tick, with inputs allowed to refer to values
from the preceding tick. Run all three alternatives
on that engine. Continue to call the original
interpreter with its normal bounds for every
node. No hand implementation of any discovered
formula. Recompute a list prefix only when an
algorithm reads it. No access to future items.

* Use the exact same learned algorithms, pay
  the full discovery bill again, and include
  building the graph and delivering the answers
  in serving. Assume a common already installed
  native executor, as for the earlier bank.
  Start with repetitions of the first saved
  reference batch and check against its digests,
  then the same stresses. Use fresh inputs on
  the full job with the same reuse level. Rotate
  all three methods for three new processes each.
  Demand complete agreement on all defined
  trajectories. The existing implementation and the new one
  each have their own reference measurements.
* Use the same 10% criterion on both complete
  costs and an additional service gain over shared
  recomputation. I expect a win in service. If
  discovery still wipes out the win, project
  the reuse needed to break even. If the operating
  saving exceeds 20% on both clocks compare at
  twice the projected break-even, rounded up to
  the next power of two batches, up to 2048.
  Do this only if the first complete job falls
  short. Prefix `uft`. 2026-12-27 Pacific.

### What happens when the execution engine sees the computation

**Updating shared state saved 29.24% CPU and 28.98%
elapsed, including discovery.** Every primary answer
matched on fresh inputs. Grouping calls matters to
the conclusion. The same learned routines were slower
in the previous experiment.

![Running mean example and measured times including discovery](../reports/learning-value-20261221/learning-what-to-remember.png)

| Same call graph engine | CPU in use | Elapsed in use | CPU with learning | Elapsed with learning |
|---|---:|---:|---:|---:|
| Original programs | 13.00 s | 13.32 s | 13.00 s | 13.32 s |
| Recompute summaries | 2.88 s | 2.96 s | 9.88 s | 10.16 s |
| Update summaries | 2.19 s | 2.26 s | 9.20 s | 9.46 s |

The original programs also got faster on the
common executor. Most of the gain comes from
computing shared quantities once and calling short
readouts. Updating the summaries additionally
saved 23.68% CPU and 23.58% elapsed **in service**
over recomputing them. Relative to the original
programs the reductions in service were 83.11% and
83.00%. The projected crossover including discovery
is around 167 batches.

This comparison holds the discovered algorithms
fixed. It charges the original learning run and
uses the same previously installed interpreter
for each new job. One call per item runs the
dependency graph with one fuel budget per node,
including for the original programs. This can
change the total fuel available. Every output
trace matched on 100% reference coverage in the
full job. Reproduced the saved pilot and stress
digests for every method before starting the timed
comparisons. Only routines with validated readouts
are included. The original programs may themselves
contain common expressions that a compiler could
optimize. No claim of optimality.

See `launch/tick.py`, `launch/tick-src/probe.cpp`,
`launch/uftjob.py`, `launch/uftgrid.py`,
`uft-results.json` and
`launch/plot-learning-what-to-remember.py`.
2026-12-27 Pacific.

### Before including all the programs

What if service has to run all the original
contradictory scalar programs? The user cannot
choose to request only the ones we learned. Keep
the entire original set fixed. Leave the others
as originally written. Compare these jobs on new
streams, still at length 16 and the same reuse
level with the common native engine.

* Run the originals, learned updates with a
  private copy of each summary per answer, and
  learned updates with shared summaries. Include
  every returned value in the comparison, marking
  an unavailable value explicitly instead of
  discarding the whole stream. Require identical
  output including unavailable positions on all
  three rotating orders. Charge full discovery to
  each learned job once. Report the share of
  reference outputs available. Verify receipt
  with a digest per routine and batch.
* Require 5% lower total CPU and elapsed to say
  the gain survives the broader workload. Report
  any incremental gain over private summaries.
  I expect the unchanged programs to dilute
  the advantage sharply. Still a service that
  requests all functions after each new item.
  Prefix `ufu`. 2026-12-27 Pacific.

### The diluted savings cover discovery, narrowly

**Sharing the learned state saved 6.66% CPU and
6.77% elapsed** when asked for all the contradictory
scalar programs, leaving the rest unchanged. Giving
each recovered program its own summaries missed
the 5% target on both clocks.

| After each item | CPU in use | Elapsed in use | CPU with learning | Elapsed with learning |
|---|---:|---:|---:|---:|
| Originals | 72.14 s | 73.99 s | 72.14 s | 73.99 s |
| Private | 61.63 s | 63.14 s | 68.63 s | 70.34 s |
| Shared | 60.33 s | 61.79 s | 67.34 s | 68.98 s |

Each learned arm pays the same discovery bill
from `ufs`. Sharing across answers saved a further
2.10% CPU and 2.14% elapsed in service relative to
private updates. The elapsed gain against the
originals with discovery was 12.74%, 2.96% and
3.53% in the individual orders. The medians clear
the bar, but the smaller two margins would not.
Reference answers available 99.86% of the time.
All outputs matched, including unavailable values.

This still assumes repeated requests at every
step, a shared native engine and the same fuel
conventions as above. See `launch/ufujob.py`,
`launch/ufugrid.py`, `ufu-results.json` and
`all-contradictory-programs.log`. 2026-12-27 Pacific.
