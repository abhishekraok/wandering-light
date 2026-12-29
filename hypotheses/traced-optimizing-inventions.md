# Can a learner make the functions it invents cheaper to run?

## Before optimizing the learned code, 2026-12-26 Pacific

Learning [when to use an invention](traced-inventing-small-functions.md#repeated-arguments-and-constants-account-for-most-of-the-gain)
changes which programs are found. There are two other
costs. The solver can call the function many times
**while searching**. The successful program can then be
run **after search**. Try a second search over how to
implement what the learner has already discovered.
A shorter expression need not be faster, so measure
execution on the same problems.

The [current generator](../experiments/traced_fragments/library.py)
keeps every argument live to the end of a call.
To double a value it copies the argument twice,
adds, and discards the saved argument. Keeping only
one copy would suffice. Following the idea of
[superoptimization](https://doi.org/10.1145/36204.36194),
search for implementations using a symbolic stack.
Treat the operations as opaque and preserve their
order and arguments. This is a much smaller question
than finding the fastest equivalent program.

* Use the frozen order-zero learner from [requests
  alone](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  It practised at 25k. Keep its functions, input
  types and prices. Compare stock code, **direct**
  (use the supplied arguments directly if they
  already form the entire prefix of reads in order),
  and **search** for how to supply the arguments.
  No task, grade or reference program enters this
  second search.
* In the second search the next operation can run
  when the right symbols appear on top of the stack.
  Otherwise the solver can copy, swap or discard.
  Minimize the number of movement instructions
  `dup`, `over`, `swap` and `drop` with fixed operation
  order. Cache schedules by operand positions and
  arities so unrelated functions can share them.
  Limit exploration to roughly 2k states per shape.
  Retain the original if no shorter verified result
  is found. Check operand identities and stack heights
  symbolically. Reproduce the old code before changing
  it. Record how much schedule search gets reused.
* On tune run fresh deployments at 100k and 1M,
  rotating the order. Keep lazy evaluation and 10%
  discovered joins. Include generating and writing
  the revised model. Expect at least 5% lower search
  CPU at one budget, with a smaller gain on the full
  job. Compare against the direct shortcut as well.
  Verify the returned actions, costs, work and grades
  against stock. A shorter program can relax the VM
  limits, so report any change in trajectories or
  answers. Independently regrade all submissions.
* Separately fix the original correct action paths
  and expand them under each compiler. Check outputs
  and measure total emitted tokens and fuel over the
  unseen grading examples of those **training** tasks.
  Report all correct answers and the subset using the
  library. Include the outer program's cost. No credit
  for improving a short function inside a program that
  computes the wrong answer. Fuel measures VM steps,
  not elapsed time.
* Repeat paired timings in rotated order if search
  CPU and job CPU both fall by 5% at one budget
  with nonincreasing elapsed, or if complete program
  fuel falls by 5% at either budget with the same
  answers. In the latter case also time the returned
  programs, one policy per fresh process. Use the
  median of three timings. Require the saving to
  persist before moving to source-disjoint training
  folds. A shorter library alone is insufficient.
  No dev or locked test. Prefix `wire` in
  `checkpoints/learning-value-20261221/`.

## Can practice teach a cheaper way to run whole solutions?

Registered 2026-12-26 Pacific. Removing redundant work
inside an invention can only affect programs that call
it. Try learning from the **shape** of an entire program.
For example, combining two inputs and then calling
a unary operation requires the same sequence of data
movements whatever the two operations do. Store an
implementation for this pattern once. On a later
request, instantiate it with the new operations.

* Use the same search answers at 100k on tune. Freeze
  the operations, including the original implementations
  of learned functions. No change to prices, search or
  selection. Run the same symbolic scheduling search on
  whole submitted programs, allowing surplus inputs and
  reads at arbitrary depths. Keep the original program
  if optimization fails or would lengthen it. Check
  operand identities, call order, the final stack and
  stack heights at every call. Check all returned answers
  on the visible **and** separate grading inputs and
  verify no grading or work-limit failures change.
* Compare the original emitter, a direct shortcut for
  simple readings of arguments, a frozen **table** built
  on ungraded submissions from the corresponding 25k
  practice run, and **fresh** search with the same cache
  across requests in this deployment. The table can use
  direct emission on misses. The key contains input
  height, which inputs were read when, and call arities.
  A successful transfer can involve entirely different
  operations. Record coverage on new sequences and the
  share of savings attributable to them. Include the
  time to build the table and look up schedules. The
  compiler never sees grades or example values.
* The main measure is total fuel saved on the grading
  inputs of correct answers, with outer and inner costs
  included. Time those programs in rotated order with
  one fresh process per policy, clearing the quotation
  cache between requests. Measure emission on **all**
  submissions. Report the cost for one and repeated uses
  including compilation. Compare execution alone too.
  This can improve the cost of using an answer, not the
  solve rate on this comparison.
* Predict at least 10% less fuel for fresh than stock
  and that the table captures at least half of the
  additional saving over direct emission. Require
  unchanged results and the fuel gain for fresh, or a
  10% median saving on both execution clocks, to repeat
  on excluded training sources at 100k with the same
  source-disjoint practice and all orders. Check whether
  full jobs still save time on reuse before recommending
  a method. No dev or locked test. Evidence prefix
  `outer` under `checkpoints/learning-value-20261221/`.

## Shorter implementations save little across entire answers

**The costs that changed were too small.** The symbolic
search shortened 92.71% of the inventions, cutting
their combined token length by 10.46%. Half of
the shape requests reused an earlier schedule. A
direct shortcut shortened 41.67% of definitions
and cut length by 4.66%. Export cost 19 ms CPU for
search and 16 ms for direct.

| Limit | Compiler | Solve | Search CPU | Full CPU | Elapsed | Fuel | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 100k | Direct | 72.16% | −0.59% | −0.55% | −0.71% | −0.57% | −1.80% |
| 100k | Search | 72.16% | +6.88% | +6.92% | +5.97% | −0.89% | −2.92% |
| 1M | Direct | 73.20% | +2.31% | +2.20% | +0.80% | −0.59% | −1.86% |
| 1M | Search | 73.20% | −0.87% | −0.52% | −0.42% | −0.90% | −2.99% |

* Changes are relative to the original compiler on
  tune. Full cost here includes exporting the revised
  learner, deployment and grading. Practice is common
  and excluded. Each deployment was timed once. Neither
  method qualifies for repeats or measuring time to
  execute the correct answers.
* Actions, attempts, retained values, joins, search
  costs and grades agree on 100.00%. At 1M the VM
  execution count changes on 0.69% of requests with
  both compilers, +0.00002% in total. This counter
  includes cache effects. The emitted code itself
  changes on 39.18% and 39.52% of requests with search.
* Even among correct programs using inventions,
  search reduces total fuel by only 1.80% and 1.79%
  and tokens by 6.48% and 6.55%. We checked the
  wiring symbolically, ran the complete programs on
  the separate grading inputs, and independently
  replayed deployment grades. See
  `launch/{wiring.py,wirebench.py,wiretrial.py,wireprobe.py}`,
  `compile-inventions.log`, `wire-results.json`,
  `wireb*-out-*.json` and `audit-wire*.json` in the
  same directory. 2026-12-26 Pacific.

## Schedules transfer, but the full cost barely changes

**A reusable table captures 87.54% of the extra fuel
saving of fresh search beyond the direct shortcut.**
Most of this transfer does not need an exact sequence.
Among correct answers, 81.43% have no identical
action sequence, implementation and input height in
practice. They contribute 82.32% of the extra fuel
saved by the table. It supplies a better schedule for
30.41% of these new programs and 29.52% overall.

| Compiler | Correct programs improved | Tokens | Fuel | Execution CPU | Execution elapsed | Preparation and emission CPU |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 60.95% | −4.58% | −1.43% | −2.25% | −2.26% | 1.6 ms |
| Table and direct | 90.48% | −8.78% | −2.86% | −4.12% | −4.17% | 66.1 ms |
| Fresh and direct | 94.76% | −9.48% | −3.06% | −4.20% | −4.02% | 12.7 ms |

* The table took 63.7 ms CPU to learn and 2.3 ms
  to use. Fresh search cost less in this workload.
  Even the best relative savings on fuel and time to
  execute complete answers miss 10%. There is no
  justification here for a larger trial.
* With one pass over the hidden inputs for each correct
  program, fresh compilation saves an estimated 0.09%
  CPU and 0.46% elapsed on the entire job. With ten
  passes it saves 0.92% and 2.50%. The table costs
  0.02% and 0.10% extra with one pass and saves
  0.82% and 2.34% with ten. This adds measured costs
  for input preparation, rule discovery, practice,
  search, grading and optimization of all submissions,
  then projects use of **correct** answers only.
  Emission starts with in-memory action paths and
  word definitions. No file handoff. It is charged
  in addition to the stock solver's original emission.
* Same 100k tune solutions throughout. Replayed all
  shown and grading inputs. Decisions and outputs
  were unchanged. Four rotated timings, with cleared
  quotation cache between programs. The first audit
  stopped before compilation because it required
  disjoint files. Both streams read slices of the
  training population. The corrected check verifies
  disjoint requests actually processed and reads
  heights only for practice IDs.

See `launch/{outerwire.py,outercase.py,outergrid.py,outerproof.py}`,
`using-answers-retry.log`, `outer-results.json`,
`outer-paid.json` and `outer??-*.json` in the same
directory. 2026-12-26 Pacific.

## Before measuring the opportunity to compile hot instruction sequences

[Combining common sequences of instructions](https://www.complang.tuwien.ac.at/anton/euroforth/ef02/gregg02.pdf)
can remove dispatch and temporary stack operations.
Which sequences run often enough during *search*
to warrant compiling? [Earlier profiles](traced-selective-reuse.md#reusing-more-calls-slows-search)
measure total instructions, including quotation
work, and change the way invented functions run.
They do not locate the CPU spent on straight-line
code. A lower instruction count by itself has proved
misleading.

* Use the same frozen learner as the earlier
  compilation test on tune. Run the stock solver
  and a separately instrumented copy at 10k and
  100k, fixed attempts. Estimate the fraction of total
  deployment CPU spent passing arguments and running
  **whole straight-line bodies with multiple primitive
  instructions**, after memo hits. Include failures.
  Also report single instructions and all uncached
  calls for context. Sample execution time on random
  calls at low frequency with a timing overhead
  control. Include the cost of setup and ordinary
  grading in the denominator. Check results against
  uninstrumented search and independent grading.
* Treat even eliminating all time in the eligible
  calls as an optimistic opportunity estimate. This
  includes unavoidable value operations. Sampling,
  instrumentation and CPU scheduling can bias it.
  Predict less than 10% at 100k. Only consider
  implementing a compiler above that threshold with
  a stable repeat. Keep learning the hot sequences
  on practice data separate from timing on tune.
  A follow-up would compare with a compiler using
  static frequencies, charging for profiling and
  compilation. No dev or test. Prefix `opq`.
  2026-12-26 Pacific.

## Straight-line calls account for little of the job

![Call time as a fraction of whole deployment CPU](../reports/learning-value-20261221/cost-of-short-code.png)

**Stop before compiling short sequences.** At 100k,
functions made of multiple primitive instructions
without control or quotation accounted for 21.81%
of uncached calls and an estimated **1.59% of total
CPU**. Even including the timer cost gave 6.96%.
A compiler would still have to execute the value
operations.

| Whole body on a transition miss | Tune at 10k | Tune at 100k |
|---|---:|---:|
| Single primitive | 0.97% | 1.68% |
| Multiple primitives | 1.09% | 1.59% |
| Control or quotation | 30.15% | 51.85% |

These are medians of separate estimates. CPU from
argument placement to the end of the call is divided
by whole uninstrumented deployment CPU, including
grading. Memo lookup and insertion are outside the
sampled call. Nested execution belongs to its caller.
Control or quotation is a broad category. It includes
work on the underlying values as well as dispatch.
It gives no estimate of what part can be optimized.

Used deterministic random sampling per visible request
with three seeds. Subtracted an adjacent empty
thread-clock interval, with randomized placement.
The range for the multi-instruction estimate at
100k was 1.10% to 1.89%. Total CPU for instrumented
deployments differed by +1.26% at 10k and −0.76% at
100k at the median. Short durations and timing noise
limit precision. Checked every path, execution count
and grade against stock and independently replayed the
answers. See `launch/opq-src/`, `launch/opqentry.py`,
`launch/opqgrid.py`, `opq-profile.json`,
`straight-sequences.log` and `launch/plot-cost-of-short-code.py`
under `checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.

## Before trying to avoid expensive answers that fail a cheap test

The [time breakdown](#straight-line-calls-account-for-little-of-the-job)
leaves a question about the work inside calls that
include quotations or control. Is it concentrated in
a few words? How much of it could a cheap check of the
required result avoid? The [previous type rule](traced-learning-completion-costs.md)
changed the order of the search. A test of whether a call
can finish the program might avoid evaluating it altogether
if later steps never need its result. [Presynthesis](https://arxiv.org/abs/2604.13290)
precomputes abstract behavior for pruning. Our question
is whether there is room to pay for such information
at the level of an individual call.

* Repeat the profile with the ungraded 25k practice
  learner on training tune at 10k and 100k. Use a
  sampling probability of 0.390625% on actual cache
  misses, the same clock correction, orders and seeds.
  Require identical outcomes and independent grading.
  Compare against uninstrumented CPU including setup,
  search and grading. Use 100k for the decision.
* Separate first-example probes that fail, go on to
  execute more examples or supply a needed intermediate,
  return an answer, or remain pending. For pending
  calls compare mismatched result kind with all
  possible misses. Some still contribute to the
  inverse lookup index and later cache hits. Ignoring
  these dependencies is optimistic. This diagnostic
  doesn't assess the cost of learning or using a rule.
* Predict that taking account of later use leaves
  under 10% of the job for a type test. Look for
  at least 15% in unexpanded mismatches of either
  kind before designing a richer test. Separately
  estimate cost concentration by ranking words on
  one sample and measuring their share on another,
  keeping the inverse proposals as a separate group.
  If the top 5% account for at least 20% of the job
  consider whether to specialize a common pattern
  in those calls. Sampling the same work twice does
  not test transfer. No model selection on dev, no
  locked test. Prefix `opv`. 2026-12-26 Pacific.

## Little work can be avoided by rejecting the first example

![Costs of uncached calls in different parts of search](../reports/learning-value-20261221/expensive-first-checks.png)

**Stop before learning an early rejection test.** At
100k, calls to answer the first example that never
led to evaluation on another example cost only **4.87%**
of deployment CPU. Even that assumes they could be
identified for free and ignores later uses in reverse
search indexes or cache hits.

| Share of deployment CPU, median | 10k | 100k |
|---|---:|---:|
| Never expanded, incompatible result kind | 1.78% | 2.47% |
| Never expanded, compatible result kind | 1.63% | 2.16% |
| First call failed | 1.58% | 3.24% |
| First call for a candidate examined further | 4.39% | 5.61% |
| Other work in uncached calls | 20.30% | 43.93% |
| All uncached calls | 29.68% | 58.17% |

Medians for each row are separate. The first two
rows cover pending candidates. The fourth includes
a first result that immediately led to trying another
example, even on failure. Final successes directly
from the first check had negligible estimated cost.
Other work includes evaluations on subsequent examples,
calls during joins and rejected intermediate shapes.
Instrumentation changed whole-job CPU at the medians
by +5.37% and +3.21%. Checked that all original decisions,
grades and execution counts were unchanged. Small bins
are noisy after subtracting the empty timing interval.

The costliest 5% of words account for 12.38% and
22.87%, choosing on one draw and measuring on the
next. This passes the second screen at 100k. The
work spans quite different operations, including
integer bit operations, sorting, and generating a
sequence. Some expensive inventions also generate a
sequence and transform its elements. All inventions
combined cost 15.34% of deployment CPU at 100k. These
categories overlap. A common opportunity is to learn
which calls are worth keeping. The [earlier cost
filter](traced-stream-learning.md#including-the-cost-of-learning-what-to-skip)
paid too much for measuring work during practice.

See `launch/opv-src/`, `launch/opventry.py`,
`launch/opvgrid.py`, `opv-profile.json`,
`price-of-the-first-check.log` and
`launch/plot-expensive-first-checks.py`. 2026-12-26 Pacific.

## Before letting execution identify constant computations

Can an interpreter turn the work of a single call
into a shortcut that is valid on different inputs?
[Hot calls](#little-work-can-be-avoided-by-rejecting-the-first-example)
include substantial programs that build intermediate
values from literals, even invoking other programs
to do so. [Partial evaluation](https://raspi.itu.dk/people/sestoft/pebook/)
suggests computing these parts only once.
[Selective memoization](https://arxiv.org/abs/1106.0447)
motivates tracking dependencies. Here the only
part we remember has **no input dependence**.
No operation names or observed result frequencies
determine whether a value is constant.

* Record one **ordinary execution** of an action
  during search. Maintain the depth of the stack
  suffix built entirely from literals. Fuse a run
  of at least three steps when it leaves one
  constant. Include isolated calls such as folds
  when all their operands belong to the suffix.
  Retain the actual value and the entire original
  charge against the fuel limit. Stop specializing
  at an uncertain stack effect. Do this only on
  fixed-arity calls in one request, with the same
  interned identities. No sharing between requests.
* Compare specializing on the first actual execution,
  waiting until the eighth, only allowing straight
  lines of primitives, and ordinary execution.
  Keep an off switch in the private build as well
  as stock. Verify by differential execution on
  varying arguments, including errors and fuel, then
  compare paths, attempts, execution counts and grades
  at 10k and 100k on training tune. Independently
  replay submissions. Use the fixed verified 100k
  practice policy with PCG, delayed evaluation,
  cached calls and 10% joins. Measure CPU and elapsed
  including deployment setup and grading. Warm builds
  and separate processes, three rotations.
* Predict that specializing isolated calls matters
  and that specializing from the first execution
  saves at least 5% on both clocks at 100k with
  unchanged decisions. Require the gain against
  stock and a gain against disabled, with no
  slowdown over 3% at 10k, to repeat on excluded
  training sources. Take the earlier threshold
  if both clear this screen. Include practice and
  fitting before any whole-job claim. This tests
  general execution reuse within a learned search.
  A gain by itself would say nothing about learning
  a better policy. No dev or locked test.
  Prefix `d28cu` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Remembering constant computations preserves the solutions

[Timing figure](../reports/learning-value-20261221/learning-constants.png).
**The gain is small and varies across rotations.**
On the first actual call, track the top part of the
stack built entirely from literals. Replace closed
subcomputations by a push with their original fuel
cost. Include nested work that takes place on
isolated stacks. A changed argument can reuse that
result. No program-specific patterns.

| Change vs ordinary execution on tune | 10k CPU | 10k elapsed | 100k solver CPU | 100k CPU | 100k elapsed |
|---|---:|---:|---:|---:|---:|
| Private build, disabled | −0.58% | +0.18% | +0.44% | −0.43% | +2.28% |
| Primitives only | −0.95% | −1.17% | 0.00% | −2.64% | −0.85% |
| Include isolated calls | −1.16% | −1.96% | −5.17% | −4.77% | −1.44% |
| Wait until eighth execution | −0.87% | +1.09% | −0.54% | +1.40% | +1.65% |

Ratios of medians using monotonic elapsed time.
CPU includes deployment setup and grading except
in the solver column. Practice and fitting common.
For the early shortcut, comparing 100k CPU within
each rotation gives +6.29%, −4.77% and −1.78%.
Neither method reaches 5% on both deployment clocks.
Keep the public solver unchanged.

* Search paths, work counters and independently
  replayed grades agree with stock throughout.
  Tune solve rates stay at 71.82% and 74.91%.
* Checked every library action with varying
  arguments and additional synthetic stack and fuel
  limits, including failures, with the inner cache
  on and off. No output or fuel mismatches. There
  were 44.82% fewer prepared steps across that **test**
  including long sequences of synthetic constants.
  This is unrelated to the frequency of those steps
  in search.
* See `d28cu-results.json`, `d28cu.log` and
  `launch/d28cugrid.py`, `launch/d28cucreate.py`,
  `launch/d28cufold.hpp`, `launch/d28cucheck.cpp`
  and `launch/d28cu-src/` in the same directory.
  2026-12-29 Pacific.
