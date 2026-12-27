# Can the answer of a whole program teach an internal function?

## Before using calls in the programs that invented the function

A learner can [request examples](traced-choosing-demonstrations.md)
of a missing operation. Some evidence may already
be available. When several large programs call
the same function, a wrong implementation can
break any of them. Can feedback at the top select
a better implementation at the bottom?

Take the idea of a [program with a hole](https://people.csail.mit.edu/asolar/papers/Solar-Lezama09.pdf)
and let a search learner supply the programs,
the shared part to hide and the examples at the
top. Recover each part independently. The caller
may discard information, so agreement does not
guarantee local correctness. Only the operation's
signature and the anonymous call sites are visible
to the student. The teacher has access to the
original definition to set up the experiment.

* Start with inventions learned by ungraded search
  on training requests in the first order at 25k,
  `cpr0-25000`. Inline the evolving library in each
  submission. Find occurrences of each final
  invention **below** another operation. Use the
  original shown inputs and answers. Do not use
  grading examples or any dev data. Substitute
  the unknown call at matching occurrences in a
  caller and check the completed program with the
  original implementation. Report lost opportunities
  if that substitution fails. No examples of the
  invention at the root.
* Give the pupil all original operations at common
  prices. Provide the first two defined local
  demonstrations with different outputs from a
  supplied pool, where possible. Let search return
  up to 64 fitting programs in 25k proposals.
  Check the expanded programs directly on those
  examples. Compare the first valid candidate to
  the first one also satisfying every available
  caller. Fall back to the local answer on an
  empty intersection. Keep any unsolved lesson
  in the denominator. Report how often any
  alternative would have worked.
* Use the same training-only argument generator,
  fresh disjoint inputs and independent checks
  as in [the course](traced-teaching-by-example.md),
  seed 61. The primary score is the share of all
  inventions recovered on fresh inputs. Also
  measure recovery conditional on having usable
  callers and check changes in errors. This is an
  information test, with the same candidate bank
  for both policies. It assumes the larger programs
  and answers are already available. No claim
  about deployment or savings.
* I expect a gain of two points over local labels
  alone, five on the eligible inventions. If both
  hold try different orders. If the bank itself
  leaves too little room, study synthesis directly
  through callers before pursuing more ranking.

All paths below are under
`checkpoints/learning-value-20261221/` in the
main checkout. Prefix `cla`, 2026-12-27 Pacific.

## A final answer can correct an internal function

On the first instructor, checking callers raised
recovery from **43.75% to 55.21%** of all inventions.
Wrong submissions fell from 27.08% to 15.62%.
The best possible choice among the same proposals
would give 56.25%. Every changed answer went from
wrong to correct in this run.

The local demonstrations `[4, 33] → [4]` and
`[129] → []` fit dropping the last item. One caller
computed `sum(xs) − sum(f(xs))`. It required 9 on
`[3, 6, 8, 10]`. Dropping the last item would
give 10. The selected function removed multiples
of three. It worked on fresh lists.

* At least one usable caller existed for 93.75%
  of inventions. Recovery on those rose from
  46.67% to 58.89%. Conditioning further on
  finding some local candidate gives 62.69% to
  79.10%. The student could only rerank the
  candidates it had. It found none for 29.17%
  of the inventions. On 13.54% none of the
  available candidates passed every caller, so
  the student kept the original local answer.
* We excluded 0.63% of proposed caller sketches
  because the teacher's own restored program failed
  replay. This is a controlled study with teacher
  structure. The pupil gets a partial program and
  input types. It never sees graded outputs or the
  internal values of the teacher. Fresh assessments,
  first passing choices, ceiling witnesses and
  restored callers were checked in the independent
  interpreter. See `launch/clasketch.py`,
  `launch/clacheck.py`, `cla-frozen.json`,
  `cla-report.json`, `cla-build.log` and
  `cla-check.log`. 2026-12-27 Pacific.

### Before repeating with different teachers

Repeat exactly with the next two instructors,
`cpr1-25000` and `cpr2-25000`, and new local
examples and assessments (seeds 62, 63). Keep
the earlier two and five point thresholds for
each order separately. Compare the result to
the best choice among the actual candidates. The
same inventions can occur in different libraries.
Do not treat these as independent trials.

For all orders compare with the first usable
caller in the original stream alone. Report how
often it already rules out the wrong alternatives.
Isolate the cases where no individual caller selects
a correct function on its own but the intersection
does. Count a caller with no survivors as selecting
the local default. Test joint necessity only on
the frozen candidates, using fresh outcomes after
each choice. I expect a single caller to recover
most of the gain, with a nonzero contribution
from combinations. Prefixes `clb`, `clc` and
`cld`, 2026-12-27 Pacific.

## Much of the information comes from the first caller

| Practice order | Local only | First caller | All callers | Best candidate with hindsight | Gain on inventions with callers |
|---|---:|---:|---:|---:|---:|
| First | 43.75% | 55.21% | 55.21% | 56.25% | +12.22 points |
| Second | 40.62% | 55.21% | 55.21% | 56.25% | +16.28 points |
| Third | 54.17% | 62.50% | 62.50% | 63.54% | +9.30 points |

The advantage replicated. Across orders local
alone gave 46.18%, caller feedback **57.64%**.
Wrong submissions fell from 28.12% to 16.67%.
Every changed grade was a repair. The first caller
ruled out the first local choice for 25.00%, 30.21%
and 20.83% of inventions, including some that
had no surviving candidate. Keeping all callers
changed which program was chosen on 1.04% in each
order and never changed the final assessment. No
repair needed the combination. This is for the
existing proposals after local supervision.

On the new orders the teacher failed its own
reconstructed callers 5.11% and 5.40% of the
time. The earlier filter therefore matters as
a potential source of information. Check this
before interpreting a test without local labels.

See `clb-frozen.json`, `clc-frozen.json`,
`clb-report.json`, `clc-report.json`,
`learning-from-callers.log`, `launch/cld.py`,
`cld-calls.json` and `cld-check.log`.
2026-12-27 Pacific.

### Before searching without local answers

The previous bank misses some solutions entirely.
Can a learner use the caller as its search goal
without any example of the hidden function itself?

* Use the first teacher, first-order local test
  inputs and scoring as before. Supply every
  structurally matching sketch **without** filtering
  by teacher replay. Diagnose the earlier exclusions
  on all orders and check that reranking without
  the filter still helps. No hidden answers in the
  new search except in the explicit local control.
* Use a caller with a single marked invocation.
  Execute the known prefix to obtain the arguments
  of the missing function. For each proposed value,
  run the rest of the program on it and check the
  final answer. Search can cache this test by
  value. Verify the completed program end to end.
  Use the first such caller with at most eight
  of its examples. Also spread the same allowance
  across distinct callers in round-robin order.
  For a stronger control, replace the checks on
  final answers with the actual intermediate
  answers on the same arguments.
* Keep the 25k and 64 candidate limits. Report the
  first valid submission for each rule. Also test
  using all the other available callers as filters
  on those candidates, still without exposing the
  intermediate answers. Fall back to the first
  submission if none passes all. Measure recovery
  over all inventions, including omissions. Verify
  the recorded programs and grade on disjoint
  inputs in Python.
* I expect at least 40% recovery with mixed callers
  before the extra filtering, within 15 points of
  the matched intermediate labels. To check a
  second teacher require both. Give credit to the
  mix only if it adds at least two points over
  the first caller. The information being compared
  is supervision of internal operations. Providing
  a partial program makes this a different task
  from ordinary synthesis.
  Prefixes `cle`, `clf`, 2026-12-27 Pacific.

## The search can follow a call through to the answer

With no observations of the function itself,
search recovered **53.12%** of all inventions.
Using the actual internal answers on the same
arguments recovered 57.29%. The teacher supplies
the location, signature and uses of the missing
component. The pupil has the same basic operations
as the teacher. This is a test of credit assignment
given the surrounding programs.

| Check during search | Before other checks | Wrong | After checking all callers | Wrong |
|---|---:|---:|---:|---:|
| First caller | 48.96% | 25.00% | 58.33% | 15.62% |
| Spread across callers | 53.12% | 13.54% | 57.29% | 9.38% |
| Reveal intermediate answers on spread inputs | 57.29% | 11.46% | 59.38% | 9.38% |

* For a caller with one marked invocation, split
  execution into a prefix, a call and a continuation.
  Run the prefix once. Test each candidate value
  by resuming the continuation and comparing the
  result with the shown answer. Cache that yes/no
  decision per example and proposed value. Still
  check the whole program, since running the parts
  separately changes the fuel budget.
* Spreading the same example allowance over
  callers added 4.17 points and avoided many
  wrong submissions. Checking all remaining callers
  erased the advantage. The restored program must
  fit the selected examples to be eligible. Later
  checks only choose between eligible programs.
  The first two choices were saved before reading
  the reference implementation. The independent
  interpreter checked the selected programs,
  filtering choices and fresh grades.
* The local assessment pool was disjoint from
  the direct teaching pool. Some inputs also
  occurred inside the larger programs. Remove
  all arguments observed with the teacher's
  implementation, including in other callers.
  Candidate-dependent arguments at later calls
  are [audited below](#reusing-functions-saved-time-across-teachers). This removed
  0.77% of the panel on average and affected
  47.92% of the inventions. Check whether this
  changes the earlier comparison.

### Including every caller reduces the earlier advantage

In the two-demonstration study, drop the initial
requirement that reconstructed callers pass with
the teacher's own program. The result goes from
57.64% to **55.21%**, against 46.18% locally.
Recovery by order becomes 53.12%, 52.08% and
60.42%. Across the original exclusions, every
failure involved a missing output. Of those
failures the original submission already failed
whole-program replay in the fast VM in 100.00%,
65.62% and
96.97% by order. The remainder failed after
rewriting. See [the fast VM’s fuel limit](#random-holes-expose-the-cost-of-testing-the-memory).

Evidence in `launch/cle.py`, `launch/clecheck.py`,
`clea-only.json`, `cleb-only.json`, `clec-only.json`,
`cle-build.log`, `cle-check.log`, `launch/clfnative.cpp`,
`launch/clfnative.py`, `launch/clfgoal.py`,
`launch/clfcheck.py`, `clf-blind.json`,
`clf-frozen.json`, `clf-report.json`,
`clf-build.log` and `clf-check.log`.
2026-12-27 Pacific.

### Before evaluating the other two libraries

Repeat without local answers on both other orders
using the same first and mixed rule, cap and
assessment as above. Require the original absolute
40% recovery and 15 point gap to direct supervision
in each order. Compare against the first caller
before and after checking all callers. If the
information transfers, test whether the resulting
programs help new, independently sourced callers.
Before that, recompute both earlier comparisons
with the observed internal arguments excluded
from their fresh assessments. Prefixes `clg`,
`clh` and `cli`, 2026-12-27 Pacific.

## Matching average recovery without intermediate answers

![What the final answer teaches an internal function](../reports/learning-value-20261221/learning-from-callers.png)

**With only final answers, the first caller
followed by checking all the available callers
recovered 55.90% of inventions on fresh inputs.**
The control with direct answers and the same final
checks also reached 55.90%. These policies can
choose different functions. This comparison assumes
given program structure. There is no observed timing
advantage in these results.

| Check during search | Recovery | Wrong | After all checks | Wrong |
|---|---:|---:|---:|---:|
| First caller | 48.61% | 22.57% | 55.90% | 15.28% |
| Spread across callers | 50.00% | 18.75% | 54.51% | 14.24% |
| Intermediate answers on spread inputs | 52.08% | 17.36% | 55.90% | 13.54% |

* The new orders gave 46.88% and 50.00% when
  spreading examples across callers, against
  48.96% and 50.00% with the internal answers
  revealed. Both cleared the thresholds. Spreading
  did not improve on the first caller in either
  new order before other checks. The first caller
  with other checks will be the transfer rule.
* There was a caller with a single marked invocation
  for 90.28% of inventions. The average fraction of
  the fresh panel excluded for overlap with actual
  calls was 0.89%. Recomputing the earlier local,
  first caller, all callers with and without the
  replay filter, and best-candidate assessments
  changed 0.00% of grades.
* See `clg-blind.json`, `clh-blind.json`,
  `clg-frozen.json`, `clh-frozen.json`,
  `clg-report.json`, `clh-report.json`,
  `new-libraries-hidden-functions.log`,
  `launch/cli.py`, `cli-disjoint.json`,
  `cli-check.log` and `launch/plot-learning-from-callers.py`.
  2026-12-27 Pacific.

## Before solving new requests with no program provided

Does a recovered function help someone synthesize
a new solution from scratch? Use the first order
of the [ungraded practice learners](traced-refining-examples.md#the-public-command-also-pays-for-125k)
with a separate teacher on the complement of each
training fold. Use exactly the same 25k practice,
price advice, action names, types, base operations
and 125k deployment. The pupil sees no partial
program, hidden answer or internal call on a new
request. Use the normal evaluator after submission.

* Transfer price advice alone. Restore each named
  function independently from the first single-use
  caller on its practice fold, use the remaining
  callers as checks and fall back to the first
  candidate as before. Do not test an answer against
  the real function. The teacher strips definitions
  from the price model before transfer. Give the
  pupil the names, signatures, caller sketches and
  visible pairs, including failed sketches.
* Also transfer the true definitions of just the
  recovered names, and repeat the full original
  teacher to check exact parity. Recheck all
  programs against the ordinary grader. Report
  solves and errors on **all** excluded questions
  and solves on 4+. Pair by generating source.
  Record use of the new calls in larger programs.
  Compare equal attempts first. Time preparation,
  learning, and deployment separately. No
  recommendation on fixed compute from this screen.
* Predict half a point improvement on prices
  alone and at least half the full transfer gain
  when it is positive. Require both, a positive
  gain on 4+ and no increase in wrong submissions
  to pursue the comparison at covered cost and on
  different orders. No dev or locked test.
  Prefix `clj`, 2026-12-27 Pacific.

## The recovered library retains less than half the gain on ordinary synthesis

When the pupil must write the whole program,
the reconstructed functions retain **42.31%**
of the gain over transferring prices alone. The
point estimate is positive and uncertain. Stop
before extra orders or a cost-matched deployment.
The comparison is on excluded training sources
with equal 125k proposal limits. The pupil saw
no sketch at deployment.

| Library with the same prices | Solved | 4+ | Wrong | Change over prices, points |
|---|---:|---:|---:|---:|
| None | 74.33% | 59.41% | 19.19% | — |
| Reconstructed | 74.87% | 59.83% | 18.41% | +0.54 [−0.14, 1.22] |
| Original definitions of reconstructed names | 75.45% | 60.96% | 17.92% | +1.12 [0.35, 1.92] |
| Full original set | 75.60% | 61.38% | 18.02% | +1.27 [0.40, 2.15] |

* The pupil submitted implementations for
  68.75% of the names. A correct implementation of
  those names could preserve much of the teacher's
  advantage. The pupil used its own versions in
  32.64% of answers relative to all requests.
  Among wins over prices alone, 89.66% combined
  a learned function with another operation.
  Source-paired 95% intervals combine the folds
  within the first presentation order.
* In CPU and elapsed seconds summed over the folds,
  deployment took 98.18 and 13.69 for the pupil,
  103.22 and 14.33 for prices only. Preparing the
  transfer took 0.95 and 1.05, and reconstructing
  functions took another 19.71 and 20.35 in serial
  jobs. Common practice cost 63.15 and 10.22.
  The small deployment saving cannot pay for
  one transfer here.
* An import error stopped the first coordinator
  before launch. The first comparison of the full
  original library expected a field absent on
  abstentions. Matched its presence and value when
  present, then continued from the completed jobs.
  The full library reproduced every original
  program, action path, charge and grade. The
  independent grader agreed for every arm.

See `launch/cljprep.py`, `launch/cljstudent.py`,
`launch/cljgrid.py`, `launch/cljread.py`,
`return-to-synthesis.log`, `back-to-synthesis.log`,
`transfer-on-new-requests.log`, `clj-frozen.json`,
`clj-report.json` and `clj-results.log`.
2026-12-27 Pacific.

## Before repairing a stream of incomplete programs

A different application gives the pupil a familiar
component with an unknown implementation in each
new program. Can learning from earlier **whole
programs** pay for itself in this setting? A name
can recur. A program that worked in one context
can also be wrong in another. The pupil never sees
the correct implementation or a local example.

* Start from the first order of the same frozen
  125k excluded-source searches. Use only returned
  programs with exactly one learned invocation,
  below a further operation. Hide that component,
  retain the rest, supply an opaque name within
  its library, the signature and the original
  visible examples. No selection by grades. Keep
  one deterministic request per generating source.
  Record coverage over all the training requests.
  The solver receives no source IDs. Freeze one
  collection, shuffle in orders 71 through 73.
* Compare independent synthesis, reuse of previously
  submitted components most recent first, and
  reuse with extra constraints. Try an old answer
  only for the same name and only adopt it if the
  completed program fits every visible example.
  In the last arm, if no answer works, require the
  new search to fit past calls too, current examples
  first and recent examples until the capacity of
  16. Also try reuse after shuffling names within
  fold and signature, preserving frequencies.
* Use ordinary initial operations at common prices
  with 25k proposals per request and the first
  passing result. No tests from the grader in the
  learner. Count only whole programs matching
  the visible pairs as submissions. Independently
  grade on the original held-out examples. Compare
  medians including loading, learning, inference,
  screening and saving in fresh jobs with warm
  libraries. The supplied incomplete programs are
  external inputs. The experiment cannot show a
  gain on ordinary solve rate.
* Expect reuse to save at least 10% on both CPU
  and elapsed and gain two points, with a positive
  change over independent synthesis in each order
  and better mean recovery than the shuffled-name
  control. If either reuse rule clears these tests,
  compare to spending those savings on independent
  search. Record the accuracy of the original
  programs on this subset for context. Prefix
  `clk`, 2026-12-27 Pacific.

## A remembered implementation saves work on new callers

Checking previous implementations of a named
function most recent first and falling back to
new search improved whole-program solves from
**67.06% to 69.18%**, saving **14.47% CPU and
14.30% elapsed**. The improvement held in every
order (+1.98, +1.98, +2.38 points, before rounding
the rates). The pupil saw partial programs. This
is a separate task from writing the whole solution.

| At 25k | Solved | Wrong | Reused | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Independent | 67.06% | 23.81% | 0.00% | 3.458 | 3.569 |
| Remember | 69.18% | 22.09% | 44.97% | 2.958 | 3.059 |
| Also constrain new search | 68.65% | 21.96% | 45.11% | 3.400 | 3.509 |
| Scramble name assignments | 67.86% | 23.02% | 6.75% | 3.431 | 3.544 |

* A single learned invocation below another
  operation was available on 14.27% of requests.
  Keeping one per generating source left 12.27%.
  The missing name had occurred before on 51.19%
  of this stream. The original teacher solved
  78.57% on the subset. These callers come from
  solutions the teacher was able to submit.
* The first rule saved 17.95% of proposals.
  Every exercise reached the pupil. Across-order
  means, medians for time. The interval by
  generating source was +0.66 to +3.84 points.
  Exercising the same function couples requests,
  so also check uncertainty by function.

See `launch/clkpack.py`, `launch/clkjob.py`,
`launch/clkgrid.py`, `launch/clkcheck.py`,
`clk-stream.json`, `clk-map.json`, `clk-frozen.json`,
`clk-report.json`, `stream-of-sketches.log` and
`clk-check.log`. 2026-12-27 Pacific.

### Before spending the savings

Repeat the same frozen stream and primary comparison.
Also allow **independent** search 25% and 50% extra
attempts over its original 25k. This overpays for
the time saved. Give reuse the same ladder. At the
time of 25k independent, take the longest reuse run
still fitting under both clocks. Separately, at 25k
reuse, take the first independent run covering both
times. Include a 20k independent point. If 20k
already covers it, try 15k then 10k. Extend the
ladder on the high side by 25% of the original
limit until the crossover if necessary. No outcome
selection. Use fresh processes and rotated order.
Require exact replay at 25k.

Predict a point of improvement at covered cost
and an advantage even over the 50% larger independent
limit. Bootstrap missing names within this fixed
stream, keeping all of a name's callers and orders
together. Check whether different **implementations**
of the surrounding program benefit by excluding
exact sketch repetitions from a secondary analysis.
If the covered result is positive in all orders with
the interval above zero, try new teachers. Prefix
`cll`, 2026-12-27 Pacific.

## A familiar function can help inside a different caller

The 25k repeat reproduced all programs and decisions.
It saved 15.33% CPU and 15.22% elapsed against
independent search. The gain was **2.12 points**
[0.60, 3.79]. Restricting to callers with a new
operation sequence for a familiar missing function,
it was **4.35 points** [1.31, 7.61]. The intervals
resample function names, keeping all requests
and presentations of a name together.

| Per-request limit | Remember | Wrong | CPU | Elapsed | Independent | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 15k | | | | | 66.27% | 23.81% | 2.792 | 2.886 |
| 20k | | | | | 66.27% | 23.81% | 3.228 | 3.338 |
| 25k | 69.18% | 22.09% | 2.947 | 3.051 | 67.06% | 23.81% | 3.480 | 3.599 |
| 31.25k | 69.97% | 22.35% | 3.011 | 3.107 | 67.86% | 24.21% | 3.604 | 3.728 |
| 37.5k | 70.37% | 22.35% | 3.230 | 3.339 | 68.25% | 24.21% | 3.838 | 3.957 |
| 43.75k | 70.77% | 22.35% | 3.479 | 3.570 | | | | |
| 50k | 70.77% | 22.35% | 3.850 | 3.961 | | | | |

* At 25k reuse the first covering control is
  20k. The gain is 2.91 points [1.12, 4.83].
  Even 37.5k independent trails 25k reuse by
  0.93 [−1.39, 3.03], an uncertain difference.
* At the other budget, 43.75k reuse leads 25k
  independent by 3.70 [1.67, 5.92]. Coverage at
  the medians is fragile (0.03% CPU, 0.82% elapsed
  saved) and fails by order. **Use 37.5k** for
  that comparison, which met both limits per
  order and improved the average by 3.31 points.
  Times are seconds from fresh processes with
  native binaries warmed. The launch scripts set
  `CXX` to `launch/nativev2.py`. Copying binaries
  into each job and loading them is charged.

See `launch/cllgrid.py`, `launch/cllcheck.py`,
`launch/higher-caps.sh`, `cll-frozen.json`,
`cll-report.json`, `higher-caps.log` and
`cll-check.log`. 2026-12-27 Pacific.

### Before testing new instructors and stronger separation

Repeat the repair comparison with the remaining
practice orders, each on its own set of partial
programs. Keep selection, order seeds and grading.
Compare independent 25k, reuse at 25k and 37.5k,
and scrambled names at 25k. Use 25k reuse as
primary. Require savings on both clocks in each
order, at least one point on each instructor's
mean with positive changes in each order. Check
37.5k separately under the same per-order rule.
Report intervals by name, including the result
for 37.5k on the first instructor. The streams can
overlap and must not be pooled as independent
replications. Prefixes `cln`, `clo`.

Separately, a possible overlap needs a stronger
audit. The earlier exclusion removed everything
the **teacher** passed as arguments. A proposed
answer at one invocation may change the arguments
at a later one in the same program. Remove those
too, taking the union across candidates before
regrading the earlier local and caller-only
assessments. If any outcomes change, update the
previous conclusions. This check does not affect
the new stream of single invocations. Prefix
`clm`, 2026-12-27 Pacific.

## Reusing functions saved time across teachers

![Repair and independent search by practice order](../reports/learning-value-20261221/repairing-a-stream.png)

Remembering implementations and checking the new
caller's examples first saved CPU and elapsed time
in every presentation order. **The primary solve
criterion failed.** At 25k the second teacher
improved by 0.72 points on average and tied in
one order. Its interval and the third teacher's
include zero. Their independent solve rates were
70.69% and 68.44%. Scrambling names gave 71.12%
and 68.74%, with only 9.05% and 9.48% reuse,
against 45.26% and 46.52% with stable names.

| Teacher | Coverage of training | 25k change in points | 37.5k change in points | 37.5k on new callers for familiar names |
|---|---:|---:|---:|---:|
| First | 12.27% | +2.12 [0.60, 3.79] | +3.31 [1.39, 5.43] | +5.22 [1.89, 8.84] |
| Second | 11.30% | +0.72 [−1.19, 2.47] | +1.15 [−0.92, 3.13] | +1.56 [−2.70, 5.05] |
| Third | 10.96% | +1.04 [−0.80, 3.16] | +1.48 [−0.50, 3.76] | +2.20 [−1.70, 6.36] |

Spending some savings at 37.5k passed the separate
test against independent 25k. Both clocks fit
in every order. Wrong submissions went from
23.81%, 21.98% and 23.11% to 22.35%, 21.26% and
22.52%. Each teacher gives a selected subset
of training with a supplied partial program.
Intervals resample names. Treat the workloads
separately because requests overlap. This gives
evidence for saving work on recurring components.
The size of the solve gain is less certain.

For the earlier component recovery comparisons,
the additional exclusions at later invocations
removed 0.007%, 0.015% and 0.000% of assessment
inputs, bringing the total excluded to 0.781%,
0.998% and 0.913%. **0.00% of grades changed**,
including both the local reranking and the
searches using whole answers alone.

The research implementation uses the native
interface at `971dce6`. See `launch/clngrid.py`,
`launch/clncheck.py`, `launch/clm.py`,
`cll-transfer.json`, `cln-transfer.json`,
`clo-transfer.json`, `cln-frozen.json`,
`clo-frozen.json`, `cll-strict.log`, `cln-check.log`,
`clo-check.log`, `clm-assessment.json` and
`clm-verify.log`. Figure from
`launch/plot-repairing-a-stream.py`.
2026-12-27 Pacific.

### Before testing the public interface

Repeat independent 25k and reuse at 25k and 37.5k
on the same streams with the [public solver](../docs/GUIDE.md#learn-a-missing-function-from-its-callers).
Let the solver compute the inputs to the missing
function from the whole request. Include that work,
typed validation, full replay, saving the result
and loading the warmed native binaries in the clocks.
Start a fresh process per cell. Check exact agreement
on attempts, reuse decisions, components and filled
programs before grading. Require savings on both
clocks per presentation order and teacher to carry
over a compute claim for that budget. No new
selection on the grades. Prefixes `clp`, `clq`,
`clr`. 2026-12-27 Pacific.

## The public implementation preserved every decision

The [documented API](../docs/GUIDE.md#learn-a-missing-function-from-its-callers)
at `af64acf` reproduced the components, full programs,
cache choices, attempts and grades. This includes
all of the uncertainty about generalization. Equal
answers are expected because the program inputs,
orders and limits are identical. The new measurement
is the cost with parsing, invocation checks and replay
in the public implementation.

| Teacher | CPU saved at 25k | Elapsed saved | CPU saved at 37.5k | Elapsed saved |
|---|---:|---:|---:|---:|
| First | 16.46% | 16.68% | 7.13% | 7.61% |
| Second | 21.52% | 21.41% | 12.32% | 12.33% |
| Third | 17.07% | 16.97% | 3.71% | 3.86% |

Savings use medians against independent 25k.
Both budgets fit per order. The caller can now
pass a different surrounding program per example.
No changes to default search or the grader.

See `launch/clpjob.py`, `launch/clpgrid.py`,
`launch/clncheck.py`, `launch/public-callers.sh`,
`public-callers.log`, `clp-frozen.json`,
`clq-frozen.json`, `clr-frozen.json`,
`clp-transfer.json`, `clq-transfer.json` and
`clr-transfer.json`. 2026-12-27 Pacific.

### Can the caller identify the function without a name?

A stable name conveys which lessons belong
together. Can execution replace that advice?
On the same streams strip all names from the
solver input. Try any previous component of
the right argument types, most recent success
first. Accept only by replay. Compare with
a separate memory per surrounding program,
independent search and the named learner.
Share by exact prefix and suffix for the
separate memories. Neither anonymous learner
sees any identifier for the missing function.
Preserve supplied syntax, signature, orders
and budgets. Log the first matching candidate
and audit its earlier occurrence after inference.

* Compare at 25k. Predict the broad memory
  will save CPU and elapsed over independent
  search in every order and the solve rate
  will be within half a point of named reuse
  for each teacher on average. A caller with an
  uninformative suffix could accept an unrelated
  function. Check how often a reused body had
  already answered a request with the same name.
  Check wrong submissions and gains on unseen
  caller shapes for repeated names.
* Test broad reuse at 37.5k too. Require positive
  mean gains on every stream with no increase
  in wrong submissions versus independent 25k,
  under both clocks per order, before pursuing a
  longer search. Use the same paired intervals.
  Broad reuse can connect different names so
  the interval is descriptive for these fixed
  histories. No dev or test. Prefixes `cls`,
  `clt`, `clu`. 2026-12-27 Pacific.

## Reuse survives hiding the names

![Reuse without function names](../reports/learning-value-20261221/repair-without-names.png)

**The student can often identify a useful component
just by running it in its new context.** It received
a partial program, argument types and visible examples.
It used one memory per signature, tried the most recent
success first and searched only after all failed.
The missing function's identity was removed from the
input file. The surrounding code is still given.

| Teacher | Independent | Same surrounding code | Same name | Any name | Reused | Reused body previously seen for this name |
|---|---:|---:|---:|---:|---:|---:|
| First | 67.06% | 67.06% | 69.18% | 69.05% | 62.17% | 72.34% |
| Second | 70.69% | 70.69% | 71.41% | 72.41% | 62.64% | 73.62% |
| Third | 68.44% | 68.44% | 69.48% | 70.81% | 65.04% | 70.62% |

* At 25k the pooled memory passed the screen on
  every stream. It saved 18.08%, 24.96% and 21.15%
  CPU and 18.02%, 24.13% and 20.99% elapsed against
  independent search. With exact surrounding code
  the reuse rates were 5.16%, 3.88% and 4.00%.
  Restricting to new surrounding operations for
  a familiar missing function, pooling gained
  4.06, 2.80 and 4.09 points over independent.
* At 37.5k the pooled memory still saved time
  in every order on both clocks. Gains over 25k
  independent were 3.04 [1.03, 5.30], 2.16 [−0.14,
  4.42] and 2.81 [0.16, 5.64] points. Wrong
  submissions fell from 23.81%, 21.98% and 23.11%
  to 22.75%, 20.26% and 21.19%. Replaying each
  selected implementation in the full program,
  including the grading examples, reproduced the
  grades. Intervals resample hidden functions
  within the fixed histories. The streams overlap.
* This uses a problem set selected for calls to
  learned functions. Many short implementations can
  satisfy different callers. A correct filled program
  need not have recovered the intended function.

See `launch/clsjob.py`, `launch/clsgrid.py`,
`launch/clscheck.py`, `launch/anonymous-callers.sh`,
`anonymous-callers.log`, the anonymized inputs
`clk-nameless.json`, `cln-nameless.json`,
`clo-nameless.json`, and `cls-transfer.json`,
`clt-transfer.json`, `clu-transfer.json`.
Figure from `launch/plot-repair-without-names.py`.
2026-12-27 Pacific.

### Before hiding parts chosen without a learned library

The selection above favors recurrent functions.
Try a teacher that learned prices alone, excluded
training sources, order zero at 100k. Use the same
path from the search whether graded correct or
wrong. Hide a random proper expression with one
or two typed arguments and at least two operations
inside it. Enumerate the same typed patterns as
library induction, require that some argument
depends on a caller input, and sample without
consulting frequency or a library. Keep one problem
per source. Seed 70, presentation orders 71–73.

Compare independent 25k with reuse by signature
at 25k and 37.5k. Compare also to the full
information of a stable name per identical pattern
and the restricted memory by surrounding code.
Count prior sightings of the same hidden expression
and direct reuse across different ones. Audit
the visible program supplied by the teacher and
grade students independently. Report selection losses.

Expect lower hit rates. To recommend broad reuse
on this workload require at least one point over
independent search on average, improvement in
each order, no increase in errors and per-order
savings on both clocks at 25k. Check 37.5k separately
at the same cost ceiling. If both fail, stop before
lengthening search. Still a repair task. No dev
or test. Prefix `clv`. 2026-12-27 Pacific.

## Random holes expose the cost of testing the memory

**A stable name still saves time. Broad reuse passes
the solve test and fails the cost test.** Each row uses
the same teacher trained without a library. Savings
include serving the requests and maintaining memory.

| Memory | Limit | Solved | Wrong | Reused | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 25k | 64.00% | 26.48% | 0.00% | | |
| Exact caller | 25k | 64.13% | 26.35% | 5.78% | 2.08% | 2.99% |
| Same hidden expression | 25k | 65.14% | 25.52% | 31.05% | 13.14% | 13.25% |
| Argument types | 25k | 65.59% | 25.08% | 36.06% | −2.79% | −2.84% |
| Argument types | 37.5k | 66.41% | 25.40% | 36.06% | −15.71% | −15.91% |

* Reuse by signature improved by 1.59 points
  [0.65, 2.63] at 25k, positive in every order.
  At 37.5k the change was 2.41 [1.24, 3.67].
  Stop before longer search. Of the reused
  bodies at 25k, 84.33% had already answered a
  request for the same hidden expression.
* A submitted answer was available for 93.27%
  of training sources. A suitable proper part
  appeared in 36.41%. The native checker admitted
  35.67% of sources, one caller per source,
  covering 25.57% of the requests. The hidden
  expression had occurred earlier in 32.19%.
* The fast check excluded **2.05% of the eligible
  callers**. All their visible examples passed the
  reference interpreter with both the original
  and the extracted code. On the first failing
  example each program used more than the fast
  VM's 2,048 fuel, even before extraction. The
  reference budget here is 100,000. An absent
  fast result can mean a valid program was too
  expensive for this check. The earlier description
  of missing outputs also refers to the fast VM.

See `launch/clvpack.py`, `launch/clvgrid.py`,
`launch/clvcheck.py`, `launch/clsjob.py`,
`hiding-random-code.log`, `clv-map.json`,
`clv-frozen.json`, `clv-transfer.json`,
`launch/clvloss.py`, `launch/clvreasons.py`,
`launch/clvfuel.py`, `clv-exclusion.json`,
`clv-reasons.json` and `clv-fuel.json`.
2026-12-27 Pacific.

### Before rejecting old components on a single example

Repeat the random selection with every eligible
source included, keeping the original draw.
Use the original caller limits for all solvers
and score every request. Also recheck the earlier
teacher exclusions with the reference interpreter.
A fast VM rejection is distinct from an incorrect
implementation.

Compare independent search, named reuse and broad
reuse at 25k. For broad reuse, try testing one
example first when the bank contains alternatives.
Choose the shortest visible pair as in delayed
search. A passing check must still survive full
replay. Require identical answers and cache
decisions to broad reuse, at least 5% lower
median CPU and elapsed than that implementation,
and both clocks covered by independent search
in every order with at least a one point solve
gain. Only if this misses the cost screen,
try the same early rejection with the candidate
loop in native code. Keep search length fixed.
No dev or test. Prefix `clw`. 2026-12-27 Pacific.

## Testing one example first makes broad reuse pay

Restoring every eligible request gives 36.41%
of training sources or 26.11% of requests.
Missing results from the fast VM are included.
All limits are 25k. The named learner receives
an exact code identity. The pooled learner receives
just a partial program, the types and visible answers.

| Memory | Solved | Wrong | Reused | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Independent | 62.69% | 26.12% | 0.00% | | |
| Same hidden expression | 63.81% | 25.19% | 30.22% | 12.78% | 12.61% |
| Argument types | 63.99% | 25.00% | 34.95% | −3.29% | −3.26% |
| Argument types, test one pair first | 63.99% | 25.00% | 34.95% | 2.95% | 2.99% |

The short check preserved every decision and saved
6.04% CPU and 6.06% elapsed over checking all pairs
together. Both clocks fit in each order. Against
starting fresh the solve gain was 1.31 points
[0.32, 2.31] with order changes +1.31, +1.12,
+1.49. Against stable names the 0.19 point difference
[−0.59, 0.95] is uncertain. When names are available,
use them to save time. No further native loop test.

Every early teacher exclusion in the local lesson
study also passed the reference interpreter on
the visible examples, with the original and the
restored code. Every excluded restoration exceeded
the fast VM fuel budget somewhere. The comparison
using all callers is the appropriate result.
See `launch/clwreference.py`, `clw-exclusions.json`,
`launch/clwpack.py`, `launch/clwgrid.py`,
`launch/clwjob.py`, `launch/clwcheck.py`,
`screening-the-repairs.log`, `clw-map.json`,
`clw-frozen.json` and `clw-transfer.json`.
2026-12-27 Pacific.

### Before checking release behavior on random holes

The public version screens only remembered candidates
and reuses the parsed pair. Check independent, named
and pooled reuse on all the same inputs, with the same
decision checks and per-order clock rule. Preserve
the old full-replay policy as a comparator. Stop
before trying longer searches. Prefix `clx`.
2026-12-27 Pacific.

## The public repair solver saves both time and errors

![Full replay versus rejecting an old component on one example first](../reports/learning-value-20261221/checking-remembered-code.png)

All returned programs, work counts, grades and reuse
decisions matched the [random-hole comparison](#testing-one-example-first-makes-broad-reuse-pay).
Stable names saved **12.94% CPU and 13.02% elapsed**
over starting fresh. Without names, checking one
cheap example first saved **4.13% CPU and 4.16%
elapsed**, with savings in each presentation. It
also saved 6.20% CPU and 6.28% elapsed against
running every old candidate on every example.

The anonymous learner solved 63.99% against 62.69%
starting fresh, with 25.00% wrong against 26.12%.
Solves differ by 1.31 points [0.32, 2.31] before
rounding. When a name is available the 63.81%
result is competitive and cheaper. This result
requires partial programs. Ordinary synthesis has
to discover the surrounding computation too.

Use [the worked example](../docs/GUIDE.md#learn-a-missing-function-from-its-callers)
at `c8048ef`. See `launch/clxgrid.py`,
`launch/clxjob.py`, `launch/clxcheck.py`,
`public-anonymous-repair.log`, `clx-frozen.json`,
`clx-transfer.json` and
`launch/plot-checking-remembered-code.py`.
2026-12-27 Pacific.
