# Can invented functions be taught without sending code?

## Before trying to reconstruct an invention, 2026-12-26 Pacific

**Can search itself translate knowledge between learners?**
After solving a problem, a learner can show how one
of its inventions behaves on inputs it makes up.
Another learner can treat the demonstrations as a new
programming problem. Does a useful skill survive this
step? Does the receiver learn a different implementation?
This concerns functions invented from earlier searches,
not the [recovery of predefined actions](traced-recovering-operations.md).

[Iterated learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC2504810/)
suggests that the means of transmission can change
which structures survive. Use a single handoff first.
Compare sending a set of demonstrations to giving the
pupil an opportunity to ask for a [counterexample](https://people.csail.mit.edu/asolar/papers/Solar-LezamaTBSS06.pdf).
Both learners have the same starting operations and
the same semantics of values. The recipient does not
see the definitions to reconstruct, the practice
questions that taught them, or which operations they
used. Their order and argument signatures are public.

* Use the [ungraded 25k learner that defers inventions](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
  Start from order zero in each training fold. It
  exports a ranked library. Generate operands by
  [exploring the machine](traced-learning-without-requests.md),
  using only initial operations. Try small values
  first. Keep separate instruction and assessment
  inputs. Evaluate the same definition on both,
  including failures. No evaluation requests are
  needed to generate examples.
* **Teaching.** For each signature draw up to 256
  distinct argument tuples from the instruction pool.
  Require at least eight successes and two distinct
  results. Start with one demonstration and one with
  a different result. For a static lesson give up to
  12 successful examples in all. For an interactive
  lesson show only the first two. The teacher tests
  the proposed program on its full teaching panel.
  On disagreement where the target succeeds, return
  the first such pair and repeat, up to 12 examples.
  For both methods admit only programs matching every
  successful teaching pair. Record disagreements
  on failures separately. Include a static control
  giving the same number of examples as interaction,
  determined after it ends.
* **Pupil.** Use the base stack expression search,
  equal initial prices, no inventions, no inverse rules
  or task statistics. Generate the first matching body
  only. Charge up to 25k total attempts per invention
  across retries. The proposed body is a new function
  of the declared arguments. Skip malformed, unsupported
  or ungraded attempts explicitly. Replay a separate
  assessment panel from a new exploration seed,
  removing overlaps with the instruction panel. Check
  successful matches and failures with the independent
  interpreter. Finite agreement never proves universal
  equivalence.
* **Decision.** Measure agreement on new successful
  inputs and separately on the entire domain sampled.
  Report coverage of calls in correct archived solutions
  on the corresponding excluded training groups. Count a
  function as recovered only when it passed teaching and
  matches every successful fresh example with the same
  minimum support and variation. Include unchanged
  syntax and effort. For live testing require recovery
  of functions accounting for 70% of those calls and
  at least 95% of admitted definitions with adequate
  assessment to agree there. Prefer an interactive
  lesson if it qualifies and needs fewer demonstrations
  than static with at most five points lower coverage.
* **Next comparison if successful.** Admit on teaching
  data alone. Compare search with the original, recovered
  or absent definitions. Hold the rest of the policy
  fixed to isolate the mechanism. Separately derive
  prices without the source learner's function weights.
  Include both teaching and discovery time against a
  cheaper solver given more search before claiming a
  solve advantage. Register before deployment. No dev
  or locked test. Prefix `xfn` in
  `checkpoints/learning-value-20261221/`.

## First teaching run stopped during independent replay

The searches and the teacher's checks finished. Replaying
a teacher on the larger Python whole-program fuel limit
timed out inside a fold while hashing the operands to
a nested quotation. There are no scores for that run.
See `launch/xfn.py` and `xfn-teaching.log`.

Repeat the same comparison with the Python interpreter
checking a **single call**, the unit actually offered
to the pupil. Apply the native call budget of 2048
and stop at the native bounds on integers, list length,
nesting and expanded size. This is an additional
check on the meaning of a callable operation. It
does not change the eventual grading of submissions.
Keep the process memory and wall limits. Record
disagreements including rejections. Prefix `xfr`.

## The Python check counted unfinished quotation tokens as values

The bounded repeat finished, but the replay adapter
was too strict. Some **identical** teacher and pupil
bodies returning the same answer failed its check.
Replaying the first such disagreement per affected
teacher in the first fold showed that the adapter
applied the evaluation stack height while Python was
still reading a quotation. The ordinary grader accepted
the replay. The native [word interpreter](../experiments/learned_words/vm.hpp)
packs a well-formed quotation into one value before
execution. See `launch/xfr.py`, `xfr-diagnostic.json`,
`xfr-teaching.log`, `launch/xfrdbg.py`, `xfr-debug.log`
and `xfr-trace.json`. Discard those recovery scores.

Repeat unchanged with the height bound checked
after closing the quotation, keeping the other
limits. Check the actual full-program interpreter
independently on each successful native assessment
pair as well. Require the same decisions on the
lessons and the same outcomes from native evaluation.
Use only the corrected checks for the original
decision. Prefix `xfs`.

## A pupil can reconstruct the functions responsible for most later calls

![Learning invented functions through demonstrations](../reports/learning-value-20261221/teaching-a-function.png)

**Interactive lessons recovered 78.12% of functions,
accounting for 90.43% of learned calls in correct
solutions on excluded training groups.** The pupil
used 80.46% fewer demonstrations than the longer
fixed lesson, with similar work in search. With an
equally short fixed lesson the recovered functions
accounted for only 76.14% of calls. There is no solve
or cost advantage established yet.

| Lesson | Admitted | Agree when admitted | Recovered | Later call coverage | Attempt budget used |
|---|---:|---:|---:|---:|---:|
| Ask for counterexamples | 78.47% | 99.56% | 78.12% | 90.43% | 34.69% |
| Fixed | 76.04% | 99.54% | 75.69% | 88.45% | 33.90% |
| Fixed at interactive length | 67.01% | 99.48% | 66.67% | 76.14% | 29.05% |

* **Example.** The teacher used `multiply(2,x)`.
  The pupil returned `add(x,x)`. It also replaced
  `multiply(x,x)` by `square(x)`. Across admitted
  interactive lessons 90.71% of the expression trees
  were identical up to argument order on commutative
  operators. Only 2.65% had shorter executable bodies.
  This is primarily reconstruction in a common language.
* Assessable functions and teachable functions each
  cover 99.65% of the exports. Every admitted function
  had adequate assessment. Agreement on successful
  calls and agreement including failures were equal at
  the precision shown. Coverage weights use archived
  correct solutions, separate from all demonstrations.
  Finite panels test small arguments. Unlike an exact
  proof they can miss a difference on a new input.
* The repeated native lessons and assessment results
  were unchanged. The corrected bounded Python replay
  agreed on successes and failures for teachers and
  accepted proposals, and ordinary full-program grading
  confirmed successful results. See `launch/xfs.py`,
  `xfs-teaching.log`, `xfs-diagnostic.json` and
  `launch/plot-teaching-a-function.py`. Training only,
  order zero across folds. 2026-12-26 Pacific.

## Before deploying the pupil's implementations

Use the live [tune comparison](traced-retiring-functions.md#replacing-unused-operations-loses-answers-on-longer-searches)
with exactly the same 25k practice stream. That
learner exports both the policy learned on primitive
operations and the policy that also knows its new
functions. Teach the functions interactively as
above. Never filter using the fresh assessment or
the upcoming requests. Keep the pupil's first
implementation that passes teaching even when it
differs on other inputs.

* **Transfer only the function by example.** Keep
  the primitive policy. Learn the extra bodies from
  the demonstration channel alone. Give each accepted
  function an initial log score of −6.5 (the ordinary
  default price of 13) plus the average contextual
  score of its pupil-side operations. Normalize over
  all choices. This uses the [inheritance rule](traced-first-prices.md#inheriting-context-gets-close-to-learning-it-from-examples)
  without support counts. The pupil already has the
  primitive policy from the same experience. The only
  *new* information is the ordered lessons and argument
  kinds. This is not transfer to an empty solver.
* **Isolate implementation.** Also give the pupil
  the exact fitted price parameters for accepted
  operations, comparing to the same subset of the
  original code at identical prices. Remove missing
  functions from the normalization. Compare to the
  complete source library and the matching solver
  without extra operations. Verify all action orders,
  replay examples and independently grade every answer.
* Screen at 10k and 100k deployment on training tune.
  Advance the example-only rule first, then the one
  with prices, if average gain over primitive prices
  is at least half a point with positive 4+, no loss
  overall at either cap and at most half a point lost
  on average vs complete original functions. Require
  actual use on correct answers. To count a solve
  improvement include teaching, fitting, practice and
  execution at 100k on held-out training groups.
  Charge the source the same practice to isolate the
  cost of handoff. Compare to primitive prices with
  10%, 25%, 50%, 100% and doubling extra search until
  both clocks cover. Before considering dev require
  at least half a point gain with a positive paired
  95% lower bound and positive 4+ at covered cost
  over three orders. Measure lost or changed answers
  explicitly. Prefix `xft`. 2026-12-26 Pacific.

## Giving advice about when to use an invention changes the result

**The new implementations alone lost to keeping primitive
prices.** With the original usage estimates they gained
0.69 points on average and matched the corresponding
subset of teacher implementations at both caps. Proceed
with the learner that receives prices. Calling this a
benefit of sending examples alone would be misleading.

| Library and source of prices | 10k | 10k 4+ | 100k | 100k 4+ | 100k wrong | Correct with invention at 100k |
|---|---:|---:|---:|---:|---:|---:|
| Primitives only | 68.04% | 53.98% | 71.82% | 61.06% | 20.27% | 0.00% |
| Teacher, full | 69.42% | 55.75% | 72.51% | 62.83% | 19.93% | 30.93% |
| Pupil, inherited estimates | 66.32% | 48.67% | 71.13% | 59.29% | 20.96% | 16.15% |
| Pupil, teacher estimates | 68.73% | 53.98% | 72.51% | 62.83% | 19.93% | 29.90% |
| Teacher subset, teacher estimates | 68.73% | 53.98% | 72.51% | 62.83% | 19.93% | 29.90% |

Training tune. The last column is a share of all
requests. The learner admitted 71.88% of the taught
functions. Repeated the pupil's searches from the
lesson transcripts without loading the teacher. Checked
the teacher's answers to proposed programs, both sets
of weights, identical practice, control paths and
independent grading. The added stage for all variants
cost 3.89 CPU and 1.45 elapsed seconds in this pilot.

See `launch/xftfit.py`, `launch/xftverify.py`,
`launch/xftgrid.py`, `xft-screen.log`, `xft.json` and
`xft-tune.json`. 2026-12-26 Pacific.

### Before the covered comparison

Use the saved full and primitive practice histories
from the [timing comparison](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
They are exactly the same within each training fold
and order. Keep practice charges from that study.
Repeat every deployment. Rotate their order, use
the first median covering both clocks as before,
and also check each presentation order. Charge the
pupil for creating the entire export, including
the comparisons from the same lesson. Measure the
matched teacher subset as an implementation control
only. Use the original teaching inputs for every
order. Replay lessons independently and compare the
outcomes with the earlier teaching test on order zero.
Prefix `xfu`. No dev or locked test.

## The pupil nearly preserves solves but teaching takes time

![Solves and whole job costs for a learned library passed through demonstrations](../reports/learning-value-20261221/learning-from-a-demonstration.png)

The pupil solved **74.83%** of excluded training
requests. Replacing its programs by the teacher's
original implementations of the *same functions*
solved **74.87%**. Expanded programs changed on
6.10% of requests. Only 0.05% changed the sequence
of named actions. The paired difference in solves
was −0.03 points [−0.08, 0.00]. The whole original
library solved 75.01% with less CPU and elapsed time.

Against primitive prices at 100k, the pupil gained
1.04 points [0.45, 1.65] and 1.26 on 4+. But
teaching cost 11.04 CPU seconds and 4.19 elapsed.
Charging everything reverses the decision.

| Primitive control | Solved | 4+ | Pupil CPU change | Pupil elapsed change |
|---|---:|---:|---:|---:|
| 100k | 73.79% | 58.29% | +3.81% | +12.67% |
| 110k | 73.88% | 58.33% | +0.95% | +10.00% |
| 125k | 74.04% | 58.66% | −3.10% | +6.47% |
| 150k | 74.22% | 59.18% | −8.48% | +0.91% |
| 200k | 74.53% | 59.83% | −17.17% | −7.61% |

The first covering control covered every order.
Against it, **+0.31 points [−0.37, 0.98]** with
−0.28 on 4+ missed the screen. Wrong submissions
did fall from 19.56% to 17.99% (−1.57 points
[−2.29, −0.86]). The pupil gained answers on
1.87% of requests and lost them on 1.56%. It
called a new function on wins accounting for
1.75% of all requests. Intervals pair by generating
program across orders. Deltas use unrounded scores.

The anonymous transcripts reproduced independently,
including the earlier order. The ordinary learners
reproduced their original programs and grades. Both
solvers already shared language, primitive training
and machine. Passing coefficients as well as examples
is substantial advice. Prefer copying the whole
library where possible. No dev run.

See `launch/xfugrid.py`, `launch/xftfit.py`,
`launch/xftverify.py`, `xfu00.json`, `xfu-live.log`
and `xfu-results.json`. 2026-12-27 Pacific.

## Which advice is missing?

Before changing what the teacher sends, 2026-12-27
Pacific. Teaching a function by example while inheriting
prices changes **two** things compared to the successful
rule. All invented calls start with the same prior,
and the response to the question is inherited from
constituent operations. Which, if either, explains
the loss?

* Cross these choices on the same accepted pupil
  programs. Use the uniform prior or the original
  observed counts, crossed with inherited or original
  request weights. The two corners already have
  [tune results](#giving-advice-about-when-to-use-an-invention-changes-the-result).
  Check exact reproduction. Knowing counts needs
  only a scalar per function since the receiver
  knows the base counts. Check an even smaller
  message that just spreads the **total** probability
  of all admitted functions equally. Also try
  counts without any question dependence on new
  calls. Keep the primitive weights in every case.
* Measure solving and invoking a new function on
  a correct answer. Average tune at 10k and 100k.
  Predict counts plus inheritance recover at least
  half the solve gap and beat giving the contextual
  weights alone. To advance as a substitute for
  the whole message require at least half a point
  gain over primitive prices overall, positive 4+
  and no loss above half a point against transmitting
  both estimates. Compare the pooled-mass control
  and no added context the same way. No further live
  trials if even the full message fails to improve
  solves at covered cost and the simpler rule trails
  transferring both on tune. No dev or test. Prefix
  `xfv` in the same directory.

## Both frequency and context matter on tune

| Advice for reconstructed functions | 10k solved | 100k solved | Mean solved | Mean 4+ |
|---|---:|---:|---:|---:|
| No new functions | 68.04% | 71.82% | 69.93% | 57.52% |
| Uniform prior and inherited context | 66.32% | 71.13% | 68.73% | 53.98% |
| Match total mass and inherit context | 67.01% | 71.13% | 69.07% | 54.42% |
| Counts without context | 65.64% | 70.45% | 68.04% | 53.98% |
| Counts and inherited context | 67.01% | 71.82% | 69.42% | 55.31% |
| Uniform prior and teacher context | 66.67% | 71.48% | 69.07% | 55.31% |
| Counts and teacher context | 68.73% | 72.51% | 70.62% | 58.41% |

The uniform prior gave the extra actions 9.40% of
the mass before seeing a question. The teacher gave
them 17.95%. Matching the total alone recovered
little. Sending a count for each function with
inherited context recovered less than half of the
1.89 point gap. It did increase use in correct
answers at 100k from 16.15% to 26.46% of all
requests, still below 29.90% with both kinds of
advice. Neither simple message met the screen.
Choosing *when* to call the new operation remains
an important part of transfer in this experiment.
Both prior comparisons reproduced exactly.

See `launch/xfvgrid.py`, `advice-for-a-function.log`
and `xfv-tune.json`. 2026-12-27 Pacific.

## Before asking several questions of one search

The pupil spent **61.06%** of its attempts on
interactive lessons it never accepted in the first
teaching diagnostic. Can those attempts help with
a different question? When we get to choose the
examples, different functions can often be demonstrated
on the same inputs. Even their first point of
disagreement can coincide. A single search of reachable
values could teach several functions at once.

* Use the **actual** interactive lesson transcripts
  from all orders in the covered comparison. At each
  turn, group pending requests with identical inputs
  within a learner. All use equal costs. For each
  group charge the maximum attempts by any participant,
  instead of their sum. Try both preserving the
  existing internal example order (shortest serialized
  input and output first, stable) and grouping by
  inputs alone. Explicitly check how the implementation
  measures length. Check for a group size limit of
  64. Compare doing the same for the static lessons
  of the initial diagnostic.
* Compute an optimistic CPU opportunity ignoring
  lookup and the need to check multiple targets.
  Also check the effect on elapsed time estimated
  by greedily scheduling groups in descending order
  of size onto eight workers. A long tail of unique
  expensive lessons might prevent sharing from helping
  the entire job. This is a model of the proposal
  work only. No live timing or solve claim.
* Predict 25% fewer total attempts and 10% less
  parallel work for the interactive episodes with
  input-only grouping, averaging over archived
  teachers. Require both before testing live. If
  so, retain the original per-question limits,
  verify full execution on every example, and
  compare against individual search including
  lesson creation and repeated rounds. Prefix
  `xmg` in the same directory. 2026-12-27 Pacific.

## Most proposal attempts can serve more than one lesson

| Lesson | Ordering | Attempts saved | Scheduled work saved |
|---|---|---:|---:|
| Interactive | Current | 51.10% | 26.25% |
| Interactive | Input only | 57.98% | 34.50% |
| Static | Current | 19.62% | 18.89% |
| Static | Input only | 69.81% | 59.10% |

These are **projected** savings from the original
transcripts. The current order sorts by the sum of
the lengths of the two serialized strings. Sorting
by input length and breaking ties lexically makes
more inputs identical. Charging for separate groups
beyond width 64 made no difference. Both interactive
versions pass. Absolute work still differs between
interactive and static lessons.

See `launch/xmg.py`, `xmg-count.log` and
`xmg-results.json`. 2026-12-27 Pacific.

### Before measuring shared search

* Recreate the interactive handoff from scratch for
  every training fold and order, with the same budget
  per lesson. Compare the original implementation
  to a shared enumeration. Group by inputs alone
  at each turn. Check that every transcript, including
  the attempt of each hit, every learned expression
  and every fitted coefficient matches. Charge
  generation, teaching and export. Alternate timing
  order. Include startup with the native build warm.
* Check both total CPU and elapsed and instrument
  proposal time separately. Predict at least 10%
  less CPU for teaching. Prefer this method if CPU
  drops at least 10% and elapsed does not increase.
  If it wins, substitute only the new teaching time
  in the previous whole-job comparison and see
  whether the decision changes. No new deployment
  needed for identical models. Prefix `xmu` in the
  same folder. 2026-12-27 Pacific.

## Shared search saves CPU but teaches at the same pace

| Median cost across orders | Independent | Shared | Change |
|---|---:|---:|---:|
| CPU in proposal calls | 4.82 s | 1.99 s | −58.67% |
| Elapsed in interactive loop | 1.35 s | 1.32 s | −2.14% |
| CPU for complete teaching | 10.80 s | 5.58 s | −48.31% |
| Elapsed for complete teaching | 4.12 s | 4.07 s | −1.09% |
| Whole-job CPU | 185.42 s | 180.25 s | −2.79% |
| Whole-job elapsed | 31.98 s | 31.96 s | −0.06% |

All attempts matched the projection. All original
lesson transcripts and exported models reproduced,
including programs, prices and weights. The shared
search uses one enumeration per input group. Each
evaluation eliminates incompatible targets until it
establishes a complete match or no target remains.
A hit for one target can still be an operand in
another solution. Each question keeps its own limit.

The timing comparison includes a change in scheduling.
Independent workers receive whole lessons and check
proposals. With sharing the parent checks them and
dispatches only current examples to workers. Startup,
example construction, communication and export still
matter. Elapsed time in one order rose by 0.19%.
Keep the technique for CPU savings. Treat the elapsed
difference as negligible. Both methods still require
the 200k control, so the earlier decision stands.
The whole-job rows reuse the original deployments.

See `launch/multicall.py`, `launch/multi-src/traced_fragments/search.cpp`,
`launch/xmufit.py`, `launch/xmugrid.py`,
`multigoal-handoff.log` and `xmu-results.json`.
2026-12-27 Pacific.

## Can one learner teach another that lacks its operations?

The [reduced language](traced-recovering-operations.md#rebuilding-familiar-operations-leaves-a-large-gap)
lost 20.59% of its choices. Independent practice
recovered only part of their behavior. What if it
could consult an experienced solver that still had
access to them? A strong form of transfer would
recover behavior that **uses** a lesson to learn
a later lesson, then use that new knowledge on
unseen requests.

* Use the archived learners in that comparison.
  Both started from uniform prices and practised
  at 25k on the same visible requests with anonymous
  relation features, no joins and no grades. The
  donor has the original choices. The receiver gets
  the reduced menu and the fitted policy for the
  common actions. It receives **no practice requests
  or trajectories**, implementation of missing
  choices, saved reconstructions or source code for
  inventions. It still has the same underlying VM.
  The removed operations were chosen for apparent
  recoverability, a favorable setting for teaching.
* The donor can demonstrate each additional choice
  and send its input signature and learned price
  parameters. Teach the missing original operations
  first, then the donor's learned library. Use
  interactive lessons as above, the same generated
  arguments and 25k limit. Preserve the teacher's
  ordering within each kind of lesson. Use a common
  price of 11 in synthesis, even for a recovered
  call. No commutativity metadata for a new call.
  Expand each reconstruction to actual code before
  deployment. Keep the checks on separate fresh
  arguments out of all learning and selection.
* Compare transferring common prices alone, also
  teaching missing operations, teaching both kinds
  in isolation and **teaching in sequence** with
  the recovered operations available when learning
  the inventions. Also measure independent practice
  by the reduced and the full learner. Normalize the
  transferred log priors over the available choices
  without changing the fitted weights. Measure lesson
  acceptance, agreement on fresh valid inputs, use
  in new correct programs and calls that actually
  depend on an earlier lesson. Confirm anonymous
  lesson replay, availability and full grading.
* Predict a gain of two points over independent
  reduced practice at 100k on tune and at least half
  the gap to the full teacher closed. Require both,
  positive 4+, a gain over common prices and actual
  use of the new calls before trying excluded groups.
  Check 10k too. To claim that the earlier lessons
  enable later ones require more correct recoveries
  of inventions, including some dependent on the
  new calls, than when teaching in isolation. To
  claim a solve gain from the sequence itself require
  at least half a point over isolation averaged over
  both limits. Prefer the simpler parallel version
  without that gain.
* Charge the **full** original practice bill to the
  transfer plus handoff and actual deployment. Match
  CPU and elapsed against independent practice by
  increasing the latter by 10%, 25%, 50%, 100% and
  doubling until both cover. Keep creation of the
  two test languages outside both bills. Continue
  only with positive gains at covered cost. No dev
  or locked test. Prefix `xbc` in the same directory.
  2026-12-27 Pacific.

## Earlier lessons help the pupil learn later ones

When the receiver could use recovered actions, **79.17%**
of inventions matched on fresh valid arguments, up from
71.88% when each lesson stood alone. In both settings
95.24% of missing original actions matched. Agreement
means the teacher's valid outputs on a separate usable
panel, with the denominator including every lesson. The
pupil may compute something else outside that domain.

* **25.00%** of all inventions were recovered using
  an earlier lesson. For example the pupil first
  learned to multiply by forming a pair and taking
  its product, and to increment by subtracting −1. With
  them it could reconstruct `x × y + 1`, which it
  failed to reconstruct directly. On 8.93% of all
  tune requests at 100k the pupil used a dependent
  invention in a correct answer.
* Better acquisition did **not** give a clear solve
  gain from teaching in sequence. The single shared
  enumeration per group of lessons passes the screen
  and is simpler. It closes 75.00% of the gap at
  100k and leads by 1.72 points at the first covering
  independent control (200k), with 23.58% less CPU
  and 5.54% less elapsed. It trails on 4+ at that
  larger comparison limit. Teaching just the missing
  operations also passes. In each case we charged
  the full cost of donor practice.

| Solver | Solve 10k | Solve 100k | 4+ 100k | Wrong 100k |
|---|---:|---:|---:|---:|
| Independent with fewer choices | 53.95% | 64.26% | 54.87% | 15.46% |
| Transfer shared prices | 44.67% | 55.67% | 51.33% | 18.21% |
| Also teach missing operations | 56.01% | 67.70% | 57.52% | 15.81% |
| Also teach inventions independently | 58.76% | 68.38% | 58.41% | 15.46% |
| Teach inventions using earlier lessons | 58.08% | 68.38% | 58.41% | 15.12% |
| Original teacher | 59.11% | 69.76% | 60.18% | 15.12% |

A check stopped before deployment. It assumed even
a rejected proposal would replay once expanded.
The first proposal for counting bits ran out of
fuel as a single new call. The two visible inputs
needed 2,277 and 2,275 fuel against 2,048. Component
calls each get their own budget during search.
The learner had already rejected that proposal.
Corrected the check, kept completed lesson exports
and verified all transcripts, advice and grades.
No limit change.

See `launch/xbcfit.py`, `launch/xbcgrid.py`,
`xbc-live.log`, `launch/xbcinspect.py`, `xbc-inspect.log`,
`launch/xbcverify.py`, `xbc-recheck.log` and
`xbc-tune.json`. 2026-12-27 Pacific.

### Before comparing on excluded training groups

Train both languages afresh on complementary sources.
Vary practice order as in the earlier studies. Keep
lesson arguments and the language split fixed. Score
100k on the excluded sources. Compare the receiver
taught **in parallel** with its own independent 25k
practice in the reduced language, and with the full
teacher. Charge the original practice, handoff and
deployment. Recheck transfer of common prices and
teaching only missing primitives. Keep the sequential
case to check how many new functions can be learned
and used. The archive of missing methods is for
defining the language split only.

* Compare at equal limits, then give the independent
  learner 10%, 25%, 50%, 100% and doubling extra
  deployment until both median clocks cover all
  handoffs. Use the first covering cap for each.
  Check per-order coverage and pair by generating
  program across orders. Require a point advantage,
  a positive 95% lower bound, positive 4+ and actual
  use for an improvement. Also measure the fraction
  of the original gap closed at equal limit. For the
  gap to the teacher check whether the parallel
  pupil is within a point at the lower confidence
  bound. Keep errors separate.
* Does demonstrating inventions help over teaching
  just the missing actions? Give the latter extra
  deployment by the same schedule until it covers
  the two teaching methods. Require half a point
  and a positive lower bound over that control with
  the same 4+ criterion to credit the inventions.
  No dev or locked test. Prefix `xbd` in the same
  directory. 2026-12-27 Pacific.

## A smaller language recovers most of the gap to the teacher

**Direct teaching closed 80.99% of the gap** on
excluded training groups at the same deployment
limit. The pupil solved **68.00%** against 68.37%
for the original teacher, −0.37 points [−0.83,
0.06]. This clears the one-point tolerance. It
takes 11.11% more CPU and 27.53% more elapsed.
The evidence for a solve improvement at covered
cost falls short.

The original teacher practised with 25k attempts on
each visible request. The independent pupil did the
same, starting with 20.59% fewer choices. The pupils
that learned from the teacher received only examples,
argument types and fitted action prices, including
context weights. We paid for the teacher, generating
examples, learning from them and deployment. All
solvers use the same VM and anonymous input features.
Each removed operation already had an apparent
alternative on generated examples. This is a favorable
test of rebuilding missing tools.

![What makes a library portable](../reports/learning-value-20261221/learning-on-a-smaller-machine.png)

* Independent practice in the reduced language
  reached 66.41% at 100k. Direct teaching gained
  1.59 points [0.63, 2.57] but added 10.15% elapsed.
  Independent practice with 150k was the first
  to cover both clocks. It reached 67.40%.
  **+0.60 [−0.34, 1.55]** and +0.14 on 4+ with
  19.02% less CPU and 3.56% less elapsed misses the
  improvement criterion. Changes by order were
  +0.73, +0.34 and +0.73 at covered cost. Wrong
  answers fell from 15.41% to 14.68%.
* Transferring only prices for shared choices
  reached 59.73%. Also teaching missing original
  operations reached 67.01%, +0.37 [−0.67, 1.43]
  against independent practice with 110k. Teaching
  inventions directly in addition gained 0.99 points
  [0.36, 1.63] at 100k, including +1.64 on 4+.
  Giving the learner without inventions 125k bought
  67.51%. The gain shrinks to +0.49 [−0.18, 1.15].
  The two median comparisons overspent elapsed
  time in one order by 1.19% and 0.09% respectively.
* Allowing learned operations in later lessons
  raised recovery on fresh inputs from 73.65% to
  78.31% of inventions. Of all inventions, 27.03%
  passed that check and used an earlier lesson.
  Correct answers using these later calls occurred
  on 7.48% of requests, counting calls learned
  with an earlier lesson before fresh testing.
  But the solve difference vs learning them in
  parallel was just +0.10 [−0.16, 0.38]. Against
  the 125k learner with only original operations it
  was +0.58 [−0.10, 1.28]. Both comparisons against
  150k independent practice fit in every order.

These are 95% paired intervals by generating program,
keeping practice orders together. No dev or locked
test. Where the original solver is available, keep it.

### An earlier lesson unlocks a more general implementation

![Specializing a learned function](../reports/learning-value-20261221/using-an-earlier-lesson.png)

The teacher used its shortcut for `8x + 1`. Neither
pupil could synthesize that shortcut from its
examples. But the pupil that learned to multiply
and increment first could then learn `xy + 1`.
On an excluded request it set the second argument
to eight. The direct pupil, the one taught only
original operations and independent practice all
left this request unanswered at 100k. The same
decisions occurred in every order. The computation
itself appeared during practice. This illustrates
different ways of representing it.

The figure script checks the lesson trajectories,
action paths and decisions in each order. See
`launch/plot-using-an-earlier-lesson.py`.
All learning histories, weights, examples and final
grades were checked. See `launch/xbdgrid.py`,
`launch/xbcfit.py`, `launch/xbcverify.py`,
`xbd-live.log` and `xbd-results.json`.
2026-12-27 Pacific.

## Can the pupil choose its own lesson order?

[Teaching the missing operations first](#earlier-lessons-help-the-pupil-learn-later-ones)
gave the pupil a way to multiply, then a way to
learn `x × y + 1`. Could the pupil discover an order
for itself? [Playgol](https://arxiv.org/abs/1904.08993)
builds up knowledge by first solving its own tasks.
Here the teacher supplies a shuffled collection of
functions it would like the pupil to learn, with
demonstrations as before. The pupil sees no ranking
of basic versus advanced lessons. The budget is the
same per question.

* Use the original training tune donor and reduced
  machine, lesson arguments and fresh tests. Shuffle
  all missing actions and inventions together. Offer
  every question up to 2k attempts. **Make every
  answer that passes teaching available for the next
  round.** Revisit unresolved questions at a cumulative
  7k and finally 25k, counting all previous attempts
  and keeping every example shown. Stop on a teaching
  success, an expanded proposal that fails to execute
  or reaching the usual lesson limit while still wrong.
  Reconsider exhaustion in each new round.
  Keep all attempts at equal prices.
  Restore the original order for deployment to compare
  at the same tie breaking rule.
* Compare with identical restarts without reuse, and
  with the 25k continuous and hand-staged comparisons
  above. As a diagnostic, allow reuse of earlier
  recovered **original operations only**. This
  control knows the original partition. Check the
  policy learned only after the last round. Reproduce
  every search round from its transcript with the
  ordinary solver. Use fresh tests only for analysis.
* Predict five points of additional recovery on
  inventions over continuous direct teaching, and
  positive over the restart control. Require both,
  at most a two-point fall on original choices and
  agreement on fresh arguments for at least 98% of
  accepted functions. To credit successive invention
  over the original operations require a positive gain
  over the privileged control and successful reuse
  of earlier inventions in later ones, counting direct
  copies separately.
* If this works, compare 10k and 100k deployment on
  tune, as above. Keep all attempts and costs. Require
  a half-point gain on average over direct teaching,
  no more than half a point lost at either limit and
  a positive change on 4+ to continue to new sources
  for a solve claim. A recovery-only result merits
  checking the cheaper acquisition question if CPU
  or elapsed drops 15% without increasing the other
  by more than 5%. Prefix `xbe`. No dev or locked
  test. 2026-12-27 Pacific.

## The order arises on its own, with a cost in competition

A learner starting without multiplication discovered
how to double by pairing a value with itself and
summing. In the next round it learned to quadruple
by doubling twice. Then it learned to triple by
subtracting the input from its quadruple, and to
multiply by eight by applying a further doubling.
It combined increment and quadrupling to get
`4 × (x + 1)`. The teacher presented these functions
in shuffled order as separate example problems.
The learner discovered their implementations and
links. All of these matched on fresh arguments.

| Reuse in a later round | Original choices recovered | Inventions at 2k | At 7k | At 25k | CPU to teach | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| None | 95.24% | 28.12% | 48.96% | 69.79% | 2.95 s | 1.92 s |
| Only original actions | 95.24% | 28.12% | 38.54% | 76.04% | 2.90 s | 1.86 s |
| Everything | 92.86% | 28.12% | 44.79% | 71.88% | 2.82 s | 1.90 s |

* Comparisons use the same assignments and cumulative
  limits. With reuse, 13.54% of inventions passed on
  fresh arguments using an earlier invention in a new
  computation. None of those were just direct copies.
  Dependencies reaching back through both earlier
  rounds appeared in 4.17% of inventions that way.
  Across all lessons, 99.08% of accepted answers
  passed on fresh arguments.
* **No overall gain over continuous teaching.** Direct
  25k teaching obtained 71.88% recovery on inventions
  and 95.24% on original actions. Giving the learner
  more choices cost it some of the earlier matches.
  Knowing the partition and teaching all the missing
  actions first reached 79.17% of inventions. The
  automatic order missed both recovery thresholds.
  No new deployments. We used the same teacher
  as in the training tune comparison. All requests in
  this diagnostic were generated by the teacher.

Each round replayed from the displayed examples,
including earlier attempts and checks of expanded
proposals. See `launch/xbefit.py`, `launch/xbegrid.py`,
`xbe-live.log`, `xbe-reuse.json` and `xbe-tune.json`.
2026-12-27 Pacific.

## Did an earlier invention make a later lesson possible?

Before intervening in the curriculum, 2026-12-27
Pacific. We can now test a form of [dependence](traced-inventing-small-functions.md#do-new-inventions-actually-descend-from-earlier-ones)
in a smaller controlled setting. Calling an earlier
invention in a solution tells us little about whether
the learner could have managed without it. For
instance, without any transfer between rounds it
could still learn to multiply by eight.

* Select every successful reconstruction of an
  invention on fresh inputs that uses a different
  previously taught invention, excluding direct
  copies. For each used invention retest that
  **one lesson** from the very beginning without
  that choice. Freeze all the other lessons as
  recorded, including the bodies of any later
  operations. Keep the same caps and protocol for
  asking for counterexamples. Repeat with all such
  direct dependencies removed together. Check
  ordinary replay against every original trajectory.
* As a control withdraw another earlier invention
  with the same argument types, prioritizing the
  same round. Average over every qualifying control.
  Exclude choices actually used in the final solution.
  Keep the method independent of names and price
  differences. Count loss of agreement on fresh
  arguments at the original budget. Measure **rescue**
  with a fresh 25k search on the final reduced
  vocabulary as a sensitivity. The target and earlier
  choices remain fixed.
* Predict that withholding a used invention loses
  at least 20 points more than withholding a control
  among matched pairs. Require matches for at least
  half of the pairs. In particular, check whether
  `4 × (x + 1)` depends on direct access to the
  quadrupling operation, and whether that operation's
  acquisition depended on doubling. This is an
  after-the-fact probe of **necessity for a lesson
  at a particular budget** among chosen successes.
  No net solve or time claim. No new external tasks,
  dev or test. Prefix `xbf` in the same directory.

## Some lessons depend on the earlier function

![Replaying the construction of quadrupling and later lessons](../reports/learning-value-20261221/withdrawing-a-lesson.png)

**Corrected on 2026-12-27 Pacific.** The original
removal test could put the answer back into its own
menu if a lesson slipped into a later round. That
lowered the measured loss from 42.86% to 35.71%.
We withdrew the original rates. We now omit the
target action from every menu, check the actions
against that omission and repeat every intervention,
matched control and retry. Original unaltered lessons
still replay exactly. The original artifacts
`launch/xbf.py`, `xbf-results.json`, `launch/xbg.py`
and `xbg-results.json` remain for audit.

**Taking away a function sometimes stops the pupil
learning the next one.** Among direct calls from
one successful invention to another, the later
lesson failed 42.86% of the time when the earlier
choice was removed. Removing another available
invention of the same argument types from the same
round lost 0.00%. Every tested link had a match.
With a new 25k search on the final reduced menu,
28.57% remained lost, against 0.00% in the controls.
Withdrawing all directly used **inventions** together
for each such lesson lost 46.15% of those lessons,
or 30.77% after the fresh search.

* Removing quadrupling stopped the pupil from learning
  `4 × (x + 1)` even on the retry. Both tripling and
  multiplying by eight depended on quadrupling at
  the original budget, but the retry recovered them.
* Removing doubling seemed to leave quadrupling
  unaffected. The teacher had two separate descriptions
  for doubling, `2 × x` and `x + x`. The pupil had
  implemented both with the **same** program. It called
  the other name twice.

This tests direct access with other definitions frozen.
It selects lessons that had already succeeded and used
the operation. It says little about the average payoff
from a larger vocabulary. See `launch/xbj.py`,
`xbj-lesson.log` and `xbj-results.json` alongside the
teaching runs. 2026-12-27 Pacific.

### Before removing both names

Recheck quadrupling alone, removing both first-round
doubling names simultaneously. Remove the first name
and each other unused unary invention of the same
signature from that round in turn as a control.
I expect removing both names to prevent success in
the second round. Report whether a longer search in
the third round or the 25k retry can recover it.
This is a diagnostic prompted by inspecting the actual
alternative solution. Prefix `xbg`, 2026-12-27 Pacific.

### Without either name, quadrupling arrives later

**Both names mattered to the timing.** With neither
version of doubling, quadrupling missed the second
round. Keeping the second name and removing each
other matching invention in turn alongside the first
name preserved the second-round success in 100.00%
of controls.

The corrected learner got there in the third round.
It composed `2x + 1` with `2x − 1` and subtracted one.
The resulting program computes `2(2x + 1) − 1 − 1`.
**Both** helpers still used doubling internally. They
were held fixed by this intervention. In the discarded
first run, the third round called quadrupling itself.
See `launch/xbk.py`, `xbk-lesson.log` and
`xbk-results.json`. 2026-12-27 Pacific.

### Before repeating the whole course without a lesson

Now suppress the two doubling operations when adding
new calls **throughout** learning. Repeat all subsequent
searches and let every definition change. Keep the
demonstrations and original request order fixed.
Compare to removing just the first name and to
removing the first with each matched control as above.
Also try suppressing quadrupling alone. Let the
learner solve a suppressed lesson but prevent using
it as an action in any later round.

* Predict loss of the later `4(x + 1)` lesson with
  both doublings suppressed and with quadrupling
  suppressed, relative to 100% success in the
  matched controls. Expect fewer correct inventions
  in aggregate. Check which additional inventions
  disappear, change rounds or become possible.
  Keep all gains as well as losses. Use the original
  unseen arguments and the original 25k cumulative
  limit. Only allow calls to unsuppressed earlier
  lessons that have been learned in that run. Repeat
  the baseline from scratch and check it matches.
  Prefix `xbl`, 2026-12-27 Pacific.

## Losing doubling changes what the pupil can invent

**A later invention can depend on a learned function
even when a local removal test suggests a workaround.**
Without either name for doubling available to later
lessons, the learner failed to recover quadrupling,
tripling, multiplying by eight, `2x − 1` and
`4(x + 1)`. Removing just the first name left all
successful inventions and their rounds unchanged.
Removing quadrupling as an available action left the
pupil able to learn quadrupling itself but cost it
tripling, multiplying by eight and `4(x + 1)`.

| Choices suppressed after learning | Inventions recovered by 7k | By 25k |
|---|---:|---:|
| Nothing | 44.79% | 71.88% |
| First name for doubling | 44.79% | 71.88% |
| Both names | 41.67% | 68.75% |
| Quadrupling | 44.79% | 68.75% |

* Removing the first name plus another matched choice
  preserved `4(x + 1)` in 100.00% of the controls.
  Mean final recovery was 72.62%, ranging from
  71.88% to 72.92%.
* With both doublings suppressed, the pupil did
  recover `2x + 1` in the last round by constructing
  the pair `[x, 1]` and summing its running totals,
  `x` and `x + 1`. More space in the search also
  let it count list elements above a threshold and
  recover `x − (y mod x)` up to argument order.
  This is why gross losses overstate net losses.
* Each compared course rebuilt its own choices from
  scratch and reproduced every trajectory in an
  independent single-lesson solver. The unchanged
  course matched the original archive. Each rate
  requires agreement on fresh valid inputs. This
  controlled example is about transmission within
  a curriculum, with no claim about overall task
  improvement. See `launch/xbl.py`, `xbl-reteach.log`
  and `xbl-results.json`. 2026-12-27 Pacific.

## Can earlier lessons teach the learner how to search?

We observed [genuine chains of dependencies](#losing-doubling-changes-what-the-pupil-can-invent)
on individual lessons. But [learning everything
at the same price](#the-order-arises-on-its-own-with-a-cost-in-competition)
caused competition for a fixed number of attempts.
[Forgetting](https://arxiv.org/abs/1911.06643)
is one approach to an overgrown library. Try
**learning which actions to try first** during
acquisition itself. Is the information in an earlier
lesson mainly the new computation or the evidence
about useful pieces of other computations?

* Reuse the shuffled teaching protocol (2k, 7k, 25k
  cumulative, always carrying earlier failures forward).
  Learn action frequencies from the final proofs of
  all accepted lessons so far, as written including
  calls to earlier answers. Add one count to each
  available operation. Newly solved lessons added to
  the next round start with this count too. Use twice
  negative log probability rounded as usual. In the
  first round all prices remain equal. The pupil sees
  no teaching implementations or practice problems.
* Also try the donor's marginal prices among
  available actions from the start. These are already
  transferred for deployment. For both rules compare
  to the same calculation **without adding new calls**
  and to permuting the price advice within signature
  including new calls. Replay with the single-goal
  solver. Recheck the uniform controls, independent
  fresh arguments, cost and calls to acquired functions.
  Synthesis prices are temporary. Restore the donor
  prices and original ordering at deployment as before.
* I expect the teacher's frequencies to help most.
  To claim better acquisition require five points or
  more on the inventions over direct continuous
  teaching and the corresponding uniform control,
  no loss exceeding two points on original actions,
  fresh confirmation of at least 98% of accepted
  functions and a gain over the permuted rule.
  To credit new functions beyond a price change
  require at least two further points over the
  corresponding frequencies alone, and new calls
  inside confirmed solutions.
* For methods clearing the acquisition screen, test
  the final pupils against direct teaching at 10k
  and 100k tune search, with all grades audited.
  Only try source exclusions for a half-point mean
  gain with improved 4+, and at most half a point lost
  at either limit. Check elapsed and CPU including
  the teacher, the transfer and deployment. No dev
  or locked test. Prefix `xbp`. 2026-12-27 Pacific.

## The pupil learns more by counting what worked

**Counting the actions in successful lessons raised
recovery of inventions from 71.88% to 85.42%.**
It reached **90.62%** when the pupil could call
earlier solutions as well. The teacher supplied only
examples, argument signatures and counterexamples
during these lessons. Using its prices to learn the
lessons gave up too many original operations.

| During instruction | At 2k | At 7k | At 25k | Original operations at 25k |
|---|---:|---:|---:|---:|
| Restarts only | 28.12% | 48.96% | 69.79% | 95.24% |
| Add earlier calls | 28.12% | 44.79% | 71.88% | 92.86% |
| Count uses | 28.12% | 63.54% | 85.42% | 95.24% |
| Count and add calls | 28.12% | 65.62% | 90.62% | 95.24% |
| Shuffle counts | 28.12% | 48.96% | 65.62% | 90.48% |
| Shuffle counts and add calls | 28.12% | 46.88% | 73.96% | 90.48% |
| Teacher prices | 65.62% | 72.92% | 84.38% | 85.71% |
| Teacher prices and add calls | 65.62% | 81.25% | 89.58% | 80.95% |
| Shuffle teacher prices | 18.75% | 43.75% | 62.50% | 83.33% |
| Shuffle teacher prices and add calls | 18.75% | 36.46% | 71.88% | 85.71% |

The first three columns measure recovery on fresh
arguments of the teacher's inventions. Counts and
calls gained 5.21 points over counts alone. Of
all inventions, 20.83% passed using a new computation
that called an earlier invention. 99.22% of accepted
functions passed on fresh arguments. Direct continuous
teaching at 25k recovered 71.88% of inventions,
95.24% of original operations. Counting with reuse
needed 21.42% fewer attempts summed over lessons.
With sharing, extra rounds and pool startup it cost
5.87% more CPU and 6.02% more elapsed to teach.

**The extra skills did not pay on tune.** At 10k,
direct teaching, counting and counting with reuse
achieved 58.76%, 58.08% and 57.39%. At 100k those
were 68.38%, 67.35% and 67.35%, with 58.41%, 57.52%
and 57.52% at 4+. For counting with reuse the whole
100k job used 0.78% less CPU and 0.66% more elapsed.
On inspection, 80.00% of the lost correct answers
at 100k had used the old pupil's reconstruction
of `take`. The new pupil missed it. Average recovery
can hide losing a useful tool. This is an association.
No deployment on excluded groups for this rule.

Replayed ordinary search at every step and regraded
the deployments. See `launch/xbpfit.py`,
`launch/xbpgrid.py`, `xbp-live.log`,
`learning-during-lessons.log` and `xbp-tune.json`.
2026-12-27 Pacific.

### Before checking acquisition across teachers

Does the result repeat for different demonstrations
and **different inventions**? This tests learning
functions alone. No deployment, no held-out task
search. Use fresh teaching and assessment panels
for seeds 41, 42 and 43 for the same teacher, plus
the 25k ungraded teachers trained with backward
steps on mine in orders zero through two respectively.
These use the same underlying machine and primitive
actions. The different instructors can invent some
of the same functions.

Repeat direct continuous learning, restarts only,
restarts with new calls, counting alone and counting
with new calls. Same cumulative budget. Verify with
the ordinary solver. Compare recovery on fresh
arguments, actual reuse of previous inventions,
logical attempts and both clocks. Check agreement
with the direct learner from the first teacher on
the original panel. Expect the counting and reuse
advantage over direct teaching to exceed five points
in both teacher groups on average, with at most a
two-point loss on original operations and at least
98% agreement among accepted lessons. Credit new
calls separately for a further two points over
counting alone in both groups. Do not treat related
lessons or overlapping libraries as independent.
Prefix `xbr`. 2026-12-27 Pacific.

## More inventions recovered with every new teacher

![Recovery on fresh arguments by source of feedback and actions](../reports/learning-value-20261221/how-lessons-help.png)

**The recovery advantage repeated. The reliability
threshold did not always hold.** The same teacher
with new examples gave 72.22% with direct teaching,
86.81% counting uses and 90.62% counting and calling
earlier solutions. Different teachers gave 50.69%,
71.53% and 76.74%. Counting with calls came out ahead
in every comparison to counting alone and to direct
teaching. Calls added 3.82 and 5.21 points by the
two averages. All groups use the same VM. Lessons and
examples overlap between comparisons.

* Recovery of original actions with direct teaching
  and with counts plus calls was 92.86% in both
  groups. Of all inventions, 21.53% and 28.82%
  passed with a new use of an earlier invention.
  Among all accepted functions, confirmation was
  97.95% and 98.56% for counting with reuse, compared
  to 98.19% and 98.15% for direct teaching. The
  original group's 97.95% misses 98% by a narrow
  margin. Counting alone passed at 98.15% and 98.21%.
* Attempts summed across lessons fell 26.82% and
  24.39%. Sharing one search between lessons with
  identical examples on the input side left just
  6.59% and 0.36% less work by attempts actually
  executed. In that implementation, counting and
  adding calls cost 9.74% and 5.55% more median CPU,
  4.74% and 5.21% more elapsed compared with direct.
  These are teaching costs. This study used
  generated arguments only.

The direct control matched the original teaching
record. Replayed every lesson independently.
See `launch/xbrfit.py`, `launch/xbrgrid.py`,
`xbr-live.log`, `acquisition-with-new-teachers.log`
and `xbr-results.json`. 2026-12-27 Pacific.

An additional Python execution check reproduced
the valid **and** invalid outcomes on fresh
arguments. Every accepted function for direct
teaching, counting and counting with calls had
enough fresh tests. The failures above are actual
contradictions. Also, in 3.89% and 1.76% of accepted
functions with counting and reuse the pupil returned
a value where the teacher did not on at least one
test. That behavior is outside the success criterion.
See `launch/xbrcheck.py`, `xbr-check.json`
and `xbr-grades.log`. The outer launcher reported
a termination signal. The capped worker exited
successfully, with a complete record and all input
digests checked.

### Before reproducing the course with the ordinary solver

Is this useful without a special search engine?
Expose a small Python interface accepting ordered
examples plus a name and argument signature per
lesson. Initial demonstrations and answers to
counterexamples come from these examples. The
solver gets no other information about the target.

* Repeat direct, counts alone and counts with new
  calls on the same instructors and panels with
  the ordinary serial solver. Require equality of
  earlier programs, actions, attempt charges, examples
  revealed and grades. Test a fresh call to the
  returned code. Preserve the 25k total allowance.
* Measure fresh processes including startup, donor
  loading, demonstration generation and all teaching.
  The teachers already exist in every comparison.
  Keep scoring out of the learning clock. Within
  each group, if the direct 25k baseline costs less
  than either learner on either median clock, also
  try 30k, 40k, 50k, 75k, 100k then double it until
  direct covers both medians. Use the first covering
  control for each comparison. Similarly give the
  counts-only learner extra work in the last round
  if needed to cover the learner with calls.
* I expect the serial solver to show the savings
  from fewer attempts. The acquisition goals are
  five points over direct and two over counting
  alone on inventions, with no more than two lost
  on original actions at covered cost in each group.
  Report confirmation among accepted functions
  separately including the earlier miss against
  98%. No claim of improving deployed solves or
  cutting the cost of the shared search. No dev,
  test or deployment. Prefix `xbs`, 2026-12-27 Pacific.

## The ordinary solver learns the same functions and saves work

The [public interface](../experiments/traced_fragments/teach.py)
reproduced every program, action sequence, attempt charge,
revealed example and grade from the corresponding shared
search. [Run a small example](../docs/GUIDE.md#teach-functions-from-examples).
No teacher implementation is passed to `teach`.

| Teacher | During instruction | Inventions recovered | Original actions | CPU | Elapsed |
|---|---|---:|---:|---:|---:|
| Original | Direct | 72.22% | 92.86% | 3.04 s | 3.14 s |
| Original | Count | 86.81% | 93.65% | 2.74 s | 2.84 s |
| Original | Count and call | 90.62% | 92.86% | 2.64 s | 2.72 s |
| New | Direct | 50.69% | 92.86% | 3.60 s | 3.72 s |
| New | Count | 71.53% | 96.03% | 3.20 s | 3.30 s |
| New | Count and call | 76.74% | 92.86% | 2.94 s | 3.03 s |

**The earlier attempt savings translate into real time
when running each search separately.** Compared with
direct teaching, counting and using earlier calls saved
13.28% and 18.45% CPU and 13.58% and 18.55% elapsed.
Both costs were lower on every panel against both
controls at the same per-lesson cap. Timings are
medians using an existing instructor, including process
startup and making the examples.

Against counting alone the new teachers gave up 3.17
points of recovery on original operations. This misses
the two-point tolerance even while gaining 5.21 points
on inventions. Also keep the 97.95% confirmation
caveat above. The specialized shared search remains
faster for this collection and didn't show savings from
these rounds. No new deployment comparison.

See `launch/xbsone.py`, `launch/xbsgrid.py`,
`xbs-live.log`, `public-lesson-replay.log` and
`xbs-results.json`. 2026-12-27 Pacific.

## When should a learner return to its original actions?

An operation that helps in one lesson competes for
search time in another. Can a pupil get the benefit
of adding functions **and** the benefit of a small
starting language by switching only when the enlarged
language fails? This uses no annotation of which
lesson teaches a basic skill.

* On the [ordinary serial courses](#the-ordinary-solver-learns-the-same-functions-and-saves-work)
  compare the accepted functions of counting with calls,
  counting without calls and direct search. Look at
  lessons still open after the 25k budget with counting
  and calls. How often did the other learners succeed?
  Use the first answers to the same demonstrations
  and compare confirmation on the disjoint arguments.
  Include wrong answers too. Do not replace an existing
  answer in this estimate.
* Count possible **additional** recoveries as a share
  of all lessons in each class. Estimate the effort to
  replay direct search on just the remaining questions.
  Use archived attempts for all lessons including failures,
  with a common prefix limit for the additional search.
  Use the deepest limit among 2k, 5k, 10k, 15k, 20k
  and 25k that keeps the **total** within the direct
  course, separately for each group of teachers.
  This replay starts the lesson from its initial examples.
  Ignore extra memory and startup here.
* Try a live transfer for a possible two points on the
  missing original operations or five on inventions at
  a covered limit in either group. Otherwise keep the
  existing course. No task deployment, dev or test.
  Prefix `xta`. 2026-12-27 Pacific.

## Returning to the original actions rarely fills the gaps

Open lessons include 4.76% of original actions for
both groups. Open inventions are more common for the
new teachers, 21.18% against 5.21%. Even so, retrying
these with the smaller vocabulary recovers little.

| Teachers | Extra search on open lessons | Limit | Attempts relative to direct | Original gain | Invention gain |
|---|---|---:|---:|---:|---:|
| Original | Direct | 25k | 87.05% | +1.59 points | +1.04 points |
| Original | Counts, no calls | 25k | 87.77% | +0.79 points | +1.04 points |
| New | Direct | 15k | 96.99% | +0.79 points | +0.35 points |
| New | Counts, no calls | 15k | 97.10% | +0.00 points | +1.04 points |

With the original teacher, counts without calls
would also add wrong implementations on 0.79% of
original actions. The other covered estimates added
0.00% errors. At 25k with the new teachers, replaying
counts would add 3.17 points on original operations
and 3.12 on inventions but cost 109.56% of direct
attempts. The counts comparison assumes free access
to the price history of an independently trained
pupil. The table estimates potential gains before
implementation. Stop before a live run. See `launch/xta.py`,
`xta-prefix.log` and `xta-report.json`.
2026-12-27 Pacific.
