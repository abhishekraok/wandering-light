# What can a broken caller teach about a shared function?

## Before asking other callers for evidence

A program found by search may fit a demonstration
and fail on a new input. Imagine knowing the
call tree and which programs use the same
functions, but no function names or intermediate
results. Which part of an apparent failure
should we blame? A wrong caller can make a
[shared menu](traced-learning-shared-choices.md)
eliminate the right function everywhere. Try
sending soft evidence along the calls.

### What the learner knows

* Start with ordinary fixed 100k practice
  (`d28ax0`) on the original mining pool and
  previously used disjoint source folds. Use
  **all** submitted programs with an operation,
  before grading. Supply only types and wiring
  as in the [anonymous tree experiment](traced-learning-coupled-choices.md),
  with one stable random ID per operation.
  No clue that the names are one to one.
* Supply a single pair from the withheld
  **training** examples to illustrate what
  the caller should do. This pair did not
  select the program. It can contradict it.
  Parallel control uses one of the displayed
  pairs, which always agrees with the search
  answer. Choose uniformly with seed 941264.
  Keep all grades, the identity key and other
  examples from the learner. Omit all lessons
  with a single operation for the primary
  trial. Also check using every lesson.
* Use the original 100k match limit on
  applications per lesson. Distinguish no
  possible derivation from unfinished work.
  Neither supplies a vote. Use every completed
  matching derivation in a packed graph.
  Split before passing evidence between callers.

### How the learner assigns credit

Adapt the [sum-product algorithm](https://cba.mit.edu/events/03.11.ASE/docs/Loeliger.pdf)
to the possible executions. Start each ID
uniform over functions of its argument types.
For each site and candidate compute the
probability that the caller succeeds given
that choice, under distributions for the
other sites inferred from **other callers**.
Sum over accepted programs, multiplying
weights along edges. A reverse pass gives
all the conditional probabilities at once.

* Give a candidate likelihood 0.01 plus
  0.99 times that probability. Multiply
  likelihoods over callers. Use eight rounds,
  averaging old and new log messages equally
  after the first. A repeated name is an
  approximation. Treat occurrences as
  independent in the local sum, exclude all
  messages of that caller on the return trip,
  and average its log messages for that name.
  Cycles and the error floor also preclude
  interpreting the result as an exact posterior.
* Compare one pass, no exclusion of the
  caller's own evidence, floors 0.001 and
  0.1, and counting the callers supporting
  each candidate without propagating anything.
  For a hard control apply ordinary constraint
  propagation in input order, discarding an
  inconsistent new constraint and keeping the
  old conclusions. Include reverse order.
  Test messages by exhaustive enumeration on
  small graphs and check constraints against
  the true operations after freezing.

### What would count as learning

On programs from excluded sources, ask if
the learner can identify the operation at
each call and recover the entire program.
Include all submitted programs with calls,
whether correct or wrong, and show verified
programs separately. A top guess uses menu
order to break ties. Report accuracy at
99% confidence and the fraction recovered
without error at that cutoff. Score an
unknown ID as unrecovered. Compare by
generating source.

Expect soft propagation to gain at least
three points in whole program recovery over
one pass and two over both hard orders with
noisy multi-call lessons. Seek at least 98%
call precision on confident guesses. Compare
also to simple support counting before using
the result to teach a solver. Measure the
error rate in the new lessons, the share
leading to contradictions and loss relative
to clean lessons. These are identification
tests. A downstream recommendation needs
search from scratch and measured costs.
No tune, dev or locked test. Prefix `d28ss`.
2026-12-30 Pacific.

## Other callers prevent a mistaken commitment from spreading

![Operation recovery when the demonstration can be wrong](../reports/learning-value-20261221/recovering-a-function-from-conflicting-calls.png)

**Soft evidence recovered 89.84% of whole
programs**, up 10.61 points [8.95, 12.38]
over one pass and 7.09 [5.12, 9.13] over
keeping the first consistent assignments.
But **counting supporting callers recovered
89.22%**, only 0.61 [−1.05, 2.29] behind.
Use counting as a serious control. These
programs have known wiring and shared IDs.
This measures recovery, not solve rate.

* With only multi-operation lessons, 13.13%
  of submitted programs failed the selected
  fresh test. Matching exhausted its limit
  on 7.76%, and 2.59% had no possible
  implementation in the bounded matcher.
  These last two rates average over training
  complements. Neither group contributed
  evidence. An initial audit incorrectly
  assumed that an impossible match always
  indicated a bad submission. Individual
  replay found that 0.06% of all programs
  passed the fresh test but exceeded the
  native fuel allowance on a call. No
  guesses changed.
* Hard propagation rejected 13.59% of the
  remaining callers as contradictory.
  Reversing the order raised that to 22.72%
  and dropped recovery from 82.75% to
  73.37%. On clean examples from search
  both orders recovered 94.14%, ahead of
  90.34% with the soft rule. Applying the
  soft rule on fresh tests and scoring only
  independently verified programs gave 91.49%.
* On fresh multi-call lessons the soft rule
  recovered 95.67% of calls. At 99% belief
  it assigned 91.87% with 100.00% observed
  precision. Counting assigned 73.01% at
  the same observed precision. Each caller
  adds one log unit if the candidate can
  appear at every use separately. The scales
  are arbitrary and the cutoff is not a
  matched comparison. Including the same
  caller's own evidence recovered 89.89%
  of programs. No gain from excluding it.
* Including single-operation lessons raised
  counting to **92.52%** vs **90.17%** for
  soft evidence, a 2.35 point lead [0.96,
  3.78]. With all clean lessons the same
  comparison was 92.57% vs 90.84%. Study
  when a confident implementation is useful
  before paying for a solver.
* Checked complete derivations, message
  derivatives and missing evidence separately.
  Regraded all submitted candidates with
  calls after freezing, including conflicts.
  Intervals pair generating sources and
  hold the observation draw fixed.
  Registration `e91b7938`. 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28ss-key.json`, `d28ss-0-observations.pkl`
and its counterparts, `d28ss-frozen.json`,
`d28ss-results.json`, `d28ss.log`,
`d28sslearn.log`, `d28ssscore.log`,
`d28ssverify.log`. Code under `launch/`
includes `d28ssteach.py`, `d28iftree.cpp`,
`d28sscore.py`, `d28sslearn.py` and
`d28ssverify.py`.

## Before matching how often each learner commits

A fixed error floor makes very specific
lessons difficult to hear. Suppose a
caller works with probability m under
uniformly sampled choices. Even if a site
greatly improves the odds of success, the
other unknown sites may leave that probability
far below 1%. Compare the signal to m.

* Reuse the frozen graphs, treating sites
  as independent in the local sum. Given
  conditional success q and the uniform
  chance m **for that caller**, send
  0.1 + 0.9 q/m. This is a model in which
  a mistaken caller gives the result of a
  random implementation. Use the original
  iterations and exclusion, and compare no
  exclusion. Test one pass as well. Include
  a control with one geometric mean m across
  all lessons and a shuffle of m within call
  count. Check the old fixed floor and simple
  vote count. Add a cheaper baseline that
  ranks by the fraction of feasible choices
  eliminated at each site, giving no weight
  to agreement that was inevitable.
* Compare top guesses as before. Also sort
  calls by the difference between first and
  second log scores, programs by their
  weakest site. Unknowns last, share a
  boundary tie uniformly. Measure precision
  committing on 90% of calls and 80%
  of whole programs for every method. Check
  95% and 90% as well. For the two counting
  methods include normalizing the margin by
  the number of supporting lessons for the
  winner. These compare rankings, without
  a claim that probabilities are calibrated.
* Seek at least two points of whole program
  recovery over both soft and count on
  noisy multi-operation lessons, a gain on
  the comparison including simple lessons
  and no reduction in call precision at
  90%. For a claim about **choosing** which
  programs to trust look for at least 50%
  fewer errors at 90% coverage than either
  counting rule, with at most 1% wrong
  among committed programs. Confirm on
  new draws before a time comparison.
  No deployment grades. Seed 941265.
  Prefix `d28st`, 2026-12-30 Pacific.

## A simple vote recovers more when every program needs a guess

![Matching coverage of inferred implementations](../reports/learning-value-20261221/confidence-from-other-callers.png)

**When forced to guess, count supporting
callers and weight each by the share of
implementations ruled out.** This recovered
90.34% of programs with noisy multi-call
lessons. Counting all callers equally reached
89.22%. With single-operation lessons too
the rates were 92.91% and 92.52%. These
differences are small. A program must get
every operation right.

* Adjusting the evidence for the probability
  of succeeding by chance reached 89.95%,
  +0.11 points [0.00, +0.28] vs the fixed
  floor and −0.39 [−2.01, +1.24] vs weighted
  votes. With the single-operation lessons
  too it fell 2.57 points [1.17, 4.02]
  behind weighted votes.
* **At 90% program coverage** the fixed floor
  reached 97.15%, chance adjustment 97.03%,
  weighted votes 95.80%. The error rate
  missed both targets. At 95% call coverage
  the same rules reached 99.57%, 99.61% and
  98.62%. All three reached at least 99.95%
  at 90% call coverage. A small error rate
  per call can still matter for an entire
  program.
* The two voting rules required support
  at every use within a caller, with weight
  averaged over occurrences for the second.
  Normalizing their margins did not change
  the 90% program result. Checked the original
  guesses and source splits, verified fractional
  ties by a second calculation. The same noisy
  lessons were reused throughout. No follow-up
  on adjusting for chance. Registration
  `dd169479`. 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28st-frozen.json`, `d28st-results.json`,
`d28st.log`, `d28stscore.log`,
`launch/d28stlearn.py` and `launch/d28stscore.py`.

## Before retrying one name with the other choices fixed

A caller may support a candidate only by
using some other function incorrectly.
Reconsider one name at a time. Unlike
soft propagation, require every occurrence
of that name to use **the same choice**.

* Use the same packed graphs, noisy and
  clean, scoring all excluded program
  sources as before. Start with the weighted
  vote. For each name, fix the other names
  in each caller to their current choices.
  Compute the set of implementations that
  would make that caller work. Sum votes for
  each implementation and commit a change
  only if it increases the number of callers
  that work. Break ties in favor of the
  original weighted score then menu order.
  Visit names in decreasing number of
  completed callers with ID ties. Repeat
  to stability. Check monotonicity and the
  final local optimum. Compare reverse order,
  one simultaneous round, and starting with
  the soft rule. Record improved and spoiled
  identifications separately.
* Check the candidate sets against direct
  substitution on small graphs. For efficiency
  each possible choice can occupy a single
  bit in an integer. Use intersections for
  requirements and unions for alternatives.
  No new runs of the stack needed to compute
  the votes. No assumption that distinct
  names require distinct implementations.
* After freezing all choices repeat the
  calculation holding **other** names correct.
  For the first weighted guess identify
  how much call error remains with the true
  implementation tied for best, strictly
  preferred, strictly disfavored, unsupported
  by any completed caller or unseen even
  before matching. Distinguish situations
  with no discriminating votes. This is
  local ambiguity under this agreement
  criterion, not an upper bound on learning.
* Look for a two point lift over the weighted
  vote on whole programs with noisy multi-call
  lessons and no regression with simple
  lessons included. If errors with strictly
  better replacements are rare, use the
  decomposition to decide whether to change
  the evidence or the inference procedure.
  No dev or test, prefix `d28su`.
  2026-12-30 Pacific.

## Reconsidering one function at a time repairs most clear mistakes

![Revising the other callers of each function](../reports/learning-value-20261221/checking-one-implementation-at-a-time.png)

**Weighted voting followed by reconsidering
one implementation at a time raised whole
program recovery from 90.34% to 94.14%**
on noisy multi-operation lessons. The gain
was 3.80 points [2.79, 4.90]. It repaired
3.85% and spoiled 0.06%. Including simple
lessons raised 92.91% to 94.58%, up 1.68
[1.01, 2.45]. A single simultaneous update
matched both overall scores.

* Each revision asks which implementation
  makes the most complete callers work, given
  the current guesses for every other name.
  It must serve every use within a caller.
  Represent possible replacements by bits.
  Intersect when both children must work.
  Take a union across alternatives producing
  the same value. This needs no additional
  executions once the graphs are available.
* With only multi-operation lessons the
  gain on verified programs was 3.07
  [2.09, 4.13]. Reverse order gave 94.19%
  on all programs. Starting instead from
  soft evidence gave just 89.84%, **even
  though the final training agreement was
  90.89% for both starting points**. Matching
  the observations leaves multiple answers.
  An unchanged tie preserves its initial vote.
* To diagnose the mistakes in the initial
  weighted vote, give every other function
  the correct meaning. The true implementation
  won outright for 37.97% of call errors.
  Among repaired calls, 92.21% had this
  property. Another 19.25% of the original
  errors tied for best and 1.07% saw all
  choices tie. The truth lost for 5.35%.
  No completed caller covered 10.70%, and
  25.67% were absent from the lessons.
* Checked substitutions against enumeration,
  each pass against actual agreements and
  local stability against every candidate.
  The diagnostic used the key only after
  freezing decisions. Same source exclusions,
  95% paired intervals and observation draw.
  No time or solve claim. Registration
  `d6d8d745`. 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28su-results.json`, `d28su-frozen.json`,
`d28su.log`, `d28suscore.log`,
`launch/d28sucore.py`, `launch/d28sulearn.py`
and `launch/d28suscore.py`.

## Before spending less on the initial guesses

Try the simplest update on new draws.
Estimate each function from every caller
that can support it, then ask them a second
time using the first guesses for the other
functions. Losing expensive lessons might
be survivable because these are often
precisely the callers where most choices
have some support.

* Keep the submitted programs, take a new
  withheld training example each and change
  the assignment of opaque IDs. Use seeds
  941270 through 941272. Test both the
  multi-call and complete training protocols.
  Reuse the same exclusion folds. Include
  random tie order in addition to menu order.
* Compare one simultaneous update to the
  original weighted vote, plain votes with
  and without the update and the iterative
  method. Check if breaking ties by the
  earlier votes matters. Keep the vote on
  ties for the current incumbent. Measure
  how many mistakes would be avoidable by
  seeing every name at least once. Unknowns
  remain errors.
* Retain only successful matches completed
  within 2k, 10k or the original 100k limit.
  Replay smaller budgets from the recorded
  applications. Upper-bound the search work
  for an unfinished or impossible lesson by
  the limit, using actual counts from the
  matcher when available. Include failed
  and dropped lessons. This is a comparison
  of applications. Time complete jobs before
  inferring an efficiency gain.
* Confirm the simultaneous update at 100k
  if it improves multi-call program recovery
  by two points over votes on average, has
  a positive gain every draw and does not
  regress with all lessons. Prefer a smaller
  budget if it keeps at least 95% of the
  full method's whole program recovery, gains
  at least a point over its own votes and
  uses under 50% of applications. Prefer
  unweighted votes if within 0.25 points
  on both panels. Average within each request
  before paired intervals. Check every
  stable guess against the new keys and
  repeat the old case for parity. No dev
  or test. Prefix `d28sv`, 2026-12-30 Pacific.

## One revision works on new lessons at a quarter of the matching work

![Identifying shared choices on new draws](../reports/learning-value-20261221/one-revision-on-new-lessons.png)

**Use a plain vote and revise once** for
the next comparison. At 10k applications
per multi-operation lesson it recovered
92.00% of whole programs from new sources
vs 88.11% for votes alone, up 3.89 points
[3.05, 4.80]. This keeps 97.82% of the
94.04% recovery of the full weighted method
while charging 25.07% of the applications.
Including simple lessons too, it recovered
93.39% vs 90.62%, up 2.77 [2.09, 3.53]
with 25.13% of the full matching work.

* At 100k the weighted update improved
  multi-operation recovery from 89.26% to
  94.04%, up 4.78 [3.85, 5.79]. Gains ranged
  from 4.36 to 5.64 points across draws. With
  all lessons the gain was 2.88 [2.19, 3.66].
  At 10k the unweighted update came within
  0.04 points of weighted on multi-operation
  lessons and led by 0.15 with all lessons.
  At 2k even weighted revision fell to
  84.18% on multi-operation lessons.
* **Tie order matters.** At 10k randomly
  ordering tied choices reduced 92.00% to
  88.29% and 93.39% to 89.22%. The weighted
  update still improved over its own randomly
  ordered starting point by 3.69 points
  [2.98, 4.44] on multi-operation lessons.
  The update does not rely entirely on a
  fortunate ordering. Absolute performance
  does depend on it.
* With the weighted 10k update, 58.17% of
  remaining call errors had no usable
  lesson. Even perfect matching cannot cover
  names absent from the stream, 1.03% of
  test calls. Recovering these requires a
  new source of information.
* Checked the original draw's packed graphs,
  earlier assignments and grades. Repeated
  with new examples and anonymous IDs. Counted
  all applications through each limit, including
  failed and abandoned matches. Averaged within
  request before source-paired 95% intervals.
  This measures application counts, excluding
  the vote computation and without any timing
  claim. Registration `faf7f87d`. 2026-12-30
  Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sv-key.json`, `d28sv-frozen.json`,
`d28sv-results.json`, `d28sv.log`,
`d28svlearn.log`, `d28svscore.log`, and under
`launch/` see `d28svteach.py`, `d28svlearn.py`
and `d28svscore.py`.

## Before running only replacements for difficult callers

Can a crude guess also change the cost of
the next computation? The expensive step so
far first finds **every** combination of
implementations that gives a caller's answer.
Changing one name needs far fewer combinations.

* Use the same fresh draws, source exclusions,
  training panels and tie rules. Start with
  plain votes from matches finished at 2k,
  taking the first candidate of the supplied
  argument types for a name seen but never
  matched. Keep every unobserved name unknown.
  For the completed matches use the previous
  bit operations. A fully explored contradiction
  cannot supply evidence.
* For every abandoned match **run only the
  proposed replacements**. Freeze the guesses
  before running them. Try every implementation
  of one name, changing all its occurrences and
  leaving every other name fixed. Save a call's
  result for reuse within the same lesson for
  identical implementation and arguments. Count
  all candidate executions including failures.
  Use at most 10k extra per such lesson and no
  votes from unfinished work. Add the support
  to the votes for the same replacements on
  completed lessons. Keep the initial guess on
  a tie, then prefer its vote counts and the
  common ordering. Revise once simultaneously.
* Compare spending 10k or 100k per lesson
  without this reuse of guesses. Include
  keeping the initial guess for unsupported
  functions, revising on completed graphs
  alone, starting at 10k, and going straight
  to substitutions from the first candidate
  without any pilot. Check randomized tie
  order at 2k and without a pilot. Record
  new agreements, broken agreements and the
  share of successes coming from previously
  unmatched calls. Compare replacement votes
  to independently matched packed graphs
  wherever both are available.
* Seek at least the 10k revision's recovery
  on both panels with under 70% of its
  applications and a gain over substitutions
  without a pilot. Also check the difference
  from the 100k result. If the predicted
  advantage survives, time complete learning
  in fresh processes, charging the pilot, all
  substitutions, graph processing and voting
  before a speed claim. No new sources, dev
  or test. Prefix `d28sw`, 2026-12-30 Pacific.

## Try one change when full matching costs too much

![Work vs program recovery](../reports/learning-value-20261221/one-change-on-hard-callers.png)

**Keep the difficult lessons.** A short search
on multi-operation lessons followed by trying
one replacement at a time on abandoned lessons
recovered **93.13%** vs 92.00% with the standard
search. The gain was 1.14 points [0.24, 2.04]
at 36.62% of the applications. With simple
lessons included it recovered **95.20%** vs
93.39%, up 1.81 [1.20, 2.48] at 36.89%.
Both gains held on every draw.

* After the 2k search, revising only on the
  completed matches got 84.18% and 89.15%.
  Direct replacements improved those figures
  by 8.95 [7.72, 10.24] and 6.05 [5.03, 7.12]
  points without spoiling a correct program.
  Of those gains, 44.49% and 41.54% came on
  programs with at least one name lacking any
  successful match. Defaulting such names to
  the first implementation alone gave no gain.
  Without the initial search, replacements
  recovered only 35.31% and 54.05%.
* On multi-operation lessons, the short
  search lost 0.87 points [0.19, 1.59] to
  the 100k plain update. On all lessons it
  gained 0.39 [−0.02, 0.84]. Starting instead
  at 10k then trying replacements cost 101.52%
  of the standard search on either panel and
  reached 94.83% and 95.48%. That is higher
  than the 100k search's 94.01% and 94.81%.
* With random tie order short search plus
  replacements recovered 89.97% vs 88.29%
  and 91.33% vs 89.22% for 10k. On the
  verified-only subset in the usual order,
  it recovered 94.93% and 96.51%.
* The extra work was small. Direct checks
  on 46.42% and 38.10% of lessons added
  2.39% and 2.45% of standard applications.
  Caching avoided 60.65% and 60.44% of calls
  in that step. All checks finished. Verified
  exact agreement with packed graphs wherever
  both could answer, including contradictions.
  Also reproduced the earlier assignments
  for supported names and all comparison scores.
* This replay counts calls, including failed
  attempts, with 95% intervals paired by source.
  The learner has the typed wiring and persistent
  names. This measures how well it recovers
  functions in other submitted training programs.
  It leaves actual learning time and solving
  new requests open. Registration `b7752f97`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sw-teacher.json`, `d28sw-frozen.json`,
`d28sw-results.json`, `d28sw.log`,
`d28swlearn.log` and `d28swscore.log`. Under
`launch/` see `d28swteach.py`, `d28swcore.py`,
`d28swcall.cpp`, `d28swlearn.py` and `d28swscore.py`.

## Before timing complete learning from scratch

* Test the short and standard searches plus
  changes against the standard 10k search.
  Use exactly the anonymous one-example files
  of the previous comparison with both panels,
  all exclusions and the original tie order.
  Match each file from scratch inside a fresh
  process. Do not use saved matches, answers
  about name identities or grades. Verify each
  prediction and the work counts against the
  frozen files **after** learning.
* Charge CPU and elapsed from process launch
  through loading, matching, graph processing,
  any extra direct tests and writing assignments.
  Warm the native builds first. Rotate order
  within fold and draw. Compare summed costs
  by panel, check direction within each draw
  and show the share spent inside matching.
  This is the cost given lessons. Acquiring
  the search traces is a separate shared cost.
* Expect the short procedure to save at least
  15% on both clocks and retain its identification
  gain. If direct checks cost little, keep 10k
  plus changes as a more accurate comparison.
  This alone would not establish a gain in
  solving from scratch. Training only. Prefix
  `d28sx`, 2026-12-30 Pacific.

## Full learning costs less with a short initial search

![Complete learner timings](../reports/learning-value-20261221/timing-one-change.png)

**The saving survives actual execution.**
Given multi-operation lessons, short search
followed by direct changes reduced CPU by
58.42% and elapsed by 58.45% while
raising recovery from 92.00% to 93.13%.
Including simple lessons reduced CPU by
57.77% and elapsed by 57.75% with
recovery up from 93.39% to 95.20%.

* Summed within each draw and panel,
  CPU savings ranged from 57.25% to
  59.33%. Elapsed savings ranged from
  57.24% to 59.30%. On all lessons,
  the initial matching still accounted for
  85.98% of the short learner's CPU.
  Direct checks took 8.07%.
* Spending the original 10k on initial
  matching and adding the checks reached
  94.83% on multi-operation lessons and
  95.48% on all. The respective CPU costs
  were 102.19% and 101.90% of
  standard search. Use the short version
  to test how much survives in new solvers.
* Every cell started from its anonymous
  file in a separate process, with warm
  compiled code and rotated order. Checked
  predictions, application counts and
  direct cache hits exactly against the
  earlier replay. Costs cover learning the
  shared functions. Producing the training
  programs and solving new requests are
  outside the timer. Training only.
  Registration `1c34c03e`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sx-bills.json`, `d28sx-results.json`,
`d28sx.log`, `d28sxscore.log`, individual
timings such as `d28sx-941270-0-all-short.monotonic.json`,
and under `launch/` see `d28sxfit.py`,
`d28sxgrid.py` and `d28sxscore.py`.

## Before using the guesses to solve new tasks

Does identifying functions help an actual
solver? A learner receives one potentially
contradictory desired input and output per
submitted program, the wiring and an arbitrary
persistent name per shared function. No grades,
old examples or internal values. Can it learn
what to try on entirely new requests? Keep
the distinction between learning to recognize
the original calls and learning to search.

* Take the short search on **all** lessons
  and compare the first guesses with guesses
  after one simultaneous revision, the standard
  10k search without the extra checks, and an
  answer key revealing just the original names.
  Omit any program missing a binding. Also try
  keeping for training prices only those revised
  programs that actually produce the desired
  answer. Keep every rebuilt program when
  inventing functions, as in the
  [feedback comparison](learning-which-solutions-to-verify.md).
  Compare to the same filter with known names.
* Train on **the same one pair** even for
  learning when to use a function. Use the
  same feature means at deployment, with the
  ordinary full examples of the new request.
  Use 96 inventions, the same price fit with
  PCG and regularization 16. Compare to no
  learning and to the usual full observations
  with original names, with and without full
  training grades. Keep the old copy-only
  tasks only in the usual full controls.
  Exclude all related source programs, average
  seeds 941270 through 941272 within request,
  compare by source with paired intervals.
* Use 10k and 100k deployment attempts. New
  requests have no wiring, identity hints,
  grades or opportunities to ask questions.
  Cache calls, delay by type and reserve 10%
  for joins as before. Reproduce the previous
  full controls, freeze all answers before
  scoring and replay independently. Check errors
  and costs in executions, and report 4+.
* I expect at least 75% of the verified
  control's gain over fixed search at 100k.
  Count revision as material if it adds 0.50
  points vs the first guesses at either budget
  without losing more than 0.25 at the other.
  Use the same rule to assess filtering. If
  close to known names but still short of
  the full learner, study which information
  the training examples provide. This screen
  reuses training folds. Charge all steps
  before claiming a fixed-cost gain. No dev
  or test. Prefix `d28sy`, 2026-12-30 Pacific.

## Before using repeated corrections as the initial search

Is the expensive matching stage necessary at
all? Earlier, starting with the first function
for each signature and testing changes helped
only a little in one pass. A new guess may
give another function its first useful signal.

This is related to [iterated conditional modes](https://doi.org/10.1111/j.2517-6161.1986.tb01412.x).
Each choice aims to maximize the number of
correct callers conditional on all other
choices. Update simultaneously here, which
can cycle. Borrow [change propagation](https://www.cs.cmu.edu/afs/cs.cmu.edu/Web/People/guyb/papers/ABBHT09.pdf)
to skip a caller if none of the guesses it
uses changed. A caller using just one name
already tried all of its implementations
and also needs no refresh.

* Keep both lesson panels, new draws, source
  exclusions and tie rules from the one-change
  comparison. Start with no search, or spend
  up to 500 or 2k applications on ordinary
  matching per lesson. Reuse completed graphs.
  For the others, test changes directly under
  the same 10k application limit per caller
  and pass. Count failed and abandoned work.
  Repeat until no changes, an assignment
  repeats or eight passes finish. On a cycle
  keep the first repeated assignment. Repeat
  with random order for equal votes.
* Verify the first pass against the frozen
  results where available and compare cached
  updates with refreshing all callers on one
  draw. Report whole program identification
  on excluded sources, averaging by request
  before paired intervals. Separate ordinary
  and random ties, and include training
  agreement and work by pass.
* Prefer eliminating matching if within one
  point of the short one-pass method on each
  panel, above 90% recovery with all lessons,
  and below half its application budget. If
  it requires an initial search, ask the same
  of 500. A drop of more than three points
  relative to the corresponding one-pass
  method under random ties would make this
  too sensitive to initialization. Confirm
  full timings before drawing speed conclusions.
  Training only, prefix `d28sz`, 2026-12-30 Pacific.

## Repeated corrections can replace the initial search

![Program recovery by pass](../reports/learning-value-20261221/learning-without-a-joint-search.png)

**Start with the first function of the right
type. Try changing each guess separately
and then apply all improving changes together.
Repeat.** On multi-operation lessons this
recovered 94.25% vs 93.13% with short search
and one pass, up 1.12 points [0.61, 1.66].
With all lessons it reached 95.37% vs 95.20%,
up 0.17 [−0.02, 0.39]. It used 26.77% and
25.37% of the respective applications. No
packed graphs or search over combinations
were needed for this method.

* Starting without matching, multi-operation
  recovery jumped from 35.31% after one pass
  to 87.01% after two and 93.80% after three.
  Including simple lessons the progression
  was 54.05%, 90.77% and 95.25%. Initial
  matches with 500 applications gave a much
  better first pass but final recovery only
  rose to 94.58% and 95.44%. Keep the simpler
  approach for timing.
* After three passes the fraction of lessons
  to revisit was down to 9.15% and 5.19%.
  With no initial search, every draw and
  fold converged. Training agreement climbed
  from 3.52% to 87.20% and from 5.90% to
  87.65%. On the first draw, skipping
  unchanged callers used 52.05% and 47.60%
  of refreshing every caller. Checked exact
  agreement on all updates in this comparison.
* **Tie order remains important.** Starting
  from a shuffled order recovered 90.77% and
  91.10% vs 89.97% and 91.33% for the short
  one-pass learner with the same shuffle.
  The repeated 2k variant cycled on 11.11%
  of multi-operation fits in each order.
  Counted the first repeated assignment.
* Reproduced the prior first passes including
  application counts. All direct checks finished.
  The 500 and 2k comparisons replay matching
  costs. Measurements here count calls, with
  paired 95% intervals over generating sources
  for recovery. Training only. Registration
  `53859d8e`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sz-frozen.json`, `d28sz-results.json`,
`d28sz.log`, `d28szscore.log` and under
`launch/` see `d28szcore.py`, `d28szlearn.py`
and `d28szscore.py`.

## Before timing the corrections without any pilot

* Time the new rule directly from anonymous
  examples with no file of previous matches.
  Use the first implementation in the supplied
  order, update until stable, repeated or
  eight passes and charge the same checks as
  in the previous comparison. Rerun the short
  search with one update alongside it. Rotate
  within each fold, lesson panel and example
  draw. Use separate processes. Charge complete
  CPU and elapsed including reading lessons,
  inference and writing predictions. Compare
  both clocks summed by panel, and check each
  draw. Verify predictions against replay.
* I expect at least 25% lower CPU and elapsed
  on both panels. Also time recomputing every
  check on the first draw to measure actual
  savings from skipping unchanged callers.
  Training only. No further speed claim for
  a full solver. Prefix `d28ta`, 2026-12-30 Pacific.

## Better guesses help solve new requests

![Solve rate on new sources](../reports/learning-value-20261221/one-pair-teaches-a-solver.png)

**One desired pair per submitted training
program was enough to retain 84.15% of
the verified learner's gain over fixed search
at 100k.** Revising the first guesses raised
solves from 73.71% to **74.80%**, up 1.09 points
[0.53, 1.66]. On programs of four or more
steps the gain was 2.11 [0.98, 3.30]. At
10k it gained 1.53 [0.91, 2.18] overall.
All draws improved at both limits.

* Price training saw only that one desired
  pair even when it contradicted the program.
  The revised learner gained 5.00 [3.65, 6.38]
  over fixed search at 100k and 8.70
  [7.19, 10.26] at 10k. At 100k it gave
  18.17% wrong answers vs 18.67% before
  revision and 18.36% without learning.
  Of its invented functions, 99.42% matched
  those learned with true names, up from
  91.90% before revision.
* **Keep the short search over 10k matching.**
  It solved 74.80% vs 74.64%, up 0.16
  [−0.18, 0.50]. Revealing the names instead
  solved 75.11%, a further gain of 0.31
  [0.05, 0.60]. Trusting names with all the
  original examples solved 75.21%. Filtering
  those programs with full training grades
  solved 75.74%. The one-pair student still
  used 1.68% more deployment executions than
  that verified learner. The full controls
  also permit copy-only programs.
* Checking the reconstructed program on the
  available pair before using it to teach
  prices kept 87.49% of programs. Changes
  of 0.06 [−0.34, 0.48] at 100k and 0.41
  [−0.02, 0.85] at 10k missed the target.
  Wrong answers fell 0.60 [0.16, 1.05] at
  10k. Checking the true names alone also
  missed the solve target.
* Froze anonymous models before opening the
  key for the controls. Reproduced the original
  practice paths from the key, every control
  decision and the verified grades. The launch
  terminal exited early but the supervised
  deployment finished. Replayed every submitted
  answer independently. Intervals are 95%
  paired by generating source over reused
  training exclusions. No dev or test. These
  limits cover deployment attempts, with
  training still to charge. Registration
  `53859d8e`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sy-trained.json`, `d28sy-frozen.json`,
`d28sy-results.json`, `d28sy.log`,
`d28sygrid.log`, `study-d28sygrid.log`,
`d28syscore.log` and under `launch/` see
`d28syfit.py`, `d28sygrid.py` and `d28syscore.py`.

## Before paying for discovery through deployment

* Start from ordinary fixed 100k practice on
  the same source exclusions. Run without
  grades. Check that every practice proposal
  matches the earlier search. Supply exactly
  the typed wiring, stable anonymous names
  and a single fresh desired pair. Use the
  same seeds as before for the bindings.
  For the new timing, draw the pair in
  **the order of the training complement**
  to avoid using other sources even when
  drawing examples. Keep programs with at
  least one real operation. Train on all
  reconstructed paths without filtering.
* Use repeated changes without an initial
  search, eight passes maximum, updating
  callers in parallel. Repeat all phases in
  fresh processes. Include practice, creating
  lessons, all checks, inventing a library,
  learning prices, 100k deployment and grading.
  Verify the assignments and work against
  serial execution after freezing. Audit
  submissions independently outside both timers.
* Compare to spending the entire bill on
  fixed search from scratch. Start at 650k
  based on the earlier [call profiles](traced-learning-from-call-counts.md#learning-from-profiles-beats-longer-search-at-covered-cost)
  and step up by 100k until both clocks cover
  learning. Double if still short above 1M.
  If both costs have more than 10% margin
  at 650k, also check 550k. Use the least
  tested covering limit. Compare median sums
  across folds over rotated seeds 941270,
  941271 and 941272. Choose by cost alone
  before reading grades. Average within each
  request across seeds, pair 95% intervals
  by source and include wrong answers, 4+
  and variation across seeds.
* Seek at least half a percentage point
  overall over longer search with a positive
  change on 4+ and no additional wrong answers.
  Require a positive lower bound for a clear
  gain. This measures the value of learning
  vs spending on more attempts. With access
  to the original code and examples the
  verified learner remains the stronger
  reference. Reused training only, no dev
  or test. Prefix `d28tc`, 2026-12-30 Pacific.

## Dropping the initial search saves another 61% on all lessons

![Timing with no joint search](../reports/learning-value-20261221/what-repeated-changes-save.png)

**Repeated changes without any initial matching
saved 61.04% CPU and 61.03% elapsed** against
short matching and one revision on all lessons.
They recovered 95.37% vs 95.20%. With only
multi-operation lessons, savings were 59.44%
and 59.45%, with recovery up from 93.13% to
94.25%. Every draw saved at least 58.82% CPU
and 58.83% elapsed.

* On the first draw, revisiting only callers
  that could be affected saved 49.91% CPU
  and 49.88% elapsed vs repeating all checks
  on all lessons. On multi-operation lessons
  this saved 45.03% and 45.04%.
* Verified every update, assignment and
  application count against the earlier
  trajectories. Every run without initial
  matching stabilized. Separate processes
  including startup, reading and writing.
  These jobs learn functions from anonymous
  examples. The cost of producing the examples
  and using the functions for new search is a
  separate question. Training only. Registered
  in `dc1cb8f6`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28ta-bills.json`, `d28ta-results.json`,
`d28ta.log`, `d28tascore.log` and under
`launch/` see `d28tafit.py`, `d28tagrid.py`
and `d28tascore.py`.

## At full cost the clearest benefit is fewer wrong answers

![Full cost of learning from a single example](../reports/learning-value-20261221/one-pair-at-full-cost.png)

**The learner solved 74.70% vs 73.70% with
longer fixed search**, up 1.01 points with
a paired 95% interval of [−0.15, 2.16]. Wrong
answers fell from 20.12% to 18.12%, down
2.00 points [0.89, 3.13]. The full learner
used 21.46% less CPU and 8.25% less elapsed
time. This clears the practical threshold.
Uncertainty still includes zero solve gain.

* On programs of four or more steps, solves rose
  from 58.01% to 59.74%, up 1.73 [−0.38, 3.89].
  Wrong answers fell from 30.62% to 26.78%,
  down 3.84 [1.74, 5.98]. Every draw improved
  in both directions. Overall solves ranged
  from 74.67% to 74.77%. The narrowest CPU
  and elapsed savings were 21.00% and 7.51%.
* Used ungraded 100k practice, then shared
  anonymous names, wiring and one fresh desired
  input and output per submitted program.
  Guessed the first function for each name and
  retried changes until stable. Kept every
  reconstructed program to invent functions and
  learn prices. No original names, grades or
  other examples reached the student. At
  deployment the learner got ordinary requests
  and 100k search. The fixed 650k comparison
  covered both clocks including producing lessons,
  fitting and grading. This is a comparison
  against longer fixed search. The usual learner
  with names and full feedback reached 75.74%
  in the [attempt comparison](#better-guesses-help-solve-new-requests).
* The schedule was registered and running
  before a diagnostic log check exposed a
  partial student score. No schedule change.
  Verified the automatic cost decision against
  the raw times. All assignments stabilized.
  Reproduced practice, lesson creation, every
  binding, work count and fitted parameter and
  independently regraded all deployments.
  Average per request before pairing by
  source. Reused training exclusions. No dev
  or locked test. Registration `0dc0d647`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28tc-bills.json`, `d28tc-results.json`,
`d28tc.log`, `d28tcscore.log`,
`audit-d28tc0-deployment.json` and the other
fold audits. Under `launch/` see
`d28tcpractice.py`, `d28tcteach.py`,
`d28tclearn.py`, `d28tcgrid.py` and
`d28tcscore.py`.

## Before spending the remaining margin

The short deployment left 8.25% of elapsed
time and 21.46% of CPU. Is this enough to
resolve the uncertainty about solves?

* Keep the same anonymous models. Charge
  measured practice, observation and learning
  from the full comparison. Keep the same
  fixed 650k job, including its recorded costs.
  Extend deployment only. Use 125k, 150k,
  175k, 200k then double until a limit exceeds
  the fixed budget on either CPU or elapsed.
  Rotate the same folds across the same seeds.
  Choose the last covered limit before reading
  any additional grades. Fall back to 100k
  if necessary. Keep median summed charges.
* Report savings and individual overruns.
  Compare solves and wrong answers to fixed
  650k and to the learner at 100k, including
  4+. Average across seeds before pairing by
  generating source, regrade independently.
  Seek positive lower 95% solve bound and
  fewer wrong answers vs fixed search. Do
  not tune the budget on grades. The earlier
  measurement remains the primary result.
  This checks reinvestment with the same
  models and training requests. No dev or
  test. Prefix `d28td`, 2026-12-30 Pacific.

## Repeated corrections beat longer search after reinvesting the savings

![Full costs and paired changes at the selected limit](../reports/learning-value-20261221/what-an-imperfect-program-can-teach.png)

**The learner solved 75.34% vs 73.70% with
fixed search**, up 1.64 points [0.51, 2.77].
Wrong answers fell from 20.12% to 18.33%,
down 1.79 [0.73, 2.87]. At four or more
steps it solved 60.86% vs 58.01%, up 2.86
[0.81, 4.94], with 3.60 points fewer wrong
[1.65, 5.60]. CPU fell 14.51% and elapsed
time fell 1.59%.

* Learning used anonymous calls, their
  connections and one fresh desired pair per
  submitted practice program. It used the
  same models and charged actual practice,
  observation and fit costs from the [primary
  comparison](#at-full-cost-the-clearest-benefit-is-fewer-wrong-answers).
  For new requests use ordinary search with
  the inferred library and prices.
* The last affordable deployment against
  650k fixed search was 150k. At 175k elapsed
  exceeded the budget by 1.67%. All repeats
  fit both clocks at 150k, with a closest
  elapsed margin of 0.63%. New lesson draws
  gave 75.26% to 75.45%. Against the primary
  100k learner this gained 0.63 points
  [0.39, 0.90] with a possible rise in wrong
  answers of 0.21 [−0.03, 0.47].
* Reinvestment was registered separately after
  observing the 100k comparison. Selected the
  new limit using costs alone. Verified every
  bill and independent regrade. Averaged by
  request then paired 95% intervals by source.
  Reused training exclusions, no dev or test.
  This establishes a gain over **spending the
  budget on fixed search**. It leaves the
  recommendation for access to original
  programs and grades unchanged. The verified
  learner solved 75.74% at 100k in the
  [earlier comparison](#better-guesses-help-solve-new-requests).
  Registration `f80346ce`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28td-bills.json`, `d28td-results.json`,
`d28td.log`, `d28tdscore.log`,
`audit-d28td0-audit.json` and the other fold
audits. Under `launch/` see `d28tdgrid.py`
and `d28tdscore.py`.
