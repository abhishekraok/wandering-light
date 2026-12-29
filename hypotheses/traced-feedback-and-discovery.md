# Do corrections teach the learner to discover better programs?

## Before separating data collection from the final update

When earlier labels change the search, the program traces
used to train the final policy also change. A teacher can
help twice. It can teach a good program directly, and it
can make later practice more productive. This distinction
is motivated by [learning under changing data distributions](https://proceedings.mlr.press/v15/ross11a.html)
and [alternating search and imitation](https://arxiv.org/abs/1705.08439).
Here a first answer always comes from the learner itself.

[Correcting mistakes during practice](traced-learning-from-corrections.md#one-pass-corrections-on-excluded-sources-2026-12-25-pacific)
helped longer problems but cost extra time. [Filtering
an unchanged set of submissions](traced-selective-verification.md#trajectories-alone-nearly-tie-the-filtered-learner)
gave a small and uncertain change with a different learner.
Can we locate the benefit of corrections **in the original
online learner**?

* Use the archived 50k two-way practice streams on each
  training complement and order. Requests and order are held
  constant within a comparison. During practice the learner
  imitated all submissions, kept only verified first answers,
  or sought corrections using counterexamples. Extract the
  **first** answers in each case. Replay their actions in the
  library available at the time. Inline any references to
  active definitions before changing how the final learner
  uses a path. Do not feed a different history back into the
  recorded practice. Check the original audit records and
  model arrays, program identities, stage definitions and
  order. Also compare initial answers later in practice.
* For every history fit the original one-pass estimator
  from either all first answers or verified first answers.
  Also reproduce the original learner from the corrected
  targets. The alternate estimates use only training
  traces, including training grades where specified.
  Use 50k search on excluded sources, learned backward
  steps, the same initial prices and both cost-saving
  scheduler options. Check every usual deployment against
  the archive and regrade all new answers independently.
* Decompose the change from filtering to correcting.
  First change the practice history while fitting both
  students on verified **first answers**. Then keep that
  history and allow the final estimator to learn the
  corrected programs too. The sum of the changes must
  reproduce the original difference. Similarly separate
  collection and final supervision for simple filtering.
  Report the complementary contrasts and 95% intervals
  paired by source over orders. This is an accounting
  of one route between learners, not a unique assignment
  of credit in the presence of interactions. No claims
  about the cost of learning from recompiled traces.
* Predict the larger 4+ effect of correction comes from
  including the corrected programs at the final update.
  Require a positive paired lower bound on that contrast
  and a larger point estimate than the discovery change.
  To motivate using strong feedback for discovery alone,
  require a positive paired lower bound for discovery and
  a gain of at least 0.4 points overall or 1 point at 4+
  without a loss on the other measure. No tune, dev or
  test. Evidence under `checkpoints/learning-value-20261221/`,
  using `ro` histories and prefix `d28s`.
  2026-12-28 Pacific.

## Corrections changed the programs discovered later

![Collecting and learning from corrections](../reports/learning-value-20261221/feedback-and-discovery.png)

| Used to guide practice | Used in final update | Solved | 4+ steps | Wrong |
|---|---|---:|---:|---:|
| Correct first answers | Correct first answers | 74.12% | 57.91% | 17.10% |
| Include corrections | Correct first answers | 74.51% | 58.99% | 17.00% |
| Include corrections | Include corrections | 74.53% | 59.46% | 16.92% |
| Every submission | Correct first answers | 74.20% | 58.90% | 17.00% |
| Every submission | Every submission | 73.63% | 57.96% | 17.89% |
| Correct first answers | Every submission | 73.88% | 58.29% | 17.67% |
| Include corrections | Every first submission | 73.84% | 58.66% | 17.78% |

The prediction failed. At 4+ steps, **changing the search
history alone** gave +1.08 points [0.38, 1.81] on excluded
training sources. Learning the corrected targets at the end
added +0.47 [−0.23, 1.22]. Together they gave +1.54
[0.58, 2.57] before rounding. Overall the corresponding
effects were +0.39 [−0.02, 0.82], +0.02 [−0.34, 0.38]
and +0.41 [−0.11, 0.94]. These are 95% intervals paired
by source. They allow a useful contribution from corrected
targets and do not establish that the effects differ.

The history contrast cleared the 4+ threshold and improved
in every practice order. The learner changed its first
answer, compared as an expanded action path including
absence, on 0.00% of the opening batch and 13.22% of the
second half. Corrected answers can therefore affect the
final policy even when it learns only from first answers.

**There is a cheaper candidate.** Collecting with every
submission and filtering only at the end also improved
4+ solves over filtering throughout, +0.98 [0.14, 1.85].
Overall the change was +0.08 [−0.31, 0.48]. Against using
every submission throughout, final filtering gave +0.57
[0.10, 1.06] overall and −0.89 [−1.36, −0.45] wrong.
With identical final filtering, collecting with corrections
instead of every submission gave only +0.09 [−0.67, 0.87]
at 4+. The evidence supports separating exploration from
what is kept for deployment. It leaves open whether an
explicit correction step is worth paying for.

All histories matched the original updates, model arrays
and deployments. The comparison used 50k attempts for each
search on excluded sources and did **not** price collection.
The study reuses historical solution-group orderings, with
training feedback only. Evidence in `d28s-fits.json`,
`d28s-results.json`, `d28sfit.log` and `d28s.log` via
`launch/d28sfit.py` and `launch/d28sgrid.py`.
2026-12-28 Pacific.

## Before paying for a separate final estimate

* Repeat 50k practice on the same training complements
  in the original orders. Let the policy used to explore
  learn from every submission. In parallel keep a second set
  of sufficient statistics, updated only from correct first
  answers, using the definitions active when they arrived.
  Use this second estimate for deployment. No extra search
  for a correction and no replay of stored programs.
* Compare with learning only from verified answers throughout
  and with learning from every submission throughout. The
  latter sees visible examples alone, given the same schedule.
  Use selective verification only for training in the arms
  requiring grades. Retime all practice and deployment with
  both scheduler options. Verify weights against the replays
  above and audit the training grades and all deployments.
* Freeze the proposed solver at 50k deployment. Charge for
  backward rule discovery, practice, updates and deployment.
  For each control report the same limit and also the
  first limit covering both median costs over orders.
  Start at 50k and raise by 25k up to 150k then double.
  Report repeat sensitivity, 4+, errors and 95% intervals
  paired by source. The second estimate also uses memory.
* Expect an advantage over ungraded learning at equal
  attempts, but expect extra search to erase it. Require
  at least +0.20 points with positive paired lower bound
  against both controls at covering cost, no 4+ loss and
  no rise in wrong answers for a solve-rate dev follow-up.
  If the 4+ gain alone survives against both, check the
  transfer mechanism on a different practice schedule.
  No tune, dev or test. Prefix `d28u`. 2026-12-28 Pacific.

## Extra search outweighs filtering only at the end

![Using separate estimates for practice and deployment](../reports/learning-value-20261221/delayed-filtering.png)

**Keep the simpler learner.** Separating the two estimates
helped 4+ problems at equal attempts. At the first limits
covering both clocks the earlier 4+ gains disappeared and
immediate filtering solved more. No transfer or dev run.

| During practice | Deploy | Solved | 4+ steps | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|---:|
| Filter only at end | 50k | 74.20% | 58.90% | 17.00% | Reference | Reference |
| Filter immediately | 50k | 74.12% | 57.91% | 17.10% | −1.62% | −1.73% |
| Filter immediately | 75k | **75.14%** | 59.74% | 17.18% | +3.43% | +0.31% |
| Ungraded | 50k | 73.63% | 57.96% | 17.89% | −4.32% | −2.25% |
| Ungraded | 75k | 74.31% | 59.36% | 18.04% | +0.73% | −0.13% |
| Ungraded | 100k | 74.62% | 59.74% | 18.33% | +5.69% | +1.94% |

At 75k, immediate filtering led by +0.94 points [0.46,
1.45]. Its elapsed premium was small, but both costs
covered the reference in every repeat. The ungraded
learner at 75k nearly matched the bill. Delaying the
filter changed solves by −0.11 [−0.61, 0.39] and wrong
by −1.04 [−1.54, −0.57] against that run. Against the
covering 100k the changes were −0.42 [−1.01, 0.17] and
−1.33 [−1.90, −0.80]. Intervals are paired by source.
The covering comparison gives the control extra work
on a discrete grid. It does not establish the exact
ordering with identical CPU seconds.

Every learner used the same historical training-group
order. The ungraded solver used just the visible examples
given that order. Both graded variants used selective
verification in practice. The delayed learner shared
features and the discovery of templates between estimators,
storing a median 4.54 MB of numerical statistics at the
end against 2.70 MB for immediate filtering and 1.87 MB
ungraded. This excludes Python objects and search memory.
Each variant reproduced the archived targets, arrays,
definitions and same-limit deployment answers. Independent
regrading agreed.

The first `d28u` driver exhausted the result iterator
while reading the grades and stopped in the initial batch.
`launch/d28u2entry.py` forwards each result as it arrives.
All timings use fresh runs in `d28u2`. See `d28u.log`,
`d28u2.log`, `d28u2-frozen.json`, `d28u2-results.json`
and `launch/d28u2grid.py`. 2026-12-28 Pacific.

## Before testing what to do after a refuted shortcut

[Resuming a search on rejection](traced-when-to-stop-practice.md#verification-rescued-every-displaced-practice-solution)
recovers the old successful lessons. Almost half of
those retries return the same refuted program. Does
telling the learner **why** it was wrong supply better
examples for later use?

* Begin with the same 100k practice, including the early
  check. When it finds a wrong early answer, restart
  with the remaining attempts, ordinary end-only checking
  and either the initial information alone, one randomly
  selected extra training pair, or the first training pair
  on which the answer failed. Stop after that retry.
  Pay for interrupting the search, identifying the
  counterexample and the retry. Use the same prices
  and fit from the original visible features in all
  cases. Only validated final answers become targets.
* Time the full job once per complement. Confirm initial
  decisions against the earlier audited practice including
  the rejected program. Verify teacher messages, remaining
  work and both grades on the original request. Across
  excluded sources compare 150k deployment to using
  no extra example, random feedback, resuming in place
  and ordinary end-only practice. Regrade independently
  and report paired intervals by source. Report the
  fraction of refuted answers repaired and repeated.
  The seed for the random control is fixed by request.
* Expect the counterexample to improve practice coverage
  by at least 0.40 points over random. Require that gain
  and both whole-job clocks below end-only training for
  repeats, with 150k solves at least as high as end-only
  and no more than 0.25 points lower at 4+. Also require
  at least as many solves as random feedback to prioritize
  informed corrections. Otherwise record where the extra
  lessons failed to transfer. No tune, dev or test.
  Prefix `d28aa`. 2026-12-28 Pacific.

## Counterexamples improve retries without improving transfer

![The same later solve rate after very different repairs](../reports/learning-value-20261221/retry-information.png)

**All retry methods reached 76.33% on excluded sources.**
The counterexample increased correct practice answers by
0.39 points over a random extra example. That fell just
short of the 0.40 threshold. No full repeats or dev run.

| Feedback after a refuted early answer | Repeated mistake | Corrected | Practice solves |
|---|---:|---:|---:|
| No new example | 52.76% | 15.75% | 69.75% |
| Random extra example | 24.41% | 22.83% | 70.19% |
| Counterexample | 0.00% | 29.13% | 70.58% |

The first two rates are conditional on a retry. A random
example already ruled out the rejected answer 57.48% of
the time. A counterexample ruled it out every time, but
the learner still submitted a program on only 82.68% of
retries, against 92.13% with the random example. That
helps explain why avoiding a repeat does not guarantee
a correct program.

| Practice rule | Solved at 150k | 4+ steps | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Wait to end | 76.04% | 62.22% | 17.73% | Reference | Reference |
| Resume in place | 76.13% | 62.36% | 17.92% | 9.85% | 8.44% |
| Retry unchanged | 76.33% | 62.36% | 17.83% | 5.73% | 4.83% |
| Random extra example | 76.33% | 62.08% | 17.68% | 4.86% | 4.62% |
| Counterexample | 76.33% | 62.08% | 17.68% | 4.37% | 3.76% |

These are whole jobs in the first timing, with earlier
reference timings. The counterexample changed later
programs on 4.53% of requests against random feedback
and solve status on 0.68%. The net change was 0.00
points [−0.35, 0.34]. The change against resuming was
+0.19 [−0.20, 0.60] and against waiting was +0.29
[−0.30, 0.91]. Intervals are paired by program source.

All first attempts matched the earlier audited runs.
Checked which extra pair the learner saw, all work
charges and final grades. See `d28aa-results.json`,
`d28aa.log`, `launch/d28aagrid.py` and
`launch/d28aaentry.py`. 2026-12-28 Pacific.

## Before letting an early learner change the cost of practice

Can a temporary predictor earn its cost by helping
to gather experience, even if the final solver discards
it? [Earlier online collection](traced-stream-learning.md#does-a-frozen-learner-transfer)
tied fixed search at 50k after a common verified refit.
Here use a **single** update from verified paths early
in the pass. Test whether the distribution of work can
change while the experience remains useful at 100k.
This takes the interaction between search and learning
from [Expert Iteration](https://arxiv.org/abs/1705.08439).
The temporary predictor has a short life. Only the
programs it helps discover reach the next learner.

* Use the same verified 100k practice as `d28z`, with
  the same early check and a single search per task.
  Group by the existing training source split, shuffle
  groups with each order, and learn from the first
  25% of groups. Never update between requests from
  the same group. No source, difficulty, solution or
  hidden example is an input to pricing. Use the
  original fixed vocabulary and a single ridge update
  from verified paths. Set prices on the remaining
  requests using that estimate. No second update or
  function induction during practice.
* Discard the temporary predictor. Fit exactly the
  original verified library and prices on the combined
  discovery log. Use fixed request order for the final
  fit so a different sum order cannot help. Deploy
  end-only at 200k. Compare to the unchanged `d28z`
  practice and deployment. Audit feedback, update
  chronology, paired answers and charges. Count the
  early predictor and process boundaries. Report
  practice success, changed solutions and work on
  the later groups separately. Predict better coverage
  and a drop of 10% in practice CPU but little change
  in the accuracy of the deployed solver.
* Pilot order 0 on all excluded training folds. Repeat
  the remaining orders if total CPU and elapsed are
  lower, solve loss at most 0.25 points overall and
  0.50 on 4+, or for a gain of 0.50 points with no 4+
  loss and at most 5% more cost on either clock.
  In that case include a frequency-only version of
  the update to test the importance of conditioning.
  For a survivor, register the price grid before
  reinvesting. Require positive lower bound by source
  and positive 4+ change at covered cost before dev
  for a solve claim. For efficiency require 5% less
  CPU and elapsed with lower bounds above −0.50
  overall and −1.00 at 4+. No tune, dev or test.
  Prefix `d28af`. 2026-12-28 Pacific.

## The temporary guide solves more and teaches less

**Fewer attempts hid more expensive work.** One
temporary ridge update raised practice coverage from
70.04% to 71.51% and reduced attempts by 16.13%.
Practice itself took 19.39% more CPU and 21.96%
more elapsed. Including the fit and deployment, the
increases were 12.73% and 12.08%.

| Practice guide | Practice on later groups | Deployment solves | 4+ steps | Wrong |
|---|---:|---:|---:|---:|
| Keep initial prices | 69.61% | 76.42% | 62.92% | 18.07% |
| Update after 25% | 71.55% | 75.65% | 61.24% | 18.85% |

On the later groups, 23.60% of submitted programs
changed, counting absence as a distinct outcome.
The guide gained 4.59% of requests and lost 2.65%.
It made 21.43% fewer attempts but spent 26.22% more
CPU in the recorded search calls. The changes on
excluded groups were −0.78 points [−1.51, −0.05]
overall, −1.69 [−3.08, −0.28] at 4+ and +0.78
[0.05, 1.53] wrong. These are paired source intervals
with one practice order. The pilot missed both
criteria. No further orders or frequency control.

Verified first-stage behavior, group separation, the
temporary estimator and its action frequencies. Final
answers were audited normally. The initial audit of
provisional answers reported missing grades exactly on
requests with no proposal. The corrected driver replays
each actual proposal independently. All grades matched.
It kept the completed practice and fit.
`d28af-pilot.json`, `d28af.log`, `d28affix.log`,
`launch/d28afentry.py`, `launch/d28afgrid.py` and
`launch/d28affix.py`. 2026-12-29 Pacific.

## Before separating new successes from changed solutions

Better practice coverage produced a worse learner.
A predictor can make its own earlier choices even
more likely in later discoveries. Does the change
come from different tasks or from different solutions
to the **same** tasks?

* Hold the single order fixed. Reproduce both `d28z`
  and `d28af` models from their verified histories.
  Cross which history supplies the learned dictionary
  with which supplies the pricing examples. Keep the
  ordinary compression rule and learner at every cell.
* With the initial solver's dictionary fixed, cross
  which problems were solved and which solution is used
  on problems solved by both. Keep every unique success
  on its original side. Also try retaining every success,
  preferring the initial solver where both succeeded.
  The union has extra supervision and extra search. It
  is a diagnostic only. Use 200k deployment with the
  same scheduling and independent regrading. Decompose
  each gap by averaging the two orders of substitution,
  pairing sources across choices. Report solve and wrong
  rates, 4+ and the interaction.
* Check if the guided answers have a shorter code under
  the temporary guide on changed shared successes, and
  whether costs under the original prices move the other
  way. Inspect changes in executions and CPU per attempt
  as a check on the computational interpretation.
* Expect a larger loss at 4+ from changing how to solve
  shared problems than from changing coverage. Require a
  negative upper 95% bound for that effect to motivate
  controlling self-imitation. Prefer a cheap second
  chance on failures only if the union improves on
  the fixed guide by at least 0.50 points overall or
  1.00 at 4+, without a drop in the other. No deployment
  cost or independent confirmation claim. No tune, dev
  or test. Prefix `d28ah`. 2026-12-29 Pacific.

## The temporary guide favors paths that it already likes

![Changing the definitions, coverage and chosen solutions](../reports/learning-value-20261221/changed-lessons.png)

**The change in solutions does not explain the loss
alone.** On 4+ requests with the original dictionary
the loss splits equally between the choice of programs
on common successes and the change of coverage. Both
cost 0.84 points on average, with intervals [−2.15,
0.41] and [−1.83, 0.07] respectively. Overall their
contributions were −0.49 [−1.07, 0.07] and −0.19
[−0.72, 0.34]. Neither clears the screen.

Across both dictionaries, changing the pricing
examples accounted for −0.63 [−1.24, −0.05] and the
definitions for −0.15 [−0.59, 0.29] overall. At 4+
they contributed −0.91 [−2.05, 0.21] and −0.77
[−1.66, 0.07]. At 4+ the interaction was large,
+1.54 [0.00, 3.15]. Switching only definitions already
lost 1.54 points, then switching examples lost just
another 0.14. The estimates average both orders.

On 10.34% of shared practice successes the expanded
program changed. On changed shared action paths, the
new solution was cheaper by the temporary prices in
76.63% of cases and cost 9.53% less in aggregate.
At the initial prices it cost 5.80% more. This is
consistent with the changed search order. In real
computation over later groups, executions fell by
10.60% but executions **per attempt** rose by 13.78%
and CPU per attempt by 60.64%.

Adding only new solutions to the original pricing
examples reached 76.67%, +0.24 [−0.25, 0.78]. At 4+
it lost 0.28 [−1.14, 0.57]. Even with two histories
available for free it misses the target. Keep the
original guide. This decomposition reproduced the
original model arrays and regraded all deployments.
It uses the same order and includes no timing
comparison for the mixed models. The memory survey
ran concurrently on separate logical cores.
`d28ah-fits.json`, `d28ah-results.json`, `d28ah.log`,
`launch/d28ahfit.py`, `launch/d28ahgrid.py` and
`launch/d28ahcell.sh`. 2026-12-29 Pacific.
