# Should a learner reconsider its old solutions after adding functions?

## Before comparing encodings, 2026-12-21 Pacific

[Learning functions](traced-open-search.md) changes the
language used to solve the next problem. It also changes
how to represent old solutions. Currently we compress the
first verified trees by number of nodes. Later verified
solutions from the [counterexample teacher](traced-counterexample-teacher.md)
use whichever calls the search found. Relearning the whole
vocabulary on those later solutions hurt on tune.

Keep the functions. Learn from several possible ways of
expressing each solution. This applies the idea of
[training over alternative segmentations](https://aclanthology.org/P18-1007/)
to programs with shared arguments. As in [DreamCoder](https://arxiv.org/abs/2006.08381)
a solver can also find alternate implementations that the
new learner considers easier. The question is whether this
feedback helps subsequent requests under the same budget.

* Use the existing active student and verified training
  archive. Reproduce the fit with its original labels.
  As a diagnostic on the archived held-out 50k training
  groups, 16.46% returned an incorrect fit and 7.84%
  found no program. Merely finding more fits has limited
  potential. Report both kinds of error.
* Expand learned calls to their original trees. At each
  node allow a primitive and every supported function
  application that expands to the same subtree, including
  calls that use an argument repeatedly. Charge that
  argument once when using the function. Compute expected
  occurrence counts exactly by dynamic programming.
  Compare full expansion, shortest encoding, uniform,
  and probability proportional to exp(−cost / temperature)
  using current search costs including reads. Try 2 and
  8, plus minimum cost. Verify that expansion is exact.
  These are training targets. Returning an actual program
  still requires normal execution and grading with fuel.
* Separately use verified solutions on the same questions
  from a 10k search with the new functions (`hv-base`).
  Exclude newly solved questions in this comparison. Compare
  replacing, averaging, preferring the cheaper solution and
  averaging across both solutions and their representations.
  Charge the search in full. Add a control that revisits
  only the first path at the same weight. Match supervised
  word mass, regularization, batch, optimizer and schedule.
  Preserve one equally weighted task row before accounting
  for word length. No change at inference.
* Expect competition between names for the same computation
  to be costly. Predict that keeping some supervision on
  primitives and reusing the new library together beats
  either extreme. Compare on tune at 10k and 50k with the
  same lifts, 10% joins, delayed evaluation and cached calls.
  Advance for a point gained at either cap with positive 4+
  change and no more than half a point lost at the other cap,
  or at least 15% lower CPU and elapsed at no solve loss.
  Prefer a single pass if within half a point. For a lead
  give the cheaper control 25%, 50% or 100% extra search
  as needed to cover both clocks, and rotate close timings.
  Require positive paired intervals across held-out source
  groups before dev. Each fit and revisit stays strictly
  within training. No locked test or world evaluation.
  Count training separately and with the first deployment.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout. The initial diagnosis uses `so?b50-hand.rows.jsonl`
with the [earlier independent audits](traced-synthesizing-inverses.md).

## Alternative labels are ready for a matched fit

The corrected student re-solved 91.36% of archived training solutions
when given 10k attempts. Measured over the archive, 6.53% had a
different expanded tree and 5.62% a cheaper encoding under the student.
Duplicating the original labels leaves the normalized targets identical.
All variants preserve total label weight. Expanding into primitive calls
changes 40.12% of the target mass, while selecting a shortest tree
changes 1.73%. These are training diagnostics. The price refits and
solve comparison remain open.

See `launch/recode-rd-prepare.sh`, `launch/recode.py`, `rd.npz` and
`rd-prepare.log` under the checkpoint folder above. The unrun draft
`launch/planned-recode-rda.sh` starts with the saved labels.

## Changing labels does not pay, 2026-12-25 Pacific

The original-label refit and its duplication control reproduced
71.48% at 10k and 73.88% at 50k on tune. Expanding the learned
functions into primitives fell to 68.38% and 72.51%. Minimizing
tree length gave 71.48% and 73.54%. Selecting the cheaper of
the old and revisited paths produced the strongest 50k result,
74.23% with 65.49% on 4+, compared to 64.60% on 4+ for the
original. At 10k this choice fell to 70.79%. Averaging over
both paths and their available encodings reached 70.79% and
73.88% at best. No variant passed either gate even before
paying for the second search. Keep the original labels.

See `launch/planned-recode-rda.sh`, `rd-train.log`,
`rd-*.npz`, `rda{10,50}-proof.json` and
`audit-rda{10,50}.json`.

## Before giving credit to the decisions search still makes

**What should a learner see after it invents a
shortcut?** If it chose to double a minimum, it
decided to take a minimum once. Expanding the
doubling function into addition counts the minimum
twice and also counts an addition. The expansion
helps discover patterns across generations of
functions. Is it also the right target when learning
which primitive operations to try next?

Separate the evidence for inventing functions from
the evidence for using primitives. The distinction
between an option and its constituent actions
also arises in [hierarchical reinforcement learning](https://arxiv.org/abs/1609.05140).
Varying how a path is written during training has
a parallel in [subword regularization](https://aclanthology.org/2020.acl-main.170/).
Here functions have fixed bodies and we observe
the actual actions the current search selected.

* Keep online candidate induction, support and
  selection on **expanded** paths in every arm.
  Keep the same feature sums for candidates given
  the same submitted program. Change the credit
  for primitives throughout practice, including
  the covariance used for the price estimates.
  Never revisit an old solution or use external
  correctness information.
* Primary **chosen** counts only the primitives
  in the submitted action sequence. This masks
  the internals of calls and counts arguments once
  per use in the sequence. Compare with the usual
  expansion and with drawing exactly as many
  occurrences uniformly without replacement from
  the expanded primitives of that answer. Also
  give one vote per distinct expanded primitive
  and try a fair coin per submission between the
  chosen and expanded encodings. Seed the draw
  and coin by practice order. Keep all contributions
  from other operations unchanged except as
  required by those rules.
* Use the [ungraded learner](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  with equal starting prices, learned inverses,
  25k practice on mine, the same three orders and
  96 functions. Measure 10k and 50k on training
  tune including practice and preparation. Check
  model reconstruction, grading and original
  decisions. Record the share of primitive credit
  removed and the share of lessons affected.
* Predict that counting the actual decisions
  increases solve by half a point on average
  and beats random thinning. Require both, no
  loss over half a point on either budget, no
  mean loss on 4+, and whole CPU and elapsed
  within 5% of expansion for further testing.
  Apply the same screen to the exploratory rules,
  then confirm any winner on excluded generators
  with search extended to cover both costs. Do
  not claim gains from tune alone. Prefix `res`.
  No dev or test. 2026-12-26 Pacific.

## Masking internals loses to random thinning

**The chosen-action rule fails.** On stack training
tune its change averaged +0.11 points. Giving
credit to the same number of randomly selected
primitive occurrences did better. A simpler rule,
one vote per distinct primitive in the expanded
program, tied that random control at both caps
while spending less. It fails the requirement to
beat thinning.

| Primitive credit | Lessons changed | Credit kept | 10k | 50k | 50k 4+ | Wrong 50k | CPU 50k | Elapsed 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Expanded | 0% | 100% | 67.93% | 71.59% | 59.88% | 19.59% | — | — |
| Chosen | 28.08% | 71.47% | 68.27% | 71.48% | 59.29% | 19.59% | +2.30% | +1.14% |
| Random thinning | 28.31% | 71.58% | 68.50% | 72.51% | 61.95% | 19.13% | +1.73% | +1.51% |
| One per primitive | 15.88% | 90.15% | 68.50% | 72.51% | 61.65% | 18.67% | −1.76% | −2.06% |
| Coin | 13.92% | 85.85% | 68.38% | 71.94% | 60.77% | 19.47% | +1.19% | +0.43% |

Each learner changes its own subsequent search.
Shares are relative to expansion of **its own**
submissions. Means over orders at equal attempts,
time relative to the median whole job with expansion.
By order the chosen rule changed solves by +1.37,
−1.72 and +0.69 points averaging both caps. The
one-vote rule changed them by +1.03, +0.52 and
+0.69. Its 10k changes in CPU and elapsed were
−1.38% and −1.86%. No credit rule wins this screen.

Verified every model and checked deployments by
independent replay. See `launch/reslive.py`,
`launch/resgrid.py`, `pay-for-decisions.log` and
`res-stack.json`. 2026-12-26 Pacific.

## Before counting solutions instead of uses

A different question follows from the tie. **Should
the teacher predict whether an operation is needed
at all?** A single answer can use the same operation
more than once. The search can usually reuse the
result it found, and the function learner already
counts programs containing a pattern. This suggests
using the same rule for primitive operations.
Related work in text classification distinguishes
[event presence from frequency](https://cdn.aaai.org/Workshops/1998/WS-98-05/WS98-05-007.pdf).
Here the events are decisions made by search.
We selected this question after seeing tune.

* Use one vote per primitive after expanding calls.
  Keep the entire search and candidate process,
  including the learned calls. Compare with the
  ordinary frequency learner and a **new matched
  control**. For each lesson draw as many primitive
  occurrences as it has distinct primitive names,
  uniformly without replacement, seeded by order.
  The earlier random control matched the chosen
  count, often removing a different amount. A
  primitive can still receive multiple votes in the
  new control. Compare on the same underlying training
  streams. Decisions may diverge during practice.
* Use fresh independent ungraded practice on the
  complement of each generating-program fold,
  the usual three orders, 25k and deployment on
  the excluded generators at **100k**. Include
  all costs and repeat checks above. Give the
  frequency and sampled controls 105k, 110k, 125k,
  150k then doubling as necessary to cover both
  median costs. Check one more rung at margins
  under 1%. Compare solves, 4+, errors, CPU and
  elapsed and report by order. The registered
  threshold here is half a point above frequency
  with a positive lower paired bound by source,
  4+ ahead and a positive change against matched
  sampling. No dev without a separate decision.
* For a test independent of the stack selection,
  use the same credit choices on the successful
  practice chains of the [typed list comparison](traced-compressing-requests.md#sharing-symbols-helps-on-typed-lists).
  Keep its earlier split, orders, 1024 calls,
  parsed relationships and estimator. Relearn all
  three policies. Check how often the rule changes
  a lesson. Require the same solve and interval
  thresholds and positive direction against sampling
  for evidence of transfer. Check errors where there
  are separate grading examples. Prefix `dpc`.
  2026-12-26 Pacific.

## One vote per solution does not improve transfer

![Frequency, presence and matched sampling](../reports/learning-value-20261221/counting-solutions.png)

**Keep frequency.** On excluded training generators,
the change at equal attempts was −0.02 points
[−0.36, 0.33] relative to the original learner.
At the first cost-covering limit it was −0.13
[−0.50, 0.24]. By order it was +0.29, −0.39
and −0.29. The tune advantage disappeared.

| Credit | Deployment limit | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Once | 100k | 75.11% | 60.16% | 17.73% | 179.98 | 28.67 |
| Frequency | 100k | 75.13% | 60.11% | 17.65% | 179.14 | 28.55 |
| Frequency | 110k | 75.24% | 60.25% | 17.70% | 181.32 | 28.90 |
| Matched sampling | 100k | 75.16% | 59.78% | 17.70% | 178.68 | 28.55 |
| Matched sampling | 110k | 75.34% | 60.07% | 17.71% | 181.46 | 28.92 |

* The one-vote rule changed 14.57% of teaching
  paths, keeping 91.62% of primitive credit. It
  trailed matched sampling by 0.23 points
  [−0.08, 0.55] in favor of sampling at 110k.
  At 105k neither control covered CPU. At 125k
  frequency reached 75.45% and sampling 75.55%.
* On typed lists only 1.92% of lessons changed.
  Frequency solved 48.19% and one vote 48.09%,
  a change of −0.11 [−0.46, 0.18]. On 4+ the
  rates were 16.87% and 16.64%. Sampling and
  one vote agreed on which tasks were solved
  even though the training paths differed.
  This is a weak test on the second machine.

All comparisons include practice. Verified the
model arrays, the archived frequency references
and deployment submissions. See `launch/dplive.py`,
`launch/dpgrid.py`, `launch/dpctyped.py`,
`launch/dpctest.py`, `launch/dptgrid.py`,
`launch/dptcheck.py`, `dpc-stack.json`,
`dpc-timing.json`, `dpc-typed.json`,
`dpc-audit.log` and `launch/plot-counting-solutions.py`.
2026-12-26 Pacific.

## Before using discarded expressions as lessons

When search merges a new expression with an earlier
one, their answers agree on the visible examples.
[Substituting one into the current solution](traced-alternative-fragments.md#equal-columns-hide-some-better-programs)
has little potential for correcting that solution.
But this calculation produced two explanations
for an intermediate result at almost the same time.
The first one to arrive is disproportionately likely
to be one the learner already knows. Can the second
explanation teach a choice the learner missed?

* Reproduce visible-only practice in order zero
  (25k, lifted, lazy call cache, 10% learned backward
  steps, refined joins, growing library). Save up
  to four distinct alternative expressions per
  retained value from the same computation. Prefer
  expressions no longer than the retained one and
  then lower cost. Keep up to 32 distinct replacements
  per answer. Substitute at one proper subexpression.
  Check that the original programs, work, updates
  and final parameters reproduce. Replay additional
  proposals on whole visible inputs with shared fuel
  before learning. Never read a grade when fitting.
* Freeze the vocabulary, its occurrence statistics
  and the searches. Change the evidence for primitive
  action costs at the final fit only. Expand learned
  actions just as in ordinary training. Compare the
  original choice, the shortest expanded explanation
  including the original (prefer it on ties), and
  spreading half of each eligible solution's weight
  equally across alternate explanations. Keep only
  replacements which preserve dependence on the same
  inputs and have at most one more action after
  expansion. Deduplicate after expansion. Include
  a mixture control that shuffles the alternate
  targets across eligible questions (seed 0)
  while preserving total action counts.
* Screen on training tune at 10k and 50k. First try
  the mixture. Predict at least half a point over
  the original learner at both limits, a positive
  change on 4+ at 50k and a lead over shuffling.
  Check the shortest variant against the same test.
  Before scaling, require at least 10% of submissions
  to have an eligible alternative, with different
  action counts on at least 5%. If the first screen
  fails, keep the original teacher. Otherwise time
  collection, fitting and deployment against ordinary
  learning with extra search covering both clocks,
  on excluded training groups across orders. No dev or
  test. Files under `checkpoints/learning-value-20261221/`
  in the main checkout. Prefix `eqa`. 2026-12-27 Pacific.

## The shortest explanation passes a first screen

The ordinary ungraded teacher found alternatives
within the same search for 64.12% of submissions.
The coverage after filtering and whole-program
checks was 53.63%. Primitive counts differed for
53.35%. Of the alternatives tested, 97.23%
survived replay. Only **2.46%** of answers had
a shorter expansion. Teaching just those changes
passed the screen on tune. The mixture failed.

| Targets | 10k | 10k at 4+ | 50k | 50k at 4+ | Wrong at 50k |
|---|---:|---:|---:|---:|---:|
| Original | 67.70% | 51.33% | 71.13% | 59.29% | 20.27% |
| Mixture | 67.35% | 51.33% | 71.48% | 60.18% | 19.59% |
| Shuffled mixture | 67.35% | 48.67% | 70.79% | 55.75% | 19.93% |
| Shortest | 68.38% | 52.21% | 72.16% | 61.06% | 19.93% |

The first parity check used the old teacher
without refined joins. It matched the attempted
operations and answers, but stored more completed
values on 23.48% of requests. The matched control
used refined joins. Programs, attempts, retained
values, executions and intermediate teaching
updates agreed. Its parameters also reproduced.
The deployment checks replayed every submission.
No cost claim yet. Under the campaign directory
see `launch/eqcollector.py`, `launch/eqaentry.py`,
`launch/eqagrid.py`, `launch/eqaverify.py`,
`launch/eqafit.py`, `extra-explanations.log`,
`equal-execution-control.log`, `eqa-fit.json`,
`eqa-results.json`, `audit-eqa10000.json` and
`audit-eqa50000.json`. 2026-12-27 Pacific.

### Before paying for shorter explanations

Change only the final price fit, after the last
practice update. Reproduce the tune fit to roundoff
and verify the returned programs. Avoid checking
paths that could never be shorter. For eligible
alternatives preserve the collector order and prefer
the original on ties. Report collection and fitting
cost with practice. Compare with original practice
and with shuffling just the selected **short**
replacement targets among affected questions,
preserving total primitive counts (seed zero).

* Use the same [excluded training groups](traced-practice-horizon.md)
  across practice orders with 25k ungraded practice
  and 125k deployment, refined joins throughout.
  Keep all original updates, generating groups and
  test requests fixed. Replay packed teacher actions
  and independently grade the deployments.
* Use fresh processes with warmed binaries, include
  setup and training, aggregate fold costs per order,
  report medians and individual coverage. Extend the
  cheaper original control in 25k steps through 250k
  until both CPU and elapsed cover the new teacher,
  also check coverage per order. If the new method
  is already cheaper keep 125k for both.
* Require at least half a point over both the
  equal-limit and first covering original control,
  an improvement on 4+ there and a lead over the
  shuffled fit at equal attempts. Report paired
  intervals by generating group and order sensitivity.
  A miss stops before dev. Prefix `eqb`.
  2026-12-27 Pacific.

## Shorter lessons do not improve the next search

**Keep the original labels.** Restricting replay to
strictly shorter candidates and updating only their
contributions to the final fit reproduced the pilot
parameters to roundoff, with identical answers.
On excluded training sources the mean share of
practice submissions that changed was 1.92%.
The advantage disappeared. No dev evaluation.

| Learner | Proposals | Solved | At 4+ | Wrong | Job CPU in seconds | Elapsed in seconds |
|---|---:|---:|---:|---:|---:|---:|
| Original | 125k | 75.45% | 60.53% | 17.81% | 167.55 | 26.91 |
| Shortest | 125k | 75.40% | 60.58% | 17.78% | 168.28 | 27.35 |
| Shuffled short labels | 125k | 75.47% | 60.72% | 17.78% | 167.62 | 27.43 |
| Original | 150k | 75.68% | 60.91% | 17.91% | 177.31 | 28.47 |

Against the original at 125k the change was
−0.05 points [−0.19, 0.08]. By order it was
0.00, +0.19 and −0.34. Against shuffling it
was −0.06 [−0.21, 0.08]. The shuffled learner
had the same total counts per primitive. The
first covering comparison at 150k gave −0.28
[−0.47, −0.10]. It covered CPU and elapsed even
per order, with headroom of 5.09% and 3.91% at
the medians. Do not read this coarsely spaced
comparison as an exact tie in cost. The equal
limit already failed to improve.

The practice paths, intermediate updates and
libraries matched across treatments. The ordinary
implementation reproduced the archived submissions.
All deployment grades replayed. Under the campaign
directory see `launch/eqbentry.py`, `launch/eqbgrid.py`,
`launch/paying-for-short-expressions.sh`,
`eqbgrid.log`, `eqbtest.json`, `eqb-frozen.json`
and `eqb-report.json`. 2026-12-27 Pacific.
