# Can the solver learn when to distrust an apparent solution?

## Before measuring headroom, 2026-12-21 Pacific

**Idea.** Search can learn what to do with evidence it can acquire
for itself. An apparent solution defines a model of how outputs will
change when we intervene on inputs. On training problems, relate the
predicted response of each plausible model to its success away from
the shown examples. At inference, use what these models predict on
cheap variations to make a choice. The variations have **no known
target**. They may also violate implicit input restrictions. A good
system should rarely overrule useful solutions.

There is substantial interference from [accidental agreement](traced-counterexample-teacher.md#what-the-teacher-verifies).
A [linear selector](traced-fragment-search.md#reranking-recheck-and-timing-calibration)
barely changed accuracy and cost much more. Different searches
with [agreement features](traced-fragment-search.md#the-ceiling-on-selecting-among-four-fits)
had too little headroom on longer tasks. Reconsider this with
a single shared chart and [learned functions](traced-open-search.md#the-contribution-of-executing-learned-functions).
The question comes from [behavioral tests](https://aclanthology.org/2020.acl-main.442/)
and [metamorphic testing](https://arxiv.org/abs/2312.15302).
Here the solver must infer which behaviors are plausible from
earlier searches. No additional user, oracle or reference program
answers questions at deployment.

### Upper bound

Use training groups only. Begin with the existing mine and tune
split on traced. On mine, use the corresponding counterexample
student trained outside each source fold, with the original
`folds.json` from the [open search](traced-open-search.md).
On tune use the full corrected student. No training on tune or
on evaluation tasks. No locked test. Use the unchanged actions
and example order, delayed execution, lifts, 10% joins, 50k
attempts. Keep searching within that allowance after a forward
match, for up to 4096 extra attempts or 32 shown solutions
including the first, whichever comes first. Also look at
earlier stops by truncating these traces. Check that first
solutions, first work and all misses agree with the ordinary
solver. Use separate capped processes. Joins that supply the
only match keep that answer. Independently replay all candidates
with the standard grader to measure headroom. A missing grade is
incomplete.

**Prediction.** A perfect choice among the proposals could
add at least 4 percentage points overall on mine, including
at least 2 points on problems with four or more reference
steps. Require both and positive headroom at 4+ on tune
before fitting a selector. This is potential from *training*
labels, never the solve score of a method. Record timing of
the larger chart. Estimate how much work accrues after the
first hit and how much a more selective policy could avoid.

### A testable predictor

If there is room, learn to prefer solutions from the alternative
set. Use only shown inputs and outputs, costs and paths from
the solver, its own models, and candidate behavior on synthesized
inputs as features. Compare first fit, program-only evidence,
and a model that sees both. Include simple controls which
ignore the change in outputs or ignore the task. Start with
regularized linear preferences and a small tree ensemble if
available. Give each training problem equal weight when comparing
correct and incorrect programs. Limit the tests to an explicit
prefix of the retrieved solutions. Include replay and choice
in search time, with additional interpreter calls charged.

Screen on tune. Require one percentage point over first fit,
positive change on longer tasks and a lead over giving baseline
search enough attempts to cover inference costs. To credit the
behavioral tests require a further gain over the same fit without
those features. Use fresh confirmation on excluded sources or
a preregistered dev comparison before any claim of generalization.
Report the cost of learning, and the generalization that remains
when no known whole solution can replay the task. Do not use
untried answer grades to decide when to stop at inference.

Keep logs and pilot code under
`checkpoints/learning-value-20261221/` in the main checkout.

## Headroom in the same chart

![Alternative solutions](../reports/learning-value-20261221/ceiling.png)

**The screen passes narrowly.** With perfect knowledge of
the grades, selection could add 4.09 points on mining and 3.37
points at 4+ steps. On tune the corresponding figures are
5.15 and 3.54 points. A prefix of up to eight fits retains
most of this potential. Stopping 512 attempts after the first
fit leaves 2.83 points overall on mining and 1.97 on longer
problems. Each grade was checked independently. The first
solution, first work and misses reproduced exactly, including
terminal joins. Further search costs 30.89% more attempts
in aggregate on mining and 27.51% more solver CPU.
The charts use the same cap per request, and generally stop
well before it.

See `launch/{alternatives-src/alternatives.patch,collect.py,alternative-answers-vh.sh,upperbound.py,plot-ceiling.py}`,
`vh{0,1,2,t}-{first,more}.json`, `vh{0,1,2,t}-labels.jsonl`
and `vh-proof.json` in the campaign directory.

### Choosing among fits

First compare offline on these saved trajectories, then run
the survivors including the cost of evaluating hypothetical
behavior. Limit the set to 2, 8 or 32 fits and the extra search
to 128, 512 or 4096 attempts. For a cheap preference model
try L2 penalties 2, 8 and 32 per sum of problem-averaged losses.
Also try shallow trees. Use a tie preference for the first fit
and test requiring a positive margin before switching.
No family, task identity, reference length or held-out inputs
in inference. Exclude tune from every fit. Evaluate choices
on tune as a screen, with cross-fitted mining readouts as
diagnostics where practical. The upstream policies for
the latter overlap across folds.

Vary the operands using edits, recombination between examples
and changes to individual leaves. Limit to eight probes. Try
evidence of execution success, agreement on new inputs as
in [execution-based selection](https://arxiv.org/abs/2204.11454)
and [CodeT](https://arxiv.org/abs/2207.10397), input use
and the preservation of relations observed on the original
examples. Compare to just program and search evidence with
the same training rule. Learn only from differences in
training grades. Use a deterministic prefix whenever possible,
and charge any abandoned probes. Give the first-fit control
60k, 75k, 100k or 150k attempts if needed to cover both clocks.
Retain the original advancement criteria.

## Fitting a preference rule on disagreements

**The tune winner loses on the other training groups.**
Shallow trees given only behavior on the artificial tests,
without search cost or program tokens, reach 74.91% on tune,
+1.03 points and +1.77 on 4+. This uses up to eight fits,
4096 further attempts and eight probes, with no margin before
switching. The same rule drops from 75.69% to 75.21%
overall and loses 0.56 points at 4+ when each mining fold's
selector only sees the other folds. The upstream search
policies for those other folds can include the current fold,
so this latter readout is diagnostic only.

Across the registered settings, the best tune change using
path features alone was +0.69 points, path with task or
validity +0.34, path plus agreement +0.69, path plus observed
relations +0.69 and the full feature set +0.69. The best
change on internal validation with all features was +0.39
points, losing 0.34 on tune. Each maximum is optimistic.
Tests use local edits, changing leaves or combining arguments.
No synthesized input has an oracle label. Program behavior is
evaluated in a bounded VM on requests generated only from
the shown stacks. No evaluation task or grade is used in fitting.

The live winner reproduces the offline choices exactly, with
27.36% more solver CPU and 23.76% more attempts used. With
the same collection and tree learner, program features give
73.88%, all features give 74.23%. Original 75k first fit gives
74.57% with 28.87% more solver CPU. At 100k the control
reaches 75.26%. The original 50k job included the first
compilation of its engine in this block. Check all clocks
again with warm binaries and rotating order, since the
75k comparison is close. Every grade checked.

See `launch/{probe-src/,behavioral.py,prepare-vh.py,pref-vh.py,export-judge.py,judge.py,judge-tune.sh,check-judge.py}`,
`vprep.jsonl.gz`, `vfit.json`, `vtree.json`, `vt-proof.json`
and `audit-vt.json`. The offline sweep overlapped a witness
replay. It supplies no timing comparison.

## Live repeats

![Deployment under a common policy](../reports/learning-value-20261221/choice.png)

**Stop the selector here.** The 75k control uses nearly
the same resources but misses coverage on median elapsed
(2.36 s vs 2.38 s). At 100k, first fit covers both median
costs and scores 75.26% vs 74.91%, with 68.14% vs 66.37%
on 4+ steps. The difference in scores is small, the tune
winner was selected here and transfer was already negative.
This fails even before charging for training a preference
model. Programs, choices and grades all checked on repeat.
See `launch/{repeat-judge.sh,plot-choice.py}`, `vr-proof.json`
and `audit-vr.json`.

## Would the solver recognize the answer again?

**Before trying a teacher without new labels, 2026-12-25
Pacific.** A program fits every observation, but its behavior
on fresh inputs might suggest a *different* program to the
very solver that found it. Test this feedback loop. It is
inspired by the ambiguity in [pragmatic program synthesis](https://arxiv.org/abs/2007.05060)
and by [round-trip evaluation](https://arxiv.org/abs/2402.08699).
No model of a helpful user is assumed. To stay cheap,
estimate recognition with the existing conditional action
model, without running another search.

* Use the earlier archived alternatives and their frozen
  price predictors. Apply each candidate to the same
  [hypothetical inputs](#choosing-among-fits), generated
  solely from the shown inputs. Use the common subset
  where the candidates have defined answers and keep
  the first program if there is little information.
  Compare on the new pairs alone and on a combined panel
  of real and hypothetical pairs. Require at least two
  shared defined probes. Do not claim to know the true
  answer on any probe.
* Ask the learner to predict the operations it would use
  to reproduce the hypothetical examples for candidate i.
  Score **every** candidate j under that prediction. Score
  higher if more likely. Test sum over non-read operations
  and mean per operation, treating a read as the usual fixed
  price for sum, and retaining the first fit if a candidate
  has no priced operations for the mean. Use log probabilities
  before rounding.
* Compare the score each program gives itself and how much
  that score changed from the original question. Also try
  the margin of self score over mean competing scores, and
  the improvement in margin from original to hypothetical.
  Keep ties in original order. Primary rule is largest
  self margin on the combined panel using sums. Use the
  prior and original score alone as controls and shuffle
  the association between program and probe predictions.
  The existing price predictor was trained without access
  to the evaluated groups. Fit no new learner.
* Measure this on the original alternatives on tune and
  the pooled excluded groups at 50k. Start with up to
  eight fits, 4096 additional attempts after first fit
  within the original cap, and test 128 and 512 for cost.
  Count a change only within that prefix. Predict at
  least one point gained on tune, half a point on excluded
  groups, positive on 4+ and above the original and
  shuffled controls. Require those together before timing
  live with debited probe calls, followed by the same
  covered-cost checks and fresh excluded-source confirmation
  as before. This is an exploratory replay with repeated
  access to mining outcomes. Keep dev and locked test closed.

## Recognition adds little even before charging for probes

**Stop at replay.** With the primary rule, the learner
recognized its own program often enough for +0.25 points
on previous excluded-source searches, with no change at
4+. On tune the same rule gains +0.34 points and loses
0.88 on 4+. Cyclically shifting the predictions between
programs does better on tune.

| Evidence used for choice | Tune | 4+ | Excluded groups | 4+ |
|---|---:|---:|---:|---:|
| First answer | 73.88% | 64.60% | 75.69% | 60.96% |
| Marginal prices | 74.23% | 63.72% | 75.65% | 60.96% |
| Original question | 74.23% | 64.60% | 75.50% | 60.81% |
| Recognition margin | 74.23% | 63.72% | 75.94% | 60.96% |
| Shifted predictions | 74.57% | 64.60% | 75.84% | 61.10% |

The table allows up to 4096 more attempts after the first
fit within the 50k cap. Limiting that to 128 gives 75.99%
on excluded groups, still short of the criterion. No
combination of panel, scoring rule and work limit meets
both solve thresholds. We used only the shared defined
probes for each eligible prefix, retained the earliest
answer on ties, and kept the original answer when fewer
than two probes were usable. The controls using marginal
or original prices do not require probes. Live cost and
further confirmation remain unmeasured.

See `launch/{recognize.py,recognize-cy0.sh,behavioral.py,probe-src/}`,
`cy0.json`, `cy0.jsonl.gz` and the earlier proof of
candidate grades in `vh-proof.json`.

## Can the solver detect an accidental answer by changing its intermediate values?

### Before intervening on a computation, 2026-12-26 Pacific

The [previous selector](#headroom-in-the-same-chart) ran each
program on new inputs and observed the output. Try an
intervention *inside* the program. Borrow a value from
another example for just one occurrence of a computation
and see what happens to the output. Then replace every
occurrence together. For example, subtracting a quantity
from itself makes an answer look sensitive to each use
of that quantity, but the two effects cancel when both
copies change. A stable program is not always right.
Learn from verified and rejected programs how informative
these changes actually are. This borrows the idea of
[interchange interventions](https://proceedings.mlr.press/v162/geiger22a.html).

1. Use `vh{0,1,2,t}-labels.jsonl` from the earlier 50k
   searches. Match the first answer, miss and alternative
   set to the audited archives. Use at most eight fits
   and 4096 further attempts with a second screen at
   512. Use the original shown pairs only for the probes.
   Expand the expression using the actual vocabulary for
   each fit. Treat a learned call as one action. Include
   input reads as potential intervention sites. At every
   nonconstant proper subtree, swap each ordered pair of
   distinct observed values. Record whether the output is
   preserved, changes to the donor's answer, takes some
   other value or becomes undefined. Condition also on
   whether the original outputs agree. Summarize over
   positions by means, minima and maxima.
2. First estimate the oracle gain if only a correct option
   with a different intervention summary from the first fit
   could be chosen. Also measure where swapping all repeats
   together differs from the single replacement, and the
   potential for that distinction. This is a bound on a
   decision with access to those summaries and the grades.
   Require at least a point overall on the mining groups
   and a positive change at 4+ to fit a predictor. If
   linked occurrences offer less than half a point of
   distinct headroom, focus on the single intervention.
3. Fit a linear preference to pairs of verified and rejected
   programs from the same task, weighting tasks equally.
   Use the earlier regularization of 8, with 2 and 32
   as checks. Also use the earlier shallow tree classifier.
   Compare ordinary trace features alone, adding swaps,
   swaps alone, whole-input probes alone and adding swaps
   to those. Include randomizing the intervention results
   of each site within its operation and value type,
   separately by fold, with the same pool of locations.
   Use the same order and keep the first proposal on ties.
   Do not look at tune outcomes to decide how to fit.
   Use the longer window and single-swap augmentation of
   ordinary trace features for the primary linear test.
4. Use the same cross-validation as before on training folds
   and a separate evaluation on tune after fitting the
   whole mining side. Preserve the caveat about shared search
   teachers across folds. Require a point of net gain with
   positive 4+ change on both checks for live experiments.
   To credit intervention require a lead over ordinary
   features and the shuffled comparison. Pay for training,
   probing and collecting more candidates against enough
   extra baseline search to cover CPU and elapsed before
   claiming a fixed-compute gain. Keep the locked test closed.

See `checkpoints/learning-value-20261221/` for pilot artifacts.

### Interventions reveal ambiguity but rarely settle it, 2026-12-26 Pacific

[Which first answers did the predictor overturn?](../reports/learning-value-20261221/swapped-values.png)

With 4,096 further attempts inside 50k, first-fit errors
with a correct alternative accounted for 3.75% of mining
requests. On 3.07% of all requests (2.95% at 4+) at least
one such alternative had a distinct single-swap summary.
A grader choosing among these alternatives could raise
75.69% to 78.76%. Changing every copy at once changed
some features for 31.13% of requests, but added **zero**
distinguishable fixes. On tune single swaps could recover
3.78 points out of 4.47 and joint swaps again added zero.
Rounding to ten decimals gave identical bounds.

| Rule | Mining | 4+ change, points | Tune | 4+ change, points |
| --- | ---: | ---: | ---: | ---: |
| Keep first | 75.69% | 0.00 | 73.88% | 0.00 |
| Trace | 74.67% | −1.69 | 72.51% | −0.88 |
| Also swap one location | 75.35% | −1.12 | 73.20% | −1.77 |
| Also swap repeated copies | 75.35% | −0.98 | 72.51% | −2.65 |
| Shuffle single swaps | 73.11% | −2.81 | 72.85% | −1.77 |
| Probe whole inputs | 74.91% | −0.70 | 74.23% | +0.88 |
| Probe inputs and swap | 74.96% | −1.26 | 73.88% | 0.00 |

Adding swaps to observed values beat the shuffled control
on both partitions. However it fixed 1.27% and broke 1.61%
of mining requests. Even the best increase on mining across
all registered preference rules was only 0.24 points here.
With 512 further attempts a tree using single swaps did
better (+0.63 on mining and +0.69 on tune), but fell 0.88
points at 4+ on tune. Keep first fit. The ability to change
an answer and the ability to identify a better one are
separate requirements.

These are offline choices before charging for either the
extra answers or the probes. Folds hold out sources from
the preference fit and from the corresponding search
teacher. Different folds still share teachers' training
data. Training labels and grade checks were kept out of
the intervention worker. Every replay agreed with the
shown answers, including decomposed calls. The input
and path controls reproduced the earlier results.

See `launch/{intervene.py,intervene-test.py,swdata.py,swfit.py,swsens.py,plot-swapped-values.py}`,
`swap-trace.{json,jsonl.gz}`, `swap-ranks.json`,
`swap-sensitivity.json`, `swap-input.log` and `vfit.json`.
The input check verified the paths and archived labels
before replay. A refused swap counts as undefined.

## Can reusable computations identify the better answer?

### Before scoring the archived programs, 2026-12-26 Pacific

[Learned functions](traced-open-search.md) change what
programs the solver finds. Can it also use past solutions
to decide **which program to trust**? Count subtrees of
verified programs from practice, expanding the learner's
own function calls and representing every variable read by
the same leaf. Give each program credit for every way to
assemble it from old computations, including overlapping
ones used in different derivations. This uses the idea
of [adaptor grammars](https://proceedings.neurips.cc/paper/2006/file/62f91ce9b820a491ee78c108636db089-Paper.pdf).
No change to the search or to the library.

* Use the [archived alternatives](#upper-bound) on the
  excluded training sources with exactly the verified
  trajectories that taught the corrected student for the
  corresponding fold. Check the earlier model weights and
  definitions against the previous fits. No training on
  tune, dev or test. Count each occurrence. Let the base
  score be the log probability of the tree under independent
  node labels with add-half smoothing. At every node mix
  that label model, recursing on children, with a 10%
  chance of using a whole cached subtree sampled by
  frequency from the nonleaves. Sum the alternatives exactly
  bottom up. Add half the difference in log probability
  between the two models to the solver's original score
  (negative search cost divided by two).
* Choose among the first eight shown fits within 4096
  further attempts. Compare 512 further attempts, and
  the full collection at both windows. Compare the
  original ranking, independent label probabilities,
  exact full-tree reuse only, reuse below the root only,
  and using the best derivation instead of summing. Check
  full and quarter strength, mixture weights 1% and 50%,
  and keeping input positions distinct as sensitivity.
  Prefer the first hit on ties and keep it unless the new
  score wins by one natural log unit. Check zero margin
  too. Count an answer changed only if the program changes.
* Predict fewer unnecessary switches than with
  [agreement](traced-agreement-across-searches.md). Require
  half a point of gain with a positive change at 4+ for
  a live budget test. Compare gains from fixing mistakes
  with losses on correct answers. Check the source-paired
  intervals, report the best sensitivity separately, and
  never report an offline selector as a compute win. If
  promising, charge the extra search, scoring and training
  before assessing deployment value against a longer
  single search. Evidence in the same directory, prefix
  `treevote`.

### Reuse protects some good answers but misses most repairs

![Tree scoring and agreement on identical menus](../reports/learning-value-20261221/familiarity.png)

**Keep the first fit.** Scoring all possible ways to reuse
verbatim computations yields 75.60% vs 75.69%, −0.10 points
[−0.44, 0.24] on excluded training sources. Longer programs
gain 0.28. The rule changed the submitted program on 3.51%
of requests. It repaired 0.24% of requests and broke 0.34%,
out of 3.75% that admitted a repair.

On the same choices, voting by matches on fresh inputs
changed fewer programs (2.00%) but broke 0.63% and fixed
0.34%. The probes confirmed 99.22% of candidates tested
on shown pairs. As [before](traced-agreement-across-searches.md#voting-fixes-almost-as-many-mistakes-as-it-introduces),
refusals get no credit. Neither strategy paid for generating
more programs in this diagnostic.

Keeping variable positions gave the best sensitivity,
+0.10 points [−0.29, 0.49]. Eliminating the margin cost
0.44 points relative to the original and full strength
cost 1.12 points. No setting or collection window qualified.
Using a computation to construct answers can be useful
even when seeing it again says little about correctness.

Verified historical model parity, candidate labels by
digest, training membership, practice audits and the
original programs and grades. See
`launch/{treevote.py,mbrmatched.py}`, `treevote.json`
and `treevote-mbr.json`. The candidate caps were the
same for both methods. The earlier agreement test
also reserved work for probes.

## Before comparing a program's local and global domains

Can we distinguish a legitimate condition
on the inputs from an accidental fit? A
program that requires a nonempty sequence
may be appropriate when all examples have
that property. A program requiring the sixth
element may be too brittle. The
[size principle](https://sites.socsci.uci.edu/~lpearl/courses/readings/TenenbaumGriffiths2001_Bayes.pdf)
favors a smaller compatible set under strong
sampling. Here it is unclear whether the inputs
were drawn that way. Look for programs that
usually work near the task but are less likely
to work in general. This tests an assumption
about examples, separate from [asking what a
speaker intended](https://papers.nips.cc/paper/2020/file/99c83c904d0d64fbef50d919a5c66a80-Paper.pdf).

* Use the original 50k candidate traces on
  mining groups and tune. Keep up to eight
  fits within 4096 extra attempts, with 512
  as a cost sensitivity. Preserve join answers
  and prior misses. Check digests against the
  independent regrading. Use the original
  proposed inputs from edits and recombination
  for a local sample. For the other sample,
  take shown inputs of the same top-level
  types from other questions in the training
  complement. Exclude the question itself and
  its source from the background when fitting.
  Use up to 16 distinct inputs in each set,
  ignoring shown inputs. Neither the programs
  nor this test see the graded input pairs.
* Count a hit when the bounded interpreter
  returns the shown output kind. If the
  interpreter cannot reproduce the shown
  answers for an option, keep the original
  on that problem. Use add-half smoothing.
  Primary evidence is log local probability
  minus log background probability. Compare
  each term alone, the opposite sign, and
  interchanging programs cyclically. Assign
  no evidence when either panel is empty.
  Add twice the evidence to negative search
  cost divided by two. Also compare evidence
  alone and quadruple instead of double.
  Retain earlier search order on ties. On
  questions with a correct and a wrong option
  compare their first representatives directly.
  Count tied evidence as half credit.
* Learn how to weight both logs by predicting
  verified success from untrained practice with
  100k attempts. Fit regularized logistic
  regression on the two logs and the logs of
  one plus attempts, actions and emitted length.
  Standardize on the fitting set, penalize with
  16 in summed loss, leave the intercept free.
  Compare work alone, logs of the two probabilities
  alone, full, and full with only the contribution
  from the probabilities transferred to the
  original score. Use the training complement
  for each excluded source and full mining
  for tune. Fit only on actual submissions.
* Predict better recognition of the right
  choice than either term alone. For a live
  trial require a gain of half a percentage
  point with 4+ ahead and at least a tie on
  tune for the primary or a learned rule.
  Require a lead over the simpler control to
  credit the new evidence. Check uncertainty
  by source. If this fails, separate lack
  of discrimination from lack of useful
  occasions to switch. These are diagnostic
  comparisons on reused traces. No dev or
  locked test. Prefix `d28eo` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## The local domain seldom distinguishes competing answers

![The domain comparison and learned choices](../reports/learning-value-20261221/local-and-global-domains.png)

**Keep the original order.** Adding the log
ratio of local to background success moved
75.69% to 75.74% on excluded sources. The
difference was +0.05 percentage points
[−0.15, 0.25] and 4+ fell from 60.96% to
60.81%. Tune went from 73.88% to 73.54%.
This misses the target before paying for any
extra search or probes.

| Score | Solved | Fixed | Spoiled | Right in a pair | Tune |
|---|---:|---:|---:|---:|---:|
| Original | 75.69% | — | — | 81.03% | 73.88% |
| Add local relative to background | 75.74% | 0.15% | 0.10% | 81.25% | 73.54% |
| Add local | 75.74% | 0.05% | 0.00% | 81.14% | 73.88% |
| Add preference for narrow domain | 75.79% | 0.19% | 0.10% | 81.47% | 73.54% |
| Ratio alone | 72.92% | 0.49% | 3.26% | 47.54% | 71.48% |
| Learned from work | 74.53% | 1.27% | 2.44% | 77.79% | 71.82% |
| Learned from both | 74.33% | 1.46% | 2.83% | 77.12% | 72.51% |
| Add learned domain terms | 75.74% | 0.05% | 0.00% | 81.25% | 73.54% |

* **There were choices.** The wider window gave
  alternatives on 65.17% of the excluded questions.
  The panels were usable on 98.21% of those.
  Choosing perfectly could reach 79.44% overall.
  The new score changed programs on just 0.49%.
  In the shorter window it gained 0.15 points
  and tied at 4+. It still lost 0.34 on tune.
* **The evidence was weak.** Compare the first
  correct and first wrong alternatives, with
  half credit on tied scores. Among those pairs,
  the ratio by itself distinguished only 23.21%
  and chose correctly on 39.42% of those. Local
  success alone distinguished 12.05% and was
  right on 72.22% of those. The preference for
  a narrow domain distinguished 22.10% and was
  right on 25.25%. The original score already
  distinguished 91.96% of those pairs.
* The full model learned a positive coefficient
  on local log success and a negative one on
  background log success in every fit. A
  direction that predicts successful submissions
  in untrained practice may not distinguish
  alternatives found by a stronger solver.
  Conditions overlap and the traces have been
  used repeatedly. Fixed and spoiled refer to
  shares of all excluded problems. See
  `d28eo-frozen.json`, `d28eo-results.json`,
  `launch/d28eodom.py` and `launch/d28eogrid.py`
  in the campaign directory. 2026-12-29 Pacific.

## Before learning a preference by hiding examples

[Hiding part of a question](traced-counterexample-teacher.md#can-each-request-supply-its-own-test)
let the learner decide whether to study its
own answer. Now teach it to **rank competing
solutions**. Give a fixed search part of a
practice question and check every solution on
the remaining shown examples. A solution that
still works supplies a preferred alternative
to one that fails. Can this evidence transfer
to a different solver on full questions?

* On training mine only, hide one example
  or show a random half rounded up. Try two
  draws of each with seed 804071. Keep original
  example order and use unique splits of
  nonempty questions. Use the lifted fixed
  vocabulary, 10k forward attempts and at
  most eight hits. Replay on shown examples
  with the ordinary interpreter. Record failed
  replays. No external grades for learning.
* Fit the existing [pairwise ranker](../experiments/traced_fragments/rank.py)
  with L2 penalty 8, weighting each exercise
  equally. Compare all features, removing
  position and price, using just operation
  identities, or just shape and support with
  position and cost. Compare the two hiding
  policies separately, and a control with
  randomized preferences. Check held-out
  exercises and the [same archived alternatives](#headroom-in-the-same-chart)
  from the learned solver. Default to its
  first eight fits within 4096 further
  attempts. Check 512 extra attempts and
  requiring a logit advantage of one as
  stricter comparisons. All offers and misses
  of the original solver stay in the denominator.
* Keep generating sources disjoint for
  preference training, including upstream
  search for its labels. Tune receives a
  ranker fitted on mine only. Use no family,
  reference or additional inputs in decisions.
  Freeze rankings before scoring. Measure
  paired changes in solves, rescues and losses,
  and preference on programs with differing
  grades. Pairing by source is descriptive
  because training folds overlap.
* Predict gains on hidden exercises. Require
  0.50 points on ordinary answers in both
  training splits, positive change on 4+ and
  positive lower paired bound on excluded
  sources to justify timing the additional
  search. Do not treat a preference score as
  a solve gain. No dev or test. Prefix `d28hu`
  in the same directory. 2026-12-29 Pacific.

## Hiding examples teaches a preference that loses on ordinary questions

![Preference on hidden examples and ordinary questions](../reports/learning-value-20261221/learning-to-rank-from-subsets.png)

Training only on the examples restored after
search raises success on new exercises by
**0.52 points [0.18, 0.88]**. Choosing between
the original solver's answers instead loses
**0.49 [−0.93, −0.09]** on excluded sources.
First fit remains the default.

| Rerank in replay | Hide one | Show half | Ordinary, excluded | Ordinary, tune |
|---|---:|---:|---:|---:|
| Keep first | 56.28% | 47.25% | 75.69% | 73.88% |
| All features | 56.36% | 48.22% | 75.21% | 73.54% |
| Remove order and prices | 56.23% | 48.05% | 75.30% | 71.82% |
| Operation names only | 56.11% | 47.54% | 73.02% | 70.45% |
| Shape and support with order and prices | 56.28% | 47.42% | 75.50% | 73.88% |
| Train on hiding one only | 56.28% | 47.86% | 75.55% | 74.91% |
| Train on showing half only | 56.38% | 48.42% | 75.35% | 73.88% |
| Randomize preferences | 55.38% | 43.79% | 72.58% | 69.42% |
| Require a logit advantage of one | 56.26% | 47.61% | 75.74% | 73.88% |
| Perfect choice | 57.87% | 54.68% | 79.44% | 78.35% |

* Hiding one example produced a contrast
  on 5.82% of practice searches. Showing half
  produced one on 21.77%. All replayed on
  the subset used for search. When two fits
  differed in correctness the ranker favored
  the right one 70.12% of the time on held-out
  exercises. On ordinary excluded questions it
  still preferred 64.93% of correct alternatives
  but **rescued 0.24% and spoiled 0.73%** of
  first answers. The first answer is a strong
  competitor. On 4+ it fell from 60.96% to
  60.53%. Restricting ordinary alternatives to
  512 extra attempts gave 75.26% on excluded
  sources and 73.88% on tune.
* Labels for fitting were acquired by a fixed
  solver. The ordinary archive used a learned
  solver at a larger allowance with the entire
  question. These differences are confounded.
  No timing or dev case. Registration
  `45578783`, `launch/d28humine.py`,
  `launch/d28hufit.py`, `launch/d28huscore.py`,
  `d28hu-mine.json`, `d28hu-frozen.json`
  and `d28hu-results.json`. 2026-12-29 Pacific.

## Before separating the change in search from the change in evidence

Cross the two changes on excluded sources
and on tune. Hold vocabulary, attempts,
candidate limit and solver fixed. Freeze
the previous judge, including the folds it
used. No training from evaluation grades.

* Use the exact practice solver with full
  questions at 10k, and compare it to full
  questions with learned prices only, from
  the [one-pass models](traced-revising-practice.md).
  Apply those prices by operation name on the
  same fixed vocabulary, without learned
  functions. Fit prices only outside the
  source fold and outside tune. Use the
  displayed subset for all price inputs.
* On excluded sources also replay the half
  exercises with and without learned prices.
  Check the fixed cells against the previous
  archive. Score ordinary answers with the
  independent grader. Do not count a failed
  search or an answerless question as a
  preference. Keep all questions for solves.
  Check mixed pair accuracy for simply
  preferring earlier fits as a control.
* Predict less gain under learned prices even
  on the same exercise. If the full fixed
  solver gains at least 0.50 points on both
  splits, compare directly training action
  prices with that gain. Require positive
  change on 4+ and a positive lower bound
  on excluded sources with learned prices to
  pursue timing. If success depends on
  hiding answers, seek a better source of
  comparisons. No dev or test. Prefix
  `d28hv`, same seed. 2026-12-29 Pacific.

## Learned prices and a final preference can help together

![Matched short searches with the frozen judge](../reports/learning-value-20261221/judging-with-better-prices.png)

**The sign reversal does not follow from
learning prices.** At the same 10k cap on
ordinary excluded questions, changing prices
alone gained 10.03 points [8.39, 11.70].
Reranking their proposals added 0.54 points
[0.05, 1.06] and improved 4+ from 37.50%
to 38.76%. That last gain needs a cost check.
On tune the same rule lost 0.34 points
[−1.57, 0.73].

| Evidence | Prices | First fit | Reranked | Earlier wins on mixed pairs | Judge wins on mixed pairs |
|---|---|---:|---:|---:|---:|
| Half | Fixed | 47.25% | 48.22% | 60.89% | 70.31% |
| Half | Learned | 55.19% | 56.45% | 59.36% | 70.38% |
| Full | Fixed | 49.68% | 49.93% | 67.07% | 72.17% |
| Full | Learned | 59.72% | 60.25% | 61.67% | 66.78% |
| Tune | Fixed | 45.02% | 45.36% | 73.17% | 75.24% |
| Tune | Learned | 56.70% | 56.36% | 62.02% | 63.59% |

* The first four rows use excluded training
  sources. The fixed half-exercise decisions,
  programs and labels reproduced exactly.
  Holding the shown examples fixed, the effect
  of learning prices on the reranking gain
  was +0.29 points [−0.38, 0.96] with half the
  evidence and +0.29 [−0.24, 0.82] with all
  of it. The original negative result also
  changed the vocabulary, search allowance
  and solver.
* Every submission replayed on the shown
  subset. The frozen judge sees no grades on
  its evaluation requests. The learned prices
  came from the earlier model trained outside
  each fold and were projected to the same
  primitive menu. No joins or learned functions.
  Rounding is independent across columns.
  Registration `caa6bd13`, `launch/d28hvgrid.py`,
  `launch/d28hvscore.py`, `d28hv-frozen.json`,
  `d28hv-checked.json` and `d28hv-results.json`.
  2026-12-29 Pacific.

## Before charging for each additional answer

On excluded training sources only, time the
learned-price 10k reranker against first fit on
the same full requests. Both start with the
same fitted prices and prepared inputs. Charge
price inference, search, materializing returned
programs and decisions. Warm the native build.
Run each timed cell in a new process with a
single thread, three trials in rotated order.
Verify decisions against the earlier archive
and score longer controls independently.

Compare first fit at 10k, 12.5k and 20k. If
the smaller increase already pays for more
solves within both clocks, stop there. Else
check 15k, 25k and 35k if needed to cover
the reranker. Require the solve advantage to
survive at least the highest affordable rung
on CPU and elapsed, including a positive
paired lower bound, to proceed. The preference
learner's separate exercise collection and
fitting are extra. If inference alone loses,
further charging them can only make the case
weaker. Expect the control to win. No dev
or test. Prefix `d28hw`. 2026-12-29 Pacific.

## A larger first search wins at lower cost

![Time and accuracy of reranking compared with a longer first search](../reports/learning-value-20261221/cost-of-the-last-decision.png)

**Spend the extra time on the first search.**
At 20k first fit reaches 62.74% against
60.25% for reranking at 10k, a gain of
2.48 points [1.57, 3.41]. Median CPU is
21.06% lower and elapsed 21.05% lower.
Reranking reduces wrong answers.

| Forward only | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| First fit at 10k | 59.72% | 37.50% | 12.27% | 17.11 | 17.94 |
| Rerank at 10k | 60.25% | 38.76% | 11.74% | 35.25 | 36.92 |
| First fit at 12.5k | 61.23% | 38.90% | 12.57% | 20.47 | 21.55 |
| First fit at 20k | 62.74% | 40.45% | 13.74% | 27.83 | 29.15 |

Even 12.5k beats reranking by 0.97 points
[0.24, 1.71] with lower costs on every
trial. First programs, work, choices and
grades matched the earlier searches at 10k.
All submissions regraded. This is an excluded
training comparison with fixed primitives
and learned prices. The judge would also need
the exercise collection and fit. The research
drivers took 105.11 and 5.82 CPU seconds
respectively, including verification,
cross-fitting and controls. Those costs are
outside the table and unnecessary to settle
the decision.

Registration `09df85b1`. See `d28hw-times.json`,
`d28hw-checked.json`, `d28hw-results.json`,
`launch/d28hwcell.py`, `launch/d28hwruns.py`,
`launch/d28hwscore.py`, `d28hu.time` and
`d28hufit.time`. 2026-12-29 Pacific.
