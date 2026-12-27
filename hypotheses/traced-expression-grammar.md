# Does learning a tree grammar beat learning word prices?

## Registration, 2026-12-20 Pacific

The [word policy](traced-fragment-search.md) learns which operations
occur in programs found by search. It gives every read of the input
the same cost and ignores the role a fragment plays in its parent.
I predict that learning a few structural preferences from those same
trees improves search on new problems, especially on longer programs.

Use the shown I/O and the same verified, non-tuning mining trajectories
that trained `clean-p2.npz`. As in [DeepCoder](https://arxiv.org/abs/1611.01989),
predict program properties to prioritize enumerative search. Use
[PHOG](https://proceedings.mlr.press/v48/bielik16.html) as motivation
for trying small contexts. No reference code, source metadata, grader
calls or information from other evaluation tasks during solving.

1. **Reads as grammar productions.** Fit the choice of a word or a
   read with the same features, regularizer and log-linear model.
   Compare one output vocabulary with a grammar conditioned on whether
   a node should produce a list or an integer. Use the parent operand
   type or goal type to supervise each occurrence. Choose among
   compatible input positions uniformly. For polymorphic words use the
   more common training type and report the approximation. Try half
   and full weight relative to the original prices. Check the value
   of predicting the read rate vs a fixed rate and of pricing the
   choice of input position.
2. **Parent context.** Count how often a particular operation or a
   read is used in each operand slot. Pool symmetric slots. Shrink
   toward overall child frequencies. Favor edges seen more than their
   base rate, clipping the adjustment to avoid excluding new
   compositions. Try 1 and 2 cost units per nat, shrinkage of 8
   pseudo-observations, and an occurrence-only alternative. Compare
   to shuffling contexts across compatible slots and to the
   unmodified policy at the same budget. Check an implementation with
   all adjustments zero. Account for the time and memory of ordering
   combinations.
3. **Learned functions.** If either approach wins on the base library
   and works better than [reusing functions](traced-open-search.md)
   alone, also train it on the compressed trees.

The first trial needs no change to the search. Let a read with
output type t cost r(t). Give each word of output type t an adjustment
of 3 − r(t), plus r(a) − 3 for each argument type a. The adjustments
cancel along internal edges, leaving only a fixed root offset and
the desired price on read leaves. Rounding and clipping to [3,24]
apply after combining terms. The enumerator still charges three
units for a literal read.

Measure on traced train only, using the same nonoverlapping
mine/tune groups. Give the new method and all controls the [delayed
solver](traced-open-search.md#both-operands-on-tune), lifted words,
10% joins, and a shared 20 ms clock with at most 50k attempts. Also
use 10k and, for promising variants, 50k without a clock. Test the
cheap read calibration before paying for context indexing. Apart
from learning, controls use the identical solver and terminal checks.

Screen for +1.5 points on the equally weighted supported bands at
20 ms or 10k over the original learned prices, with no loss on the
average of 4–5 and 6–8. Alternatively require 15% savings on solver
CPU and wall with no score loss. Compare to the nearest cheaper
control with enough extra work to cover both solve costs. Recheck
20 ms winners against interleaved same-policy repeats. Confirm on
mining groups excluded from fitting or a held-out source before
attributing a gain. Freeze any dev comparison before running it.
All new output under `checkpoints/traced-open-20261220/` in the
main checkout, including the pilot source under `launch/`.

## First screens

The cost of reading an input learns little on its own. At 10k
attempts the best interpolation on tune is 67.70% → 68.73%
(65.79% → 66.54% balanced) at half weight without type splitting.
CPU rises from 3.62 to 3.83 s. Full weight gives 68.38%, tying
the version ignoring input position. The typed model reaches just
63.92% despite assigning the less common return type to only
0.39% of non-read occurrences. A fixed read probability within
each type restores 68.04%. At 20 ms no model improves the 62.59%
balanced control by even half a point. Stop the read variants.
Evidence `launch/{gram.py,gram-screen.sh}`, `grammar.npz` and
`gram-*.json` at c241300.

The cost of the parent-child combination looks more promising.
The pilot estimates the log ratio of the probability of a child
operation in its specific operand slot to its probability in a
random slot of that type. It clips adjustments to −2 through +4
per slot, incorporating each slot's best discount into the base
word price (floor 1). Copies share a child symbol. Forward search
orders shifted groups but keeps just the first representative per
effect. This can prune an alternative that would be cheaper inside
a later parent. Final joins include both edge costs when comparing
proposals. The all-zero model exactly reproduces ordinary search
at 10k, including program and attempt counts.

| Tune | 20 ms | 20 ms balanced | 10k | 10k balanced | 10k balanced 4–8 | 10k CPU s |
|---|---:|---:|---:|---:|---:|---:|
| All zero | 65.64% | 63.25% | 67.70% | 65.79% | 50.72% | 3.62 |
| 1 unit per nat | 65.29% | 63.35% | 70.10% | 69.06% | 57.24% | 5.29 |
| 2 units per nat | 66.67% | 64.86% | 70.79% | 69.56% | 57.88% | 4.99 |
| Shuffled, 2 | 61.86% | 59.39% | 67.01% | 65.14% | 51.36% | 5.21 |
| Discount seen edges | 63.57% | 60.75% | 65.64% | 63.62% | 48.60% | 3.17 |

An initial import check caught the default solver instead of the
scratch one before any search. The corrected runs explicitly load
the scratch engine. Fresh grading agrees on 100% of returns.
Evidence `launch/{edge.py,edge.patch,context-b.sh}`, `edge.npz`,
`edge-*.json`, `audit-edge.json` and `context.log`.

### Cost follow-up

Discounting an operation to cost 1 forces the delayed search to
complete intermediate results early. Try keeping the old minimum
of 3. Compare with the unrestricted discounts, their shuffled
control and the unmodified engine. Repeat 20 ms in alternating
order. Check 10k and 50k, and give the original engine 15k, 17.5k
and then 20k if necessary to cover both costs. Also compare at
10k to the function library alone. Continue if the original gate
holds at a matched cost with a positive long-task change, including
against the library at that cost. If the library wins overall but
loses on long tasks, test the combination on tune before dropping
the idea.

### Matching context cost

The extra ordering is useful but expensive. At 10k the contextual
model reaches 70.79% with 5.30 s wall / 5.05 s CPU. The first
original-policy budget covering both is 20k at 69.42%. The equally
weighted score changes from 67.72% to 69.56% and the 4–8 average
from 54.94% to 57.88%. Keeping the minimum word price at 3
reaches 70.45% with 4.97 / 4.76 s and 54.30% on 4–8.
At 20 ms the median balanced score moves from 62.35% to 64.67%.
At 50k the original reaches 73.20% vs 73.54% with context,
which consumes 14.55 CPU seconds. Replays agree 100%.
See `launch/{context-compare.sh,edgeplus.py}`,
`ep-*.json` and `audit-ep.json`.

The previously learned functions already reach 71.48% at
15k with 4.15 / 3.93 s and a 57.50% 4–8 average. This is
above the contextual policy overall but slightly below it on
long tasks. Test whether the advantage on 4–8 adds to the
library. Fit the same context counts on compressed trees. Compare
2 units per nat, the price floor of 3, and 1 unit per nat against
the library without context on tune at 10k, 20 ms and 50k. Include
a shuffled 2-unit control at 10k and 20 ms. Compare 10k to 20k then
25k with the library alone to cover cost. Apply the original
criteria against the library for deciding whether to confirm.
The uncompressed contextual policy remains a diagnostic.

### Context on compressed trees

Stop on tune. At 10k the floor-3 version reaches 71.48% with
4.28 s wall and 4.08 CPU, vs the library alone at 70.79% with
3.16 / 3.01 s. The latter already reaches 71.48% at 20k
and 71.82% at 25k. Its 4–8 score at 20k is 57.50% vs 56.22%
with context. At 20 ms the best adjusted score ties 68.04%,
at higher cost. At 50k the 1-unit variant gains 72.51% → 73.54%
but costs 13.68 vs 9.38 CPU seconds. All returned programs
regrade consistently. See `launch/{edgecombo.py,context-combo.sh}`,
`edgecombo.npz`, `ec-*.json`, `audit-ecombo.json`. Retain the
simpler solver. The [next experiment](traced-fast-bootstrap.md)
instead attacks the cost of obtaining a useful prior.

## Can a simple learned rule skip unproductive combinations?

**Prediction before the experiment.** Reordering every possible
edge was expensive. A binary decision made before executing a word
can be cheap. Learn which parent and child operations are worth
combining from the solved programs and from the cost of trying them
during the mining searches. This is inspired by
[PHOG](https://proceedings.mlr.press/v48/bielik16.html).
Also check two general optimizations to the unlearned search.

- Don't propose a nonliteral composition whose operands are all
  constant on the shown data when the goal varies. Such a result
  can't directly solve and would already be thrown away. It is
  safe to recognize only some of these. Copy leaves and literal
  pushes remain available. Compare at unchanged attempt caps
  and validate the skipped work by matching the original with
  skipped proposals charged in a separate control.
- A binary application needs a second operand. Include a lower
  bound for it in the delay before promoting pending results.
  Check that this does not change the answers or attempts in
  cap-only search. Keep a fixed-cost comparison without any
  mask. Spend saved attempts on other candidates.
- Use verified compressed training trees (or the old uncompressed
  trees) to whitelist observed parent-child pairs by argument
  position, pooling commutative slots. Start conservatively with
  well-observed parents or children. Keep reads, optionally keep
  novel or rare parent and child operations. Also collect how often
  these edges were **tried** on mining tasks, with an optional
  fuel weighting. Start by removing never-successful edges with
  large exposure, then try a blanket block on unseen compositions.
  Forbid up to 25%, 50%, 75% or all of eligible training exposure.
  Test a shuffled removal control. No extra model at inference
  beyond a table of bits. Joins may use any word. Measure time
  including skipped candidates, and allow them to spend no VM
  attempts. A blocked novel composition may be a lost solution.
  Track that cost on fresh groups.

On tune first. Use the delayed function policy with lifted words
and 10% joins. Check 10k and 20 ms with 50k ceiling, then 50k
on finalists. Compare at 15k, 20k and larger as needed to cover
solver wall and CPU if a variant costs more. Require +1.5 points
over the unmasked version on ordinary score at a matched budget
with no regression at 4+ steps, or 15% less solve CPU and wall
without a solve loss. Attribute only the gain beyond the best
unlearned version and a shuffled control to learning. Keep a
simpler engineering change separately for a repeatable 10%
saving without losses or +1 point at a matched deadline. Repeat
timed finalists and check on groups excluded from training before
any dev decision. No locked test. Code and raw data in the
campaign directory under `checkpoints/traced-open-20261220/`.

### Cheap edge decision at 10k and controls

The static check recognizing compositions only of literal pushes
and the tighter bound on promotion each reproduce 100% of
programs and attempt counts when the skipped pushes are charged
as before. The bound cuts solver CPU from 3.10 to 2.91 s.
Returning the attempts that would compose only literals leaves
the original score unchanged with 3.02 s CPU including the bound.
See `launch/{cuts-start.sh,cut2.py,cut2-src/}`, `cut2.npz` and
`cc-*-10.json` in the campaign directory.

Of tried edges between operations, excluding reads, 80.2%
never occur in the verified compressed training paths. These
edges account for 91.5% of the cost estimate, one per try plus
immediate screening fuel divided by 16. Split each attempt's
statistics by operand slot with equal credit for both slots.
Full blocking drops 70.79% to 62.89% on tune. Among these
never-successful edges, blocking the most frequently tried half
of *exposure* gets 70.79% at 3.91 CPU s. Blocking instead by
*work* to half of eligible work reaches the same score at
2.31 s. It blocks 16.27% of observed edges by frequency,
45.79% by cost. Blocking to 25% or 75% of eligible work
gets 70.79% and 70.45% at 2.58 and 2.01 s. Shuffling the
50% work mask across compatible parent slots gets 69.42%
at 3.32 s. The implementation is confined to the pilot.

**Additional controls before confirmation.** Does protecting the
verified applications help? Compare the 50% work cutoff above
with an unprotected cutoff blocking the same share of work,
including successful edges. Try cutoffs on *average* fuel per
attempt, with weak shrinkage for rare edges. Compare a control
charging no fuel when learning the mask and one that shuffles
within argument type. Include a variant recovering the protected
edges from cheap successes found during profiling in addition
to the existing labels. Also test the learned mask without the
static skipping optimizations to isolate its contribution.
No supervising task metadata. Keep only variants meeting the
original gate. Check 10k and 20 ms. For promising masks test
15k vs the original 10k, 50k and 75k vs 50k. Repeat controls
and finalists, extending the comparison to cover solve costs.
Use the frozen training folds before any further evaluation.

### Repeated tuning controls and plan for held-out groups

The cost estimate is the important part so far. Expensive
compositions are worth learning from search using only the immediate execution cost to rank them. Protecting the successful
ones helps in some comparisons only.

| Selection rule | 20 ms median | 4+ steps at 20 ms | 10k | 10k CPU s | 50k | 50k CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Original learned library | 68.04% | 55.75% | 70.79% | 3.24 | 72.51% | 9.54 |
| Static optimizations | 67.70% | 54.87% | 70.79% | 3.17 | 72.51% | 8.88 |
| Largest work, protect solutions | 69.42% | 59.29% | 70.79% | 2.32 | 72.51% | 6.85 |
| Largest work, no protection | 69.07% | 58.41% | 70.79% | 2.65 | 72.16% | 7.61 |
| Largest mean work, no protection | 70.45% | 61.06% | 70.79% | 2.30 | 71.82% | 6.14 |
| Protect additional verified programs | 70.10% | 60.18% | 70.45% | 2.32 | 72.51% | 6.96 |
| Largest mean work, protect, 75% | 69.76% | 58.41% | 69.76% | 1.57 | 70.79% | 3.93 |

Unless marked 75%, target half the work of previously unverified
edges, even when keeping no edges protected. Mean = work divided
by attempts plus eight. The extra-protection version removes
newly verified edges before setting the target. All rules here
include both static optimizations. Timing medians combine the
`c3` and alternating `c4` clocks. The deterministic costs shown
are from `c4` alone under isolated load. Some `c3` cap-only
calls shared the machine with training on separate cores. At
75k the protected rule gets 73.20% with 8.89 CPU s and 9.34
solver wall vs 72.51% with 9.54 and 10.09 at 50k original.
It matches the earlier 10k and 50k scores in fresh processes.
The shuffled and frequency controls lose at 20 ms. Capping to
75% by average work is faster again but gives up accuracy. No
claim of generalization yet.

Evidence in `launch/{cut-clocks.sh,cut-exposure.sh,cut-repeat.sh,cut3.py}`,
`cc-*.json`, `c3-*.json`, `c4-*.json`, `cut3.npz`,
`audit-{cc,c3,c4}.json`. Regrading agrees on 100% of all returns.
For training only the additional profile with grading takes 45.67 s
CPU, on top of the original two-pass learner.

**Grouped check.** Freeze the half-work protected rule and the
half-work unprotected mean. Use the latter as the most promising
short-deadline rule, the former as the most promising simple
deterministic rule. Check a variant dropping both static
optimizations, and a shuffled control on the deadline. Each fold
uses its own fitted functions, successful trees and profiling
searches. Use the [previous grouped split](traced-open-search.md#confirmation-plan-after-the-library-repeats)
and KodCode-only transfer. Compare to the delayed learner with
functions at 20 ms, 10k and 50k. Also try 15k vs 10k. Inspect full
rates and 4+ steps. Take forward a rule for a gain at 20 ms with
a positive change at 4+ steps or 15% savings at fixed work with
a loss of at most 0.5 points. Demand a positive change after
reinvesting these savings or under the deadline. Drop the static
optimizations if their benefit is below half a point and 5% CPU.
Prefer the simpler rule within half a point. Report the transfer
check separately. Repeat any conclusion sensitive to timing.
Use the same decision criteria for combining with other successful
training-only pilots. Freeze dev comparisons separately.

## Grouped confirmation, 2026-12-20 Pacific

The cost profile survives the held-out check. Keep the variant
that protects edges used in verified programs. It gives up some
speed to the unprotected version, but preserves the 50k score.
At equal work the unprotected rule has a detectable loss in
transfer to other sources. The tighter promotion bound and
constant check together save more than 5% extra CPU at 50k
with either rule, so retain them for now.

| Profile | 20 ms | 4+ steps at 20 ms | 10k | 15k | 50k | CPU at 50k vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| Original delayed learner | 68.00% | 47.47% | 70.19% | — | 73.55% | — |
| Static rules only | 67.75% | 47.89% | — | — | — | — |
| Protected, total work | 69.31% | 50.42% | 70.14% | 71.31% | 73.55% | −30.99% |
| Same without static rules | 69.07% | 50.00% | 70.04% | 71.21% | 73.50% | −22.22% |
| Unprotected, mean work | 69.17% | 50.56% | 70.00% | 71.02% | 73.21% | −36.53% |
| Same without static rules | 69.12% | 50.14% | 69.95% | 70.92% | 73.02% | −30.04% |
| Shuffled mean | 66.73% | 47.47% | — | — | — | — |

At 20 ms the protected rule improves by 1.32 points [0.53, 2.11]
and saves 6.06% CPU and 8.48% summed wall. At 50k the difference
is 0.00 [−0.49, 0.48], with 28.59% wall saved. Going from 10k to
15k with this rule gained 1.12 points but cost 5.99% more CPU.
For unprotected mean, 15k vs 10k gives +0.83 [0.20, 1.46] with
7.55% less CPU and 11.92% less wall. Intervals are paired 95%
bootstraps of generating solutions, unadjusted. One pass per fold,
alternating order, no missed grades or accepted late answers.

Training on KodCode only, the original, protected and unprotected
rates on other sources are 80.85%, 82.25% and 81.41% at 20 ms,
and 84.51%, 83.94% and 83.38% at 50k. The last change is −1.13
points [−2.35, −0.27]. Both save more than 30% CPU at 50k.
Independent regrading agrees on 100% of returns. See
`launch/{cutfold.py,cut-folds.sh,pairfold.py}`, `cut3*.npz`,
`gc*-*.json`, `audit-gc*.json` and `gc-grouped.json`.

### Can we learn the mask during mining?

Remove the separate profiling pass. Instrument the forward
searches that train the [counterexample student](traced-counterexample-teacher.md).
Compare the same protected half-work rule, using all training
solutions or just the initial ones for protection, with the
separate 10k profile. Check that observing work changes no
program and no attempt count. Try visits in place of fuel to
avoid extra instrumentation. Also check the unprotected mean,
targeting 45% of work directly, if it helps distinguish a
cost effect. Check 20 ms and 10k, 50k and reinvestment on tune.
Prefer the simpler one-pass version if within 0.5 points and
within 10% of the CPU at fixed attempts. Check held-out groups,
including transfer, before advancing. If training a student
does not help, keep the original profile as the reference.
Compare online [discovery credit](traced-operator-credit.md)
to the protected rule at the same deadlines.

## Collecting costs as the teacher works

**The profile can be collected while training.** The measured
programs, attempts and grades match the corresponding ordinary
and counterexample searches in full. Keep the same counterexample
student at inference. The new profile observes only the last
training pass on the remaining problems, in the learned
vocabulary. The original 10k profile uses the whole training
pool excluding tune. Protecting an edge means keeping any
combination of parent, argument position and child that occurs
in a verified program. By default this uses the initial fits.
Full protection adds successful programs from the last pass.

| Mask source and rule | 20 ms | 10k | 50k | 4+ at 50k | 50k CPU s | 75k |
|---|---:|---:|---:|---:|---:|---:|
| No mask | 62.54% | 71.48% | 73.88% | 64.60% | 8.79 | 74.57% |
| Separate 10k profile | 67.35% | 72.16% | 74.23% | 64.60% | 6.04 | 75.26% |
| Ordinary pass | 65.64% | 72.16% | 74.23% | 64.60% | 6.22 | 75.26% |
| Ordinary, full protection | 65.98% | 72.16% | 74.23% | 64.60% | 5.85 | 75.26% |
| Counterexamples | 67.35% | 71.13% | 73.54% | 63.72% | 6.06 | 75.26% |
| Counterexamples, full protection | 67.35% | 71.48% | 73.54% | 63.72% | 5.99 | 75.26% |
| Counterexamples, visits only | 63.57% | 70.79% | 73.54% | 65.49% | 10.89 | 73.88% |
| Counterexamples, unprotected mean | 66.67% | 70.79% | 73.88% | 65.49% | 6.15 | — |

The masks on total work remove the most costly half of
unprotected exposure. VM work is estimated from immediate
screening, excluding later completion. At 50k the ordinary
pass with visit counts alone gives 73.54% at 10.76 CPU s.
Frequency alone does not buy the same speed. The elapsed
numbers here are too noisy for a deadline claim. These trials
ran on a second set of cores at lower priority during archival
replay, with 5.92% late calls, all misses. The first 75k
control was interrupted before completion. Its partial record
was set aside. The complete 75k trials ran on the normal
cores. No job was run without the cap. All independent grades
agree. See `launch/{profile-as-you-solve.sh,pfteach.py,pftrial.py,learning-controls.sh,learning-resume.sh}`,
`pf-{ordinary,challenge}.npz`, `pmask-*.json`,
`interrupted-pmask-base-75/`, `audit-pf.json` and
`audit-pmask.json` in the same checkpoint folder.

### Freeze the confirmation on the active student

Prefer collecting the profile during the counterexample pass
with full protection. It needs no further search. It gives
up 0.69 points to the separate profile at 50k on tune, which
misses the simplicity criterion. Keep the separate profile
as a control in the excluded-group check. An ordinary
teacher would also need a separate pass for this student.

Repeat on tune with reversed order and no other experiment
using the CPU. Then compare on each held-out training fold
and across families. Compute the profile during that fold's
counterexample searches. Require identical teacher programs
and attempt counts. Compare the full-protection rule, the
separate profile and a variant with only the learned mask,
omitting the static optimizations to isolate the learning
effect. Keep the 20 ms deadline, 50k cap and 75k reinvestment
vs 50k. The [online discovery rule](traced-operator-credit.md#held-out-check-with-the-active-student)
uses the same deadlines. Also check a 10k cap on tune. If the
deadline changes are small prefer the deterministic comparisons.
Keep the previous pooled criterion of 15% lower CPU and wall at
a loss of at most 0.5 points, with a positive change when savings
are spent or at the deadline. Require the learned-only variant
to show savings over no mask before crediting the data.
If the simpler variant preserves 15% savings, favor it to avoid
extra assumptions about how programs execute. Do not promote a
policy that consistently loses on other sources at matched time.
A gain after spending the savings must cover the resulting
cost. Use intermediate 60k, 65k and 70k measures as needed.

## A hard cost filter loses useful compositions

The teacher now collects the profile during learning. Each
fold's programs, grades, attempts and joins match the original
teacher exactly. On tune the learned filter alone moves 69.24%
to 70.10% at 20 ms averaged over both orders. At 50k it moves
73.88% to 73.54%, using 6.08 vs 8.39 solver CPU seconds.
Reinvesting at 75k reaches 75.26%, 2.98% less CPU and 3.29%
less summed wall than the original 50k. Host load was lighter
than in the earlier pilot.

| Excluded training groups | 20 ms | 50k | 50k CPU change | 75k | 75k CPU s |
|---|---:|---:|---:|---:|---:|
| Student | 70.58% | 75.69% | — | — | — |
| Extra profile and static rules | 71.31% | 75.55% | −29.07% | 75.89% | 54.19 |
| Teacher profile and static rules | 71.02% | 75.55% | −29.77% | 75.74% | 53.04 |
| Teacher profile alone | 71.26% | 75.40% | −26.67% | 75.79% | 55.91 |

The last row saves 26.62% summed wall at 50k, with −0.29
points [−0.87, 0.24] vs no filter. At 75k it gives +0.10
[−0.49, 0.68] over the original 50k for 55.91 vs 57.17
CPU seconds and 58.79 vs 60.10 summed wall. At 20 ms
the effect is +0.68 [−0.15, 1.50], +1.40 [0.14, 2.75]
on 4+ steps. This clears the pooled compute screen. The
gain in solves is uncertain.

Transfer after training on KodCode gives 81.97% at 20 ms
with or without the learned filter. The 50k score on other
sources falls from 86.76% to 86.48%, and stays at 86.48%
even at 75k, still with less work. The 4+ point estimate
on this sparse transfer slice is 50.00% vs 37.50%. In
every fold most of the lost solutions at 75k vs 50k have
a forbidden edge in the original solution tree, including
100% of losses in the transfer check. A hard filter can
suppress a useful combination even at a larger budget.

Independent replay agrees with all grades and no late
solutions count. See `launch/{profile-confirm.sh,repeat-profile.sh,cost-profile-folds.sh,pfteach.py,pftrial.py}`,
`pmr-*.json`, `gz*-*.json`, `gz-grouped.json`,
`audit-pmr.json`, `audit-{gz,pf}*.json` and
`pf-*challenge.npz` in the existing experiment directory.

### Can new evidence override the filter?

**Prediction.** An expensive pair never seen in a solution
can be worth trying on a problem where the current policy
predicts both operations. Prefer a conditional veto that
requires no extra learned parameters. Alternatively protect
the first few attempts at each pair or allow a short initial
search without any veto. Compare on tune against the learned
filter alone and the unmodified student, no static rules.

- Start with the same profile and coverage of 50% of
  unprotected work. For each proposed pair compare the sum
  of current word prices to twice the price under the uniform
  distribution. Exempt cheap pairs. Try thresholds at and
  up to six price units below that value. Compare protecting
  a cheap parent alone, cheap child alone and either. Also
  test smaller exclusion fractions of 25% and 35% directly.
- Compare exemptions for the first 1, 4 or 16 applications
  of each blocked pair in a problem, or the first 0.5k, 2k
  or 5k attempts. These alternatives pay for all extra work.
  Joins and reads keep the same treatment. Record time in
  addition to attempts as usual.
- First screen 50k, reinvest at 60k–75k as needed, and
  check 20 ms. Prefer the simplest rule retaining 15% CPU
  and summed wall savings at 50k with no tuning loss,
  allowing up to 0.5 points if inconclusive. Confirm on
  excluded groups with the same gate, preferring recovery
  of novel compositions across sources. Include a comparison
  against using only current prices without the measured
  profile if the price exemption wins. Require improvement
  overall and on 4+ at matched time for an accuracy claim.
  Keep the earlier hard filter as a benchmark. No dev
  selection. Register any dev test after this check.

## Exemptions on tune

**A lighter filter performed better than predicting which
of the excluded pairs to let through.** At 50k the student
alone reaches 73.88%, 64.60% on 4+ steps. Removing the top
50% of unprotected work gives 73.54% and 63.72%. At 35% or
25% instead it gives **74.57% and 65.49%**. The 35% version
uses 8.51 CPU and 9.15 summed wall seconds vs 11.04 and
11.80 for the control. Simple estimates only, with replay
running concurrently on disjoint cores.

Letting cheap pairs through gives at best 73.88%. Exempting
parent prices up to 10 gives 73.88% and 65.49%, 9.26 CPU s.
Most child exemptions had no benefit. A short unfiltered
prefix gives 73.54% or worse. Letting through the first
application on a blocked edge gives 73.88% at 8.89 CPU s,
and allowing the first 16 gives 74.23% at 10.47 CPU s.
All grades independently verified. See `launch/{override-cold.sh,guard.py,guard-src/}`,
`ov-*.json` and `audit-ov.json` in the same folder.

Repeat 35%, 25% and 50% coverage on tune on their own
with both deadline orders, 50k, then 60k and 65k with
70k for the primary 35% rule. Check the parent and
per-edge alternatives and the parent rule without
history at 20 ms and 50k. If the simple result repeats
take 35% as primary on excluded groups. No new parameters
will be selected from the latter. Use the same thresholds
as in the last registration.

## Repeating on idle cores

In alternating tune orders at 20 ms the 35% rule gets
70.62% vs 69.24% for the student alone, +1.37 points
[−0.17, 3.02]. The 4+ change is +1.77 [0.00, 4.17].
At 50k the change from 73.88% to 74.57% saves 24.27% CPU
and 24.31% summed wall. At 70k it keeps a smaller saving,
7.74 vs 8.25 CPU seconds and 8.14 vs 8.68 summed wall,
at 74.91%. Other 50k results replicate the first screen.
Pruning on parent price alone without history gives 71.48%
and 5.72 CPU seconds, compared with 73.88% and 6.70 CPU
seconds if the filter also requires a poor work profile.
The latter has no advantage over the simpler 35% rule.

Use 35% coverage as specified on excluded groups. Keep
25% and 50% for context. Check 60k and 65k, also 70k
for spending any remaining savings on the primary rule.
Report the other-source change before any use on dev.
See `launch/override-clock.sh`, `od-*.json` and
`audit-od.json`. All answers regrade identically.
No late answer counted.

## A lighter filter on held-out groups

**Most of the time saving survives.** The frozen rule
covers 35% of measured work on operation pairs absent
from every successful training tree. It does not use static
cost optimizations. At 50k it saves 19.42% CPU and 19.31%
summed wall in the pooled holdouts. Versus unfiltered
the change in solve rate is +0.15 points [−0.24, 0.49].
It costs nothing extra in search to collect the profile.
There is extra bookkeeping, measured next.

| Policy | 20 ms | 50k | 4+ at 50k | CPU s | Wall s | 50k across sources |
|---|---:|---:|---:|---:|---:|---:|
| No filter | 70.73% | 75.69% | 60.96% | 54.46 | 57.28 | 86.76% |
| 25% | 71.70% | 75.84% | 60.96% | 46.13 | 48.57 | 86.48% |
| 35% | 71.21% | 75.84% | 61.24% | 43.89 | 46.22 | 86.48% |
| 50% | 71.36% | 75.40% | 60.67% | 40.62 | 42.71 | 86.48% |

Reinvesting at 60k gives 76.04%, +0.34 [−0.05, 0.75],
at 50.24 CPU and 52.94 wall seconds. At 65k it gives
75.99%, +0.29 [−0.14, 0.72] at 52.64 and 55.46 s.
Both give 61.66% at 4+. The 70k gain is +0.49
[0.05, 0.96] but costs more than the unfiltered control
on both clocks. The 20 ms change at the original cap
is +0.49 [−0.15, 1.14]. No clear accuracy gain within
the compute limit. On other sources 35% gives −0.28
[−1.32, 0.59] at 50k, breaks even at 60k to 70k, and
gives +0.56 [−0.89, 2.21] at 20 ms. It preserves 50.00%
at 4+ in all these comparisons, unlike 37.50% under
the 50% rule. These transfer estimates are imprecise.

All grades reproduced independently, no late answer counted.
See `launch/{filter-transfer.sh,guard.py,pairfold.py}`,
`gu*-*.json`, `gu-grouped.json` and `audit-gu*.json` in
the same checkpoint folder.

### Confirm the work savings on dev

Keep 35% for its cost saving and preserved 4+ transfer.
Implement only the simple work filter, disabled unless the
student has an explicit work profile. Require agreement
with the pilot on training paths, profiles, masks, expected
outputs and attempt counts. Charge profile collection in
training. Check the ungraded variant
[separately](traced-stream-learning.md).

Freeze this student against the unfiltered student for dev.
Use 50k each, 60k and 65k to reinvest against the unfiltered
50k, and 20 ms with the same 50k ceiling. Also try 75k
and 100k for scaling. Repeat with the 1M indexed settings
at equal attempts as a secondary check on extrapolation.
For close comparisons use alternating orders and median
times. The primary test is still 15% less solver CPU
and summed wall at 50k and a loss no greater than half
a point. Show the paired 95% interval on the rate change
and the cost of the whole jobs too. Distinguish a useful
cost saving from an accuracy claim, which requires a
positive interval and a positive change on 4+ within
both costs or the shared deadline. Check problems beyond
whole-program replay. Do not use dev to set the threshold.

### A direct implementation

The [native search](../experiments/traced_fragments/search.cpp)
records each proposed parent and child, by argument position,
in units of 1/16 of a proposal. The immediate screening fuel
adds that many units. The [learner](../experiments/traced_fragments/work.py)
protects every observed edge after compression, pools symmetric
arguments and filters the most expensive unused edges.
A rejected pair still pays the cost of checking it. The
attempt count advances only when an application is tried.
The solver clock charges both. The mask is per solver, stored
in the fitted model. Profiles come only from mining tasks
in the training split. Induced functions with the same
name but different code do not share measurements.

Rerunning the counterexample teacher with profiling gives
100% agreement with the earlier programs and attempt counts.
After pooling symmetric slots the entire measured work table,
mask, library and word predictor reproduce exactly. The mask
covers 31.43% of observed pair work overall. On tune, every
returned program and attempt count at 50k and 65k matches
the pilot. All regrades agree. The profiled correction pass
and fitting cost 130.48 + 4.82 CPU s and 19.31 + 5.14 elapsed s.
Costs fluctuate across runs. Repeat under common conditions
before assessing the overhead.

The first synthetic work test assumed negation was primitive.
It uses three operations, as reflected in the corrected test.
The extended native interface also needed the deadline test
to read its new argument position. Both pass. A review caught
a potential cross-library naming collision and a risk of
profiling non-training tasks if given a different payload.
Both have regression tests. These runs used training-only
inputs and exactly matching vocabularies for the teacher and student.

See [commands](../docs/GUIDE.md), `launch/{validate-work-and-memory.sh,nwverify.py,pfteach.py}`,
`nw-{third,baseline-50,active-50,active-65}.json`,
`nw-{work,active}.npz`, `nw-test.log`, `audit-nw{,-third}.json`,
`work-retry.log` and `work-sig.log` in the same directory.

### Dev test with a frozen filter

**It saves time. It fails the predeclared 50k target.**
The primary comparison required at least 15% less solver CPU
and summed wall with a loss at most 0.50 points. Actual
savings are 23.91% and 23.77%, with a loss of 0.67 points
[−1.53, 0.00]. On dev beyond verified whole-program replay
the change is −0.90 [−2.07, 0.00]. Keep filtering optional.
See the [cost curve](../reports/traced-open-search-20261220/work.png).

| Limit, baseline → filtered | Solved | Change, 95% source interval | 4+ change | Solver CPU | Whole CPU | Job elapsed |
|---|---|---|---:|---:|---:|---:|
| 20 ms each | 60.06% → 60.78% | +0.72 [−0.23, 1.69] | +1.44 | −1.60% | −2.10% | −1.14% |
| 50k each | 65.00% → 64.33% | −0.67 [−1.53, 0.00] | −0.33 | −23.91% | −19.85% | −18.92% |
| 50k → 60k | 65.00% → 64.83% | −0.17 [−1.16, 0.83] | +0.33 | −12.15% | −10.53% | −10.44% |
| 50k → 65k | 65.00% → 65.17% | +0.17 [−0.88, 1.29] | +1.00 | −5.47% | −5.17% | −4.76% |
| 75k each | 65.67% → 65.17% | −0.50 [−1.27, 0.17] | 0.00 | −23.00% | −19.84% | −18.94% |
| 100k each | 65.83% → 65.83% | 0.00 [−0.92, 0.95] | +1.00 | −23.65% | −20.24% | −20.33% |
| 1M each | 69.50% → 68.67% | −0.83 [−1.74, 0.00] | 0.00 | −22.33% | −21.93% | −21.74% |

Changes in solve rate and 4+ are percentage points.
The secondary 100k result has equal observed scores, with
uncertainty in both directions. At 50k the filter increases
executions 3.60% and at 65k vs 50k by 27.96%. It changes
which operations the solver can afford. Only the CPU and
wall measurements show the savings. The favorable 20 ms
change is uncertain. No clear solve gain at the same cost.

The table uses median costs over repeated orders and average rates,
with a single order for the 1M check. The 20 ms cells also
cap attempts at 50k. Only 1M uses the indexed decomposition.
Every fixed-attempt repeat agrees on programs and work.
The teacher and profile costs are separate from the frozen
runs. Every independent grade agrees and no late program
counted. See `launch/{filter-dev.sh,aggregate.py,plot-work.py}`,
`mf*-*.json`, `mf-summary.json`, `mfhi-summary.json`,
`audit-{mf,mfhi,active-replay}.json` and `nw-active.npz`
under the same checkpoint directory.

## Can a single bit per composition make context affordable?

The earlier smooth prices helped the primitive
search, but the cost of ordering combinations
absorbed the benefit once we introduced learned
functions. [Permanently skipping work](traced-learning-redundant-compositions.md#filtering-rarely-changes-which-requests-get-solved)
can miss promising paths. Try a middle ground.
Learn a **single bit per parent, operand position
and child operation**. During forward enumeration
charge one price if either child has the bit and
another otherwise. Revisit a layer twice at most,
without sorting combinations. This also works
for typed operators with no special algebra.

* Count edges in the compressed trees from the
  [one verified pass](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
  using the first repetition, on mine only. Pool
  symmetric slots. Use the child frequency given
  the slot type with add-one smoothing, then shrink
  each slot toward it with eight pseudo-observations.
  Include copies in the estimates but leave reading
  inputs unadjusted. Discount the parent by three
  units, down to three, on at least twofold
  enrichment. Compare a three-unit delay on at
  least twofold depletion, and a discount for
  any observed pair. Shuffle child identities
  within the output types observed at operand
  slots for the enrichment and delay
  controls, retaining commutative symmetry.
* No permanent exclusions, new calls, terminal
  discounts or additional training tasks. Leave
  prices of joining operations unchanged. The
  first representative of a result still wins,
  so the cheapest expression in context need not
  be reached. Check a zero adjustment against
  stock programs, attempts and grades. Regrade
  returns. Use lazy promotion, cached calls, lifted
  operations, a 10% join reserve and the learned
  library throughout.
* On traced train tune, run 10k and 50k. Compare
  fresh warm-build processes, at the same limit
  and with 1.25×, 1.5×, 2× or more search to cover
  CPU and elapsed. Use deployment cost for this
  screen. Predict the small discount helps on new
  requests. Require a point overall at covered
  cost with 4+ ahead and an advantage over the
  corresponding shuffle. If only the observed
  discount wins, check its shuffle before proceeding.
  Also pursue a tie or better with 15% savings on
  both clocks. Check on excluded training groups
  including the full cost of fitting before any
  dev comparison. No dev or test in this pilot.
  Artifacts under `checkpoints/learning-value-20261221/`,
  prefix `pm`. 2026-12-26 Pacific.

## One bit is cheap and adds little on tune

The best delay gained 0.69 points at covered cost.
**None passed the screen.** The new implementation
makes revisiting a layer inexpensive. With the
library in place it is hard to show enough value
from a single tree edge.

| Forward pricing | 10k solve | 10k 4+ | 50k solve | 50k 4+ |
|---|---:|---:|---:|---:|
| Ordinary | 71.82% | 61.06% | 74.57% | 66.37% |
| Ordinary with 25% more search | 72.16% | 61.06% | 74.57% | 66.37% |
| Discount enriched | 71.13% | 60.18% | 73.54% | 64.60% |
| Discount seen | 70.79% | 60.18% | 73.54% | 64.60% |
| Delay depleted | 72.16% | 59.29% | 75.26% | 67.26% |
| Delay shuffled | 70.79% | 55.75% | 74.91% | 65.49% |

The 50k delay changed 10.65% of submissions
including abstentions. It cost 6.22% more CPU
and 5.47% more elapsed than ordinary 50k.
Delaying shuffled pairs already gave part of the
improvement. The ordinary solver covered all
unshuffled methods with 25% more search. Changing
the order can also modify when lazy search completes
partial results.

The first zero-shift wrapper named the wrong shell
file and stopped before starting that solver.
Reused the completed stock run. The corrected
zero-shift version reproduced programs, attempts
and grades on 10k. Independent grading agreed.
See `launch/pmfit.py`, `launch/priorities.py`,
`launch/priority-src/`, `launch/pmlive.py`,
`launch/pmgrid.py`, `bit-priority.log`,
`bit-adjust.log` and `pm-results.json`.
2026-12-26 Pacific.
