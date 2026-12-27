# Can a synthesizer invent its own backward search procedures?

## Before generating reverse problems, 2026-12-21 Pacific

[Two-step cycles](learning-to-undo-search.md) reveal inverse
pairs but only when the needed reverse function already exists
and gets tried on an informative value. Instead, ask **the same
solver** to synthesize the missing computation. Each time the
solver evaluates a function it has observations in both
directions. For example, after seeing a function return a
value given two arguments, pose a new question with the result
and second argument shown and the first argument as target.
Repeat with the operands exchanged. Check a proposal on fresh
arguments. Use surviving procedures to ask for missing pieces
of solutions to future requests. This is a learned version of
[witness functions](https://www.microsoft.com/en-us/research/project/prose-framework/tutorial/)
for [bidirectional synthesis](https://arxiv.org/abs/2110.11536).

* Use the vocabulary of the corrected student. Sample
  argument values from shown inputs and outputs on mining
  groups, recombining them by type to reduce correlations,
  and run the black-box functions. Partition generated calls
  into discovery and validation. Require both the result
  and the missing argument to vary. Exclude trivial identity
  inverses and constant answers. Give ordinary forward search
  1k then 10k attempts on the synthetic problems, with fixed
  prices or the current model. Also check the diagonal
  call where both operands are the same. Keep the shortest
  useful rule per role. Compare what a single operation
  can recover to a synthesized expression.
* Keep proposals that recover the missing argument on at
  least 80% of fresh calls, with a strict 100% variant.
  Report coverage and reliability. The denominator for
  reliability includes failed inverse evaluations on valid
  forward results. Include validation from different source
  groups or additional unseen values before claiming
  generalization. The result is an empirical proposal,
  never a proof. Require exact forward checking in the VM
  on every shown example before emitting any solution.
* Apply frozen rules on traced tune with the same corrected
  policy, delayed search, lifts and 10% reverse allowance
  at 10k and 50k. Debit every inverse query and forward
  verification to the same budget. Use ordinary operations
  and compositions separately, a control with type-compatible
  reassignment of partners, the original observed-cycle
  procedure, forward only and the original handwritten
  procedure. Include a hybrid sharing the reserve equally.
  Do not expose the synthesized calls to ordinary forward
  enumeration. Compare job time, CPU and training cost,
  not just attempts. For an expensive winner give
  comparison methods 25%, 50%, 100% more work to cover
  both clocks. Recheck close timing differences.
* Expect composition to recover useful procedures missed
  by the cycles, especially operations which create structure.
  Advance if the learned procedure beats the observed
  cycles by a point at a matched budget with no 4+ loss,
  or comes within half a point of handwritten search
  overall and on longer problems at no more than 10%
  extra job CPU. Confirm on held-out training groups,
  relearning from scratch with their corresponding policy.
  To credit a gain to synthesis require beating the
  single-operation variant on unseen groups. Compare
  against the original handwritten solver separately and
  require positive paired intervals at covered cost
  before claiming a stronger system.

Artifacts under `checkpoints/learning-value-20261221/`.
Everything trained or generated here uses the mining groups
only. No tuning on dev or use of the locked test.

## Synthesized procedures pass the tune screen

The solver can learn how to recover either operand of
concatenation by composing operations. For example, given
the combined list and its first part, take the length of the
known part and drop that many items from the front. Another
discovery doubles the result of a triangular number calculation
and takes the integer square root. The latter is fallible.
These procedures are proposals. The original forward
function still has to reproduce every shown answer.

The experiment uses the same corrected student throughout.
Use disjoint pools of individual argument values for fitting,
validation and checking the frozen proposals, stratified by
type. Sample within each pool with higher priority for common
arguments. The missing argument and result must each vary
on both discovery and validation. Try both price policies
on two small sets of demonstrations per role. Prefer fewer
operations, breaking ties by body length, validation, price
and actions. Single operations can still rearrange or discard
arguments. The final check does not influence selection.
Only 81.90% of forward probes produced a supported result.
Report coverage over eligible roles, and reconstruction
accuracy averaged equally over the retained roles on the
third pool. All retained roles had a test.

| Discovery | Coverage | Reconstruction | Composed |
|---|---:|---:|---:|
| Single operation, 10k | 15.99% | 98.54% | 0.00% |
| Unrestricted, 1k | 27.62% | 98.86% | 43.16% |
| Unrestricted, 10k | 29.36% | 98.82% | 45.54% |
| Require perfect validation, 10k | 23.84% | 100.00% | 45.12% |

Full discovery cost 43.10 CPU s and 6.84 elapsed s as
reported by GNU time, excluding compilation. The 1k screen
filters proposals by the cap that first discovered them.
It is a coverage measurement only.

| Deployed rule | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Forward only | 64.95% | 51.33% | 70.79% | 61.95% |
| Handwritten | 71.48% | 59.29% | 73.88% | 64.60% |
| Observed cycles | 70.45% | 55.75% | 74.23% | 65.49% |
| Synthesized, single | 70.79% | 56.64% | 74.57% | 65.49% |
| Synthesized, unrestricted | 71.82% | 59.29% | 74.91% | 66.37% |
| Perfect validation | 71.82% | 59.29% | 74.57% | 65.49% |
| Shuffled partners | 68.04% | 54.87% | 72.85% | 63.72% |
| Half handwritten | 71.82% | 59.29% | 74.91% | 66.37% |

With a 10% reserve for reverse operations and checks,
synthesis leads observed cycles by 1.37 points at 10k.
At 50k it leads handwritten search by 1.03 points with
3.68% higher job CPU and 9.53% higher elapsed. At 10k the
cost differences are +1.58% and +7.82%. Single order only.
The composition actually used to close a successful search
accounts for 1.37% of requests at 10k and 0.34% at 50k.
Type-compatible shuffling retains 8.91% of assignments.
Independent replay agrees throughout. See
`launch/{inverse-teacher,inverse-solve}.sh`,
`launch/{synthfit,syn,induced,syncheck}.py`, `launch/induced-src/`,
`synt-fit.{json,time}`, `sy{10,50}-proof.json` and
`audit-sy{10,50}.json` in the main run directory.

### Before relearning on excluded groups

Repeat the 80% rule with no handwritten fallback, compared
with observed cycles, single operations, shuffling, pure
forward and handwritten search. Use the same group folds
as for observed cycles. Recompute all cross-fitted rules
from the appropriate student and its training split. Use
the first covering larger budgets on cheaper controls, as
registered above. Report deployment and training costs
separately. Include the latter in any claim of a net win.
To see how much of the discovery cost is avoidable, also
run a single teaching set and a single fixed-price search
at 1k on tune, changing no deployment setting. If it stays
within half a point of full discovery on both caps and
saves at least half of discovery CPU, include it outside
the fitting groups as well. Avoid adapting generation to
which particular functions helped on tune. A learned
alternative to handwritten search could be useful even
without a win over it, if it clearly beats simpler generic
approaches and shuffling.

### A cheaper attempt at discovery

A single fixed-price search at 1k cuts discovery to 13.36
CPU s, with 9.26 s measured by the monotonic clock. No
claim about elapsed savings against the original GNU
timing. Coverage is 23.26%, with 98.99% reconstruction
on fresh values. On traced tune, 70.79% at 10k and
74.57% at 50k vs 71.82% and 74.91% for full discovery
in the same block. At 4+ these are 56.64% and 65.49%
vs 59.29% and 66.37%. The difference at 10k exceeds the
half-point limit. Keep full discovery for confirmation.
Every grade checked. See `launch/{synthfast.py,inverse-fast.sh}`,
`sfst-fit.{json,monotonic.json}`, `syt{10,50}-proof.json`
and `audit-syt{10,50}.json`.

## Learning new procedures on excluded groups

![Synthesis against progressively stronger alternatives](../reports/learning-value-20261221/synthesis.png)

Compositions help. Against keeping only single-operation
proposals from exactly the same training, solve rate goes
from 72.04% to 72.63% at 10k, +0.58 points [0.29, 0.93].
At 50k it goes from 75.11% to 75.55%, +0.44 [0.19, 0.73].
For longer programs the increases are +1.40 [0.58, 2.31]
and +0.98 [0.29, 1.75]. This is an intervention on the
menu used at deployment. It includes any effect on the
order in which the rest of the menu gets tried.

Handwritten search gives 71.94% and 75.69%, so the
differences are +0.68 [0.05, 1.32] and −0.15 [−0.63, 0.34].
Against [observed cycles](learning-to-undo-search.md)
the differences are +1.02 [0.59, 1.50] and +0.63
[0.20, 1.08]. Type-compatible shuffling loses 3.75 and
2.44 points. The intervals resample the same groups used
to exclude training examples. No solver fitted on its
own evaluation groups. Independent grading agrees on 100%.

The synthesized proposals recover 97.80% to 98.27% of
unseen arguments on average, covering 25.97% to 28.11% of
eligible roles across folds. A fresh fit takes 44.67 CPU
seconds and 11.33 elapsed on average, including sampling,
validation and the diagnostic on disjoint argument values.
These are attempt comparisons. In the first block, adding
compositions costs 0.65% more CPU and 4.01% more elapsed
at 10k and saves 0.21% and 0.58% at 50k. The handwritten
reference ran first in every block and is unusually slow
at 10k. Repeat comparisons with the same binary, rotate
the order and give cheaper controls more work before
making any cost claims.

See `launch/{inverse-folds012.sh,synthesis-pool.py,plot-synthesis.py}`,
`syn{0,1,2}-fit.json`, `so*b{10,50}-proof.json`,
`audit-so*b{10,50}.json` and `so-pooled.json`.

### Can the solver decide when to give up on an inverse?

The shorter search above reduced coverage. Some reverse
questions need more work. Others admit a quick answer or
contain evidence that the question itself is ambiguous.
Spend computation on the unresolved ones. Use just the
exploratory calls to estimate how much of the original
argument is recoverable. For each distinct inverse input
keep the frequency of its most common answer, sum these
frequencies and divide by discovery mass. Low values limit
what any deterministic program could recover on that
sample. Test cutting problems below 80%. A high estimate
can still hide ambiguity on new inputs.

* On the mining split, measure time by stage. Try at
  most 16, 32 and 64 values of each type for discovery
  and separate validation, with the original unseen values
  for diagnostics. Keep the split between roles. Use a
  fixed search on one teaching set followed by the student
  only if the first program fails verification, and
  optionally a second set on failure. Compare starting
  with the student instead and starting with a small
  fixed budget before paying for a full attempt. Use 1k
  for the small allowance and 10k for full work. Stop
  on a program that passes the same 80% validation rule.
  Include controls without the ambiguity cutoff. Use
  the deterministic cache, no handwritten joins during
  discovery. Check blind probes separately. Small menus
  must retain coverage and accuracy on fresh arguments,
  and expose the rate of failed or skipped calls.
* Screen by fraction of full rules recovered on mining
  with at least 95% mean accuracy on disjoint arguments.
  Prefer the cheapest scheme within five points of the
  best recovery rate across these schedules. If tied,
  prefer one teaching set. Include load, generation and
  verification in the timing and report the separate
  diagnostic cost. Repeat the full control. On tune try
  this scheme and the best recovery alternative with
  exactly the same pricing, threshold, 10% reserve and
  10k or 50k deployment as the full algorithm.
* Predict that the adaptive schedule reduces both CPU
  and elapsed for the learning job by at least 50% without
  losing more than half a point overall or a point at 4+
  at either cap. If so repeat the cheaper scheme on
  excluded groups and compare against observed cycles,
  handwritten, single-operation, shuffled and forward
  baselines. Compare the entire costs for a single pass
  and separately for deployment. Never select procedures
  by analysis of which particular calls help tune.

## Screening adaptive discovery on training data

For each eligible argument role, try to find any
procedure that passes validation. Recovery measures
which roles from full discovery still have a procedure.
"Same" asks for that role and exactly the same code.
Fresh accuracy is the mean over covered roles, on the
third, disjoint pool of values. It includes failed
evaluations. All selected roles could be tested.

| Schedule | Recovery | Same | Fresh accuracy | Work vs full |
|---|---:|---:|---:|---:|
| Full | 100.00% | 100.00% | 98.82% | 100.00% |
| Fixed then student, 16 | 88.12% | 67.33% | 99.10% | 31.18% |
| Fixed then student, 32 | 91.09% | 70.30% | 99.05% | 36.46% |
| Fixed then student, 64 | 92.08% | 71.29% | 98.20% | 36.18% |
| Without collision test, 32 | 91.09% | 70.30% | 99.05% | 45.65% |
| Second teaching set on failure, 32 | 94.06% | 73.27% | 98.83% | 71.58% |
| Student first, 32 | 91.09% | 75.25% | 99.05% | 35.68% |
| Fixed 1k then student, 32 | 91.09% | 75.25% | 99.05% | 20.01% |
| Fixed only, 32 | 90.10% | 69.31% | 99.04% | 18.76% |
| Student only, 32 | 91.09% | 75.25% | 99.05% | 18.00% |

The schedule parameter caps distinct values per type
per pool. Use 10k attempts per search unless marked.
Work is actual attempts summed over all inverse questions.
The collision test skips 13.85% of the eligible questions
at the middle size. Applying it to the fixed-then-student
schedule saves work without a loss in recovery here.

**Take fixed only and the second teaching set**, per
the cheapest-within-five-points and maximum-recovery
rules. The former took 4.80 CPU s and 1.91 elapsed.
The latter took 15.53 and 3.37. See
`launch/{adaptive-as.sh,adtrain.py,adscore.py}`,
`as-*.monotonic.json` and `as-score.json`.

The full reference took 41.53 CPU s and 8.74 elapsed,
including measuring recovery on unseen values. That
diagnostic ran separately from the reduced schedules.
For a fair speed comparison, time the full procedure
again with diagnostic and fit-set replay omitted. Keep
the same random schedule, teaching examples and
validation. Use the same cache throughout. Check the
full validated menu for parity. Repeat both selected
fits and compare the deployment scores to the original
reference, handwritten, forward and type-shuffled
controls. If just the more expensive candidate
preserves solves, the cost criterion still applies.

## Simpler discovery preserves every tune grade

| Discovery schedule | Fit CPU | Elapsed | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Full | 28.10 s | 6.08 s | 71.82% | 59.29% | 74.91% | 66.37% |
| Fixed only | 4.23 s | 1.74 s | 71.82% | 59.29% | 74.91% | 66.37% |
| Second set on failure | 15.30 s | 3.17 s | 71.82% | 59.29% | 74.91% | 66.37% |
| Fixed only, shuffled | Same | Same | 66.67% | 54.87% | 72.51% | 64.60% |

The selected cheaper procedure retains the 10k cap for
each exploratory question. First sample at most 32
argument values of each type per pool. Skip ambiguous
questions by the collision criterion. Solve each
remaining question on a single teaching set with fixed
prices. Validate on a separate pool. There is no need
for the learned student to run discovery in this variant.

All menus reproduce their earlier versions byte for
byte at the level of operator, argument position, signature,
program and cost. Diagnostic work now excluded in all
cases. Fixed-only gives the same grade on 100% of
requests at both caps and the same program on 99.66%.
It satisfies both cost thresholds for **learning**.
At deployment its job CPU is 0.76% higher than handwritten
at 10k and 1.43% higher at 50k, on one order. The other
schedule misses both training cost thresholds. Independent
grading agrees throughout.

Rebuild the fixed-only variant, the full comparison with
diagnostics removed and the controls within each excluded
fold. Use the original model and the identical native binary
for all deployment comparisons. Verify prior full results
at the same cap, then compare to the new procedure with
all the same controls including single-operation proposals
and shuffling from its own fit. Start the cost ladder
at 25% extra for all the controls and include 50% and
100% extra for forward. Compare both deployment and
learning plus one evaluation pass. The initial investment
in the shared price model is common to every method.

Evidence in `launch/{adaptive-az.sh,asclean.py,asverify.py,adaptive-test-av.sh,same.py}`,
`az-check.json`, `av{10,50}-proof.json` and
`audit-av{10,50}.json`.

## Rebuilding the menu per source fold

The full discovery method with diagnostics removed
reproduces 100% of its original proposals within every
training fold. The cheaper schedule rediscovers
87.36–89.36% of the accepted roles using 16.72–18.53% of
the search work. Only 60.00–70.21% have the same program as
the original fit. Reconstruction of the retained roles
on the independent argument pool is 98.27–99.18%. This
is a check on individual procedures. The next test will
measure their value on new questions in rotated order.

Evidence in `launch/{discovery-az012.sh,adscore.py}`, `az?-score.json`,
`az?-{plain,all}.json` and their `.monotonic.json` files.

## Can the solver act on its subgoals earlier?

**Before a further change, 2026-12-21 Pacific.** Today the
solver first spends the entire forward allowance, then
looks for a missing operand. It can pay for a long search
even when a cheap prefix and a cheap suffix suffice. A
[separate typed machine](learning-to-undo-search.md) benefits
from keeping generated subgoals for future lookups.
Test whether these learned procedures can serve the same
purpose inside an expression search. A risk is accepting a
long, spurious answer too early, and the most expensive
problems might never need a backward step.

* Use the cheaper frozen discovery method. After a short
  forward prefix, choose feasible inverse calls in price
  order, using already retained operands. Include a small
  recursive variant, applying another inverse to a proposed
  goal. Record a table of desired results and suffixes.
  Check it against retained columns so far and as more
  become available. Charge each proposal, and execute
  every accepted suffix forwards on **all** the shown inputs.
  Debit that verification too. Retain the original forward
  search, shared VM limits and normal terminal search
  with the remaining reverse reserve. Include bookkeeping
  and hash lookup in the job cost. Do not pass generated
  subgoals to the grader.
* Screen on tune at 10k and 50k, same policy, lifts, delayed
  execution and 10% reverse reserve. Test early tables up
  to 32, 128 or 512 attempts after about 64 or 256 forward
  attempts. Vary the depth bound between one and two. If
  premature return costs accuracy also check a bound on
  the extra cost of a composed answer or a later start.
  Controls include the same inverses only at the end,
  forward only, handwritten joins and type-compatible
  shuffling. Verify disabled paths and charges. Separately
  report the work used by the early table, the solves it
  contributes and every verification failure.
* Expect a reduction in search effort. Require 15% less
  solver CPU and elapsed with no solve loss, or at least
  one point gained including positive change at 4+ at
  either budget with no more than half a point lost at the
  other. For cost coverage and subsequent confirmation use
  the decisions above including extra attempts, rotations,
  grouped training and regrading. Prefer one step for ties.
  Only credit recursive reasoning if it beats the same
  table without recursion. No dev selection. No locked test.

Pilot sources and evidence stay under the same checkpoint
folder.

## Learning cheaply and spending the savings

![Discovery and deployment timing](../reports/learning-value-20261221/discover.png)

**A single fixed-price search suffices for discovery.**
Across excluded groups, discovery CPU falls from 84.62 s
to 15.63 s (−81.53%), elapsed from 18.57 s to 5.57 s
(−69.99%). At 10k the lighter procedure matches the
72.63% overall score and 99.81% of individual grades.
At 50k it gives 75.60% vs 75.55% and 99.85% grade agreement.
Each deployment cost is the sum across folds of within-fold
medians. Every budget uses one native binary and every
procedure gets a fresh process. Full discovery, single calls,
shuffling, cycle detection, handwritten and forward controls
reproduce the previous trajectories. Independent grading
agrees on 100%. The comparison uses the original outer cache,
without additional caching inside list operations.

* Compared with forward search given twice the attempts, the
  learned menu gains **4.24 points [3.10, 5.39] at 10k**
  and **3.26 [2.34, 4.22] at 50k**. Deployment saves 5.35%
  CPU and 4.21% elapsed at 10k, and 10.98% and 9.53% at 50k.
  The 4+ benefits are 6.18 and 4.92 points. The comparison
  omits discovery. The same comparison including discovery
  costs 28.22% extra CPU and 73.42% extra elapsed at 10k,
  and 5.56% and 31.32% extra at 50k.
* Shuffling the validated proposals within compatible
  signatures and adding 25% more attempts covers **both**
  deployment and total costs. Correct assignment still gains
  3.85 [2.87, 4.87] and 2.48 [1.70, 3.29] points.
  Composing multiple calls gains 0.58 and 0.44 points at
  equal attempts. A single-operation menu with 25% more
  attempts covers costs and catches up. The two differences
  become −0.15 [−0.67, 0.38] and 0.00 [−0.39, 0.39].
* The learned menu beats handwritten joins by 0.68 points
  at 10k with lower deployment CPU and elapsed. At 50k
  its difference is −0.10 [−0.58, 0.38] and timings are close.
  At the same cap it costs more to discover the rules and
  evaluate once than to use handwritten joins. Against
  recovering inverse pairs by chance during forward search,
  using the solver to find them saves over half the total
  CPU and elapsed with higher accuracy at both caps.

All methods use the same price policy. These totals exclude
that shared training. See `launch/{inverse-paid-sr.sh,sr-pool.py,plot-discover.py}`,
`sr-{lite,all}.json`, `audit-sr?b{10,50}.json` and
`sr?b{10,50}-*.monotonic.json`. The paired 95% intervals
resample generating programs.

### Before extending the comparison

Give forward search 3×, 5×, 7.5× and 10× the attempts at
10k, and 2.5×, 3×, 4× at 50k. Also give handwritten search
2×, 4× and 6× at 10k, 1.5× and 2× at 50k. Repeat the original
close timings and compare at the first method-specific cap
to cover both median total costs including discovery. Extend
the ladder as needed. Predict a positive difference at 50k
over forward search, with no claim of improvement over
handwritten joins in this comparison.

The comparison with shuffling shows a general method the
solver can use in the absence of any handwritten inverses.
Bring just the fixed-price version into a small reusable
module for confirmation. Verify rule, deployment and charge
parity on training data. Preserve handwritten joins as the
default. Before any dev run specify the controls and costs
for the integrated learner.

### What was learned beyond the old handwritten knowledge?

**Before attribution, 2026-12-21 Pacific.** Count ordinary
solutions and new solves by the forward operation being
inverted. A result that uses a new rule might also be found
by an older one. Check the same tasks after restricting the
learned rules to the operations recognized by the original
search and in a separate trial to all the others. Inversion
of a learned operation counts as an additional case. Assign
operations by forward body and signature without consulting
success. In each case keep the original full forward
vocabulary and learned prices. Expect a positive gain from
the additional rules on excluded groups. Require a positive
95% interval over source programs to call it a gain, at 10k
or 50k with no clear loss at the other.

Use the integrated engine with the inner call cache. Compare
the full set with cheap transformations of the same fitted
menu. Charge the full fit to all restrictions. Also let
the strongest reduced menu have 25% more attempts at each
budget, comparing the first cap that covers CPU and elapsed.
Try forward only and handwritten joins on the same engine.
If a narrower menu does as well at covered costs, describe
the result as learning the previously supplied method.
Keep the deployed menu frozen. This diagnosis will not
change which operations are kept.

## Does the learner need the extra inverse operations?

![Solve rates by available inverse operations](../reports/learning-value-20261221/inverse-scope.png)

**Most of the benefit survives restricting the learned rules to the operations
we already knew how to invert.** The solver learns the procedures for
those operations from examples, with no handwritten inverses supplied.
The restriction is a diagnostic. The full learner needs no such list.

On held-out training groups, the unrestricted menu solves **72.63%**
at 10k and **75.60%** at 50k. It uses rules outside the handwritten
set in correct solutions on 2.39% and 1.22% of all requests, respectively.
These include reversal, increment and map. Counting these hits overstates
how much they help because another rule can sometimes recover a solution.

| Learned menu compared with the full menu | Control at 10k | Full minus control, points | Control at 50k | Full minus control, points |
|---|---:|---:|---:|---:|
| Only operations covered by handwritten joins | 71.60% | +1.02 [0.55, 1.54] | 75.30% | +0.29 [−0.05, 0.67] |
| Same restriction, 25% more attempts | 72.48% | +0.15 [−0.44, 0.74] | 75.74% | −0.15 [−0.62, 0.30] |
| Only single calls, 25% more attempts | 72.77% | −0.15 [−0.67, 0.38] | 75.60% | 0.00 [−0.39, 0.39] |
| Only operations outside the handwritten set | 71.07% | +1.56 [0.92, 2.22] | 74.62% | +0.97 [0.49, 1.48] |
| Rules shuffled within signature | 67.61% | +5.02 [4.04, 6.03] | 72.67% | +2.92 [2.18, 3.70] |

The integrated engine caches inner calls for every method. Each
restriction pays for the full discovery run. At equal attempts the
unrestricted menu costs 1.45% more CPU and 0.88% more elapsed at 10k
than restricting to the familiar operations. At 50k the differences
are +0.53% and +0.24%. With the extra 25% attempts the restricted
control covers both costs at both budgets. The full menu then saves
3.94% CPU and 2.85% elapsed at 10k and 7.58% and 6.31% at 50k.
These are discrete budget comparisons, with one integrated timing
per fold and condition. Intervals resample source programs and
measure solve uncertainty only. There is evidence for the extra
rules at equal attempts on the shorter search. The evidence for
a solve advantage at covered cost is inconclusive.

### Paying for discovery against longer forward search

In the earlier engine without inner caching, the first tested forward
caps covering both median costs include the cost of discovering the
menu once per fold on the learned side. The price model is shared
and its training cost is excluded. The reported savings are for the
learned solver against that larger forward search.

| Learned cap | Forward cap | Forward | Learned | Difference, points | CPU saved | Elapsed saved |
|---:|---:|---:|---:|---:|---:|---:|
| 10k | 100k | 72.33% | 72.63% | +0.29 [−0.77, 1.35] | 38.10% | 9.92% |
| 50k | 200k | 73.45% | 75.60% | +2.14 [1.28, 3.04] | 27.10% | 7.70% |

At 50k the longer references (4+ steps) improve from 57.58% to
60.67%, +3.09 [1.23, 5.06]. Handwritten joins remain competitive.
At 60k they cover both costs of the 10k learner and reach 75.94%.
At 100k they reach 76.38% and cover CPU for the 50k learner but
the learner still uses 3.99% more elapsed time. The latter comparison
has no covering handwritten cap yet. The cached integrated engine
reproduces the scores at matched attempts. Its own 50k comparison
to 100k forward still costs 3.86% extra CPU and 24.65% extra elapsed
including discovery. Keep timing claims specific to each engine.

Some earlier timing rows and the `sn-paid.json` aggregation recorded
a dirty checkout while other work was being prepared. The recorded
solver source and adapter digests match across the entire earlier
comparison. There were no committed fragment solver changes between
those runs. The integrated comparison ran from a clean checkout.

### Reproduction and review

The [implementation](../experiments/traced_fragments/inverses.py)
and [commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
are opt-in. The default remains handwritten joins. Discovery at
`c51008e` reproduces the pilot's programs, roles, costs, validation
and attempts exactly. On complete held-out folds the shared pilot
conditions reproduce the returned programs, actions, grades,
attempts and VM executions. Independent regrading agrees on 100%.
The final block stopped between measurements and resumed at the
next condition. Only complete audited outputs enter the comparison.
An initial attribution check treated rule IDs as one-based. The
action replay caught the error and the figures use zero-based IDs.

Review fixes in `e753249` limit both kinds of timed join to completed
fragments, preserve original rule IDs when the library changes, record
indexed subproblem IDs and exclude the world-v3 dev manifest from
discovery. These runs used attempt caps, all menu entries were
available, and no indexed fallback or world data entered the test.
The review findings do not affect the comparisons above. The regression tests cover missing rules across library reorderings.
All executed checks passed. The empty-list guard was skipped.

Evidence lives in `checkpoints/learning-value-20261221/` in the main checkout.

* `sr-where.json`, `launch/attribute-sr.py`, `sn-paid.json`,
  `launch/inverse-extended-sn.sh` and `launch/sr-pool.py` cover
  attribution and the extended uncached comparison.
* `launch/relearn-iu.sh`, `iu{0,1,2,t}-check.log`, `launch/integrated-it.sh`,
  `launch/finish-integrated-it.sh`, `audit-it?b{10,50}.json`,
  `launch/itproof.py`, `it-pool.json` and `launch/plot-inverse-scope.py`
  cover the cached integration. The original `launch/invcut.py` assumes the
  older list interface. `launch/planned-invcut.py` reads the ID mapping.
* See [Future work](../docs/STATUS.md#future-work) for remaining
  comparisons. The [later dev check](#first-dev-budgets-2026-12-25-pacific)
uses the integrated solver.

## Early questions save work but miss the target, 2026-12-25 Pacific

The same terminal inverse learner reached 71.82% and 74.91%
on tune. No early table improved either result. At 50k, spending
up to 512 attempts after 64 forward proposals matched accuracy
with 9.79% less solver CPU, 8.42% less job CPU and 6.98% less
elapsed. At 10k this setting reached 71.48%. A smaller limit
of 128 matched 71.82% at 10k with 3.17% less solver CPU.

At 50k the larger early table charged 2.28% of actual work.
It returned an answer early on 26.46% of requests and got
23.02% correct this way. Forward verification rejected 98.73%
of the early checks. The learner gained 0.34% and lost 0.34%
of all requests versus the terminal version. Starting at 256
instead and allowing depth two gave 74.23%. Only 0.69% of
requests returned via more than one step. This setting saved
15.06% solver CPU but lost accuracy and saved 11.90% elapsed.

No result cleared the cost or solve thresholds. The earlier
terminal method remains simpler. Rejected guesses never
bypassed the forward check. Independent grading agreed. See
`launch/{planned-early-ea.sh,meetpilot.py,meet.py,meet-src/,extra-checks.py}`,
`ea{10,50}-proof.json`, `audit-ea{10,50}.json` and
`extra-checks.json` in the same checkpoint directory.

## First dev budgets, 2026-12-25 Pacific

The [extended comparison](traced-learning-without-requests.md#holding-the-corrected-student-fixed)
now covers both clocks. The corrected student with learned inverses reaches **69.33%**
at 1M, against 69.50% with handwritten joins and 64.00%
with forward search. At 4+ steps the corresponding scores
are 46.00%, 46.33% and 37.33%. The learned vs handwritten
difference is −0.17 points [−0.53, 0.00]. The handwritten
solver reproduced all of its earlier programs and attempt
counts, and the independent grader agreed. The re-created
student used for the training bill has identical vocabulary,
definitions, priors and active prediction weights. Metadata
and the unused failure penalty differ.

The [registered extended comparison](traced-learning-without-requests.md#before-frozen-dev-transfer-2026-12-25-pacific)
charges the earlier measured training costs to each deployment.
Learning the inverse menu is additional. At 1M the learned
version uses 19.10% more total CPU and 15.47% more elapsed
than forward search. Give the latter more work before
comparing solve rates at covered cost. The elapsed difference
from handwritten joins is only 0.05%. There is no evidence here
for an efficiency advantage over handwritten joins. See
`launch/dev-self-ze.sh`, `ze-summary.json` and
`audit-ze{0,1,2}.json` under the same checkpoint directory.

## When should the solver ask if it already has an answer?

### Before comparing schedules, 2026-12-26 Pacific

A backward rule learned from examples may complete a program
long before the solver has enumerated its last forward layer.
The [early table](#early-questions-save-work-but-miss-the-target-2026-12-25-pacific)
recorded questions after a very short prefix. Instead try a
**full backward check as the set of available operands grows**.
The solver may recover a new argument, or find an operation
it could not try before. Can a simple geometric schedule use
what it learned earlier and avoid most of the remaining work?
There is a risk of returning an early wrong answer that happens
to match every visible example.

[Search with restarts](https://www.cs.utexas.edu/~diz/pubs/speedup.pdf)
motivates checking progress at different budgets. This solver
is deterministic. Only the backward check restarts. Keep all
the previously completed forward work. No optimality guarantee
from randomized restarts applies here.

* Estimate opportunity on train using archived searches at
  different caps from the same learner. First replay the rule
  of stopping on the first fit, beginning at 10k and ending at
  50k. Look also at longer runs where available. Compare to
  doing a full restart. Report losses from premature answers,
  extra solves and the fraction of forward attempts that could
  be saved, plus a conservative bill charging complete work
  again. These estimates use no labels to decide when to stop.
  Use tune, the earlier excluded training groups and logs from
  [shorter practice](traced-choosing-questions.md) for
  diagnosis only. No dev or locked test.
* If any learner could skip at least 10% of forward attempts
  on tune while losing at most 0.5 points, measure live.
  First use the corrected learner and the single-operation
  learned inverses on tune, at 10k and 50k. Keep the lifted
  vocabulary, cached calls and lazy completion. Put a check
  after one fifth of the forward work. Allow it the same
  fraction of the reverse budget and debit all probes and
  verification. Debit the rest at the end as usual. Test
  repeated checks at inverse powers of five down to 400
  attempts and a single earlier check at 4% as well. Compare
  no early check and an actual restart at the same total
  attempt limit. Check the ungraded learner too.
* Preserve the original forward order and pending work
  after a miss. Recheck the actual expression before a hit.
  Include all work of checking for matches and continuing
  search. Compare on 4+ steps, total solves, job CPU and
  elapsed with independent regrading. Predict a 10% saving
  on both clocks at 50k with no loss in accuracy. Consider
  a deployment gain only with working controls. Include a
  1M tune check if the screen passes or the longer archive
  suggests at least 15% savings with no loss. Compare to
  the terminal check with extra attempts to cover costs
  if necessary and reinvest savings in the cheaper method.
  Require a fresh comparison on excluded sources before dev.
  If a simple restart works just as well keep that.

Artifacts under `checkpoints/learning-value-20261221/`.

## A short search finds many answers worth accepting

[![Checks on archived searches](../reports/learning-value-20261221/early-return.png)](../reports/learning-value-20261221/early-return.png)

**Accepting all early fits misses the screen.** At 10k then
50k the corrected learner with learned joins could avoid
26.70% of forward attempts on tune, but solve rate drops
from 74.91% to 74.23%. Without grades in training it drops
from 72.51% to 71.82%. With handwritten joins the corrected
learner drops from 73.88% to 72.85%. Every loss exceeds
half a point. Compare full precision before rounding.
No live test of indiscriminate acceptance on this evidence.

On excluded sources with one-pass corrected forward training
and learned backward steps at deployment, a 160k check
before 800k can avoid **34.35%** of forward attempts.
The loss is 0.28 points, including both gains and losses.
When the short search fails, paying again for the entire
long search still saves 22.38% of attempts on average and
11.26% of solver CPU. That policy sometimes goes over
budget. The figures describe opportunity only. We have
yet to subtract the earlier probe cost from the final
allowance in an actual search with reuse.

These results use unmodified paired search cells and
average the decisions over the original orders. A short
forward hit always matches the longer one. Only a
backward step can cause disagreement. A first extract
found an older configuration with no cache. Replaced it
with the cached, graded full student. See
`launch/cutcounter.py`, `cc-plan2.log` and the paired inputs in `cc-plan.json`.

### Before testing agreement over time

The learner can observe changes of mind without ever
seeing a grade. Can it rely on an answer that survives a
substantial increase in effort? This adapts
[patience in early exit](https://arxiv.org/abs/2006.04152)
to a solver whose additional answers can come from a
different algorithm.

* Predict less than 0.25 points lost and at least 15%
  net attempt savings if a backward answer must first
  be found at 5% and again at 20% of the total attempts.
  Compare exact program agreement, first fit at either
  point alone, any fit at both points and accepting the
  cheaper half of join answers by operation price. Use
  an equal-probability independent decision among join
  answers as a control for accepting fewer. Always stop
  on an ordinary forward solution. Reuse forward attempts,
  charge prior reverse probes, and also estimate the cost
  of starting over on each miss. These are approximations
  from paired logs. Do not select on the final grade.
* Use the recorded runs of the one-pass learner on the
  excluded training sources at 200k, 400k and 800k. Try
  observing the first answer at 10% instead of 5% too.
  Compare losses at 4+ and report remaining headroom.
  As a test of learning, fit a small linear classifier to
  predict agreement with the final program from the price,
  action counts, work and changes so far. Include a classifier
  predicting correctness under the same conditions as a
  supervised reference. Compare a median cutoff from other
  source groups. Keep all appearances of a source together
  and try transferring the decision across budgets.
  These classifiers share earlier fitted solvers across
  the split, so treat them as preliminary. No training
  on tune or dev.
* For a rule saving at least 15% estimated net attempts
  with less than a quarter point lost overall and less
  than half a point lost on 4+ at two or more budgets,
  check on tune with live timed jobs. Prefer a simpler
  rule within the margins. Check the learner against
  accepting all early joins and the terminal-only solver.
  Retain the prior controls on costs and actual verification.
  Include earlier learning charges before a deployment claim.

## Does the same answer come back?

**The repeat at 10% and 20% passes the screen.** At 800k
attempts, seeing the same exact program twice keeps
76.65% versus 76.81% for the full search. The estimated
saving is 21.45% of attempts, including both earlier
reverse checks. At the originally predicted pair, 5%
and 20%, the loss is smaller but the savings fall short.
The first check has to find something. Making it very
early rules out many opportunities.

| What counts as agreement | First check | 200k | 400k | 800k | Savings at 200k | At 400k | At 800k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original full search | — | 75.87% | 76.39% | 76.81% | — | — | — |
| Exact program | 5% | 75.97% | 76.41% | 76.68% | 12.65% | 12.28% | 13.12% |
| Exact program | 10% | 75.71% | 76.36% | 76.65% | 18.08% | 17.89% | 21.45% |
| Any two fits | 5% | 75.66% | 76.33% | 76.64% | 18.87% | 19.96% | 20.11% |
| Any two fits | 10% | 75.55% | 76.20% | 76.57% | 23.20% | 23.86% | 26.26% |

For exact agreement at 10% and 20% the changes at
4+ are −0.42, +0.05 and −0.14 points. Independent decisions
on backward matches at the same acceptance rate
lose 0.36, 0.20 and 0.20 points overall. The last
difference from observing agreement is small. Taking
any two fits also passes at 400k and 800k with both
settings. Always take the second answer in that case.

Neither classifier passed on two budgets. The classifier
predicting later agreement at the 10% checkpoint pair
saves 11.27% to 15.37% of attempts, losing at most
0.11 points overall. A classifier predicting correctness
saves 11.62% to 13.42%. The price median saves 11.70%
to 13.52%. Transferring the predictors between budgets
can eliminate almost all savings. The results condition
on the earlier fits. Reuse is important here. At 800k
restarting in full for the exact 10% check would spend
3.51% **more** attempts and 14.09% more solver CPU.

The simulation charges all preceding backward probes
even if an early miss makes the next check unnecessary.
It assumes full final reverse allowances and counts the
earlier probes on top. Real runs must share one reserve.
See `launch/ccpatience.py` and `cc-patience.json`.

### Before live checks of repeated answers

Use a single chart and the same 10% total backward
allowance. At 10% of forward work spend at most 10% of
the reverse allowance. At 20% spend at most another
20% and only if the earlier attempt found a match.
If an ordinary forward expansion reaches the goal,
stop as usual. Debit actual probes and verification.
Keep the forward search intact. Give all unused reverse
effort to the final check.

* Primary rule at 50k, require the same program twice.
  Compare any two fits, a single check at 20%, the
  original, and an actual restart on a shared budget.
  Include 5% as the earlier checkpoint and 10k as the
  shorter budget. Use the corrected learner with learned
  inverses. Include the ungraded learner and a 1M check
  of the primary and simpler alternatives on tune.
  Check parity on the ordinary forward prefix, the
  early fits and disabled implementation.
* Predict savings of at least 10% on both clocks at
  50k or 1M with at most half a point lost overall
  and one point on 4+. If so, measure reinvestment
  and confirm on separately fitted groups. For a
  gain at fixed cost require positive overall and
  4+ changes with a positive lower paired 95% bound
  overall. For a cost-only result require the savings
  and accuracy margins above. Compare to a single
  check and accepting any match before crediting
  repeated agreement.

## A live early check is cheaper than waiting for agreement

![Live search on tune with the backward checks charged](../reports/learning-value-20261221/live-early-return.png)

**Repeated agreement missed the target.** The corrected
learner at 50k skipped 13.64% of forward attempts but
saved only 6.99% CPU and 5.61% elapsed. It lost 0.69 points
overall and 1.77 on 4+. At 1M it went from 77.66% to
77.32%, saving 5.25% and 4.07%. With no grades in
training, agreement at 50k went from 72.51% to 72.85%
while saving 5.18% and 0.92%. At 10k the primary rule
kept 71.82% and 68.38% respectively and cost extra CPU.
The 5% alternatives also missed the target.

The simpler alternative passes on tune **only for the
ungraded learner at 1M**. One check at 20% held 73.88%
and 68.14% on longer programs, saving 17.32% CPU and
11.35% elapsed for deployment. The same rule at 50k
lost 0.69 points for both learners. On the corrected
learner at 1M it lost 1.77 points on longer programs.
A restart looking for the same answer twice on the
ungraded learner at 1M saved just 5.80% CPU and 4.84%
elapsed. These are single timings.

Why the difference from counting attempts? In the passing
case 5.50% of requests account for 30.70% of forward work
saved. The early probes themselves cost 9.71% of summed
search time. A repeated answer is less frequent and does
not guarantee correctness. Just 50.00% of the ungraded
learner's early returns on agreement at 1M were correct.

The disabled version and the original short-budget paths
matched exactly. Restarting reproduced the early answers
and debits at both checkpoints for the primary rule. The
live criterion compares emitted action sequences. There
were no cases of the same expanded program via different
actions for that rule. All grades replayed. See
`launch/{patience.py,patience-src/,patrestart.py,ptproof.py}`,
`{pj,pu}{10,50,1000}-proof.json` and `{pj,pu}-check.json`
in the evidence directory.

### Before testing one check on excluded groups

Freeze the existing ungraded two-way learners
`ro{order}{fold}-submitted`. Compare the ordinary terminal
check with a single check at 20%, rotating timing order.
Use 1M as primary, 50k for sensitivity. Sum across folds
then take medians across the same three training orders.
Predict the single check saves at least 10% on both job
clocks at 1M with the same accuracy margins as above.
Report sensitivity including the common practice and
discovery charge. Reinvest at 10%, 25%, 50%, 100% extra
attempts then double until both deployment costs of the
original are covered. Report the last affordable and
first covering budgets. Check per-order sensitivity and
grouped intervals keeping all orders of a source together.
Apply the same criteria as for the live comparison. No
use of dev or locked test.

## The cost and accuracy of checking before the end

![Checking once during search and spending the savings](../reports/learning-value-20261221/early-check-budget.png)

**On excluded sources, faster search comes with a
small accuracy loss.** Across orders, the
ungraded learner's deployment at 1M costs 21.58% less
CPU and 14.57% less elapsed with one check at 20%.
Solves fall from 76.42% to 76.16%, −0.26 points
[−0.50, −0.03]. On 4+ steps the change is 63.11%
to 62.69%, −0.42 [−0.95, 0.09]. Every order saves
at least 18.05% CPU and 14.57% elapsed and stays
within the registered accuracy margins. The simplicity
of the check and the savings favor it for repeated
use under a latency constraint. Keep the end-only
check for solve rate.

* The solver stops early on 6.80% of requests, with
  57.52% of those answers correct. This skips 33.53%
  of the original forward attempts. Relative to waiting
  it rescues 0.18% of requests and loses 0.44%.
* At **1.1M**, still affordable in every order, 76.20%
  trails by 0.23 points [−0.46, −0.02]. Longer cases
  lose 0.33 points. Even at 1.25M the result is 76.18%
  and elapsed time rises 2.80% despite CPU falling 6.28%.
  At 1.5M both clocks exceed the reference and the
  difference is −0.13 [−0.36, 0.08].
* Adding the same discovery and training cost leaves
  13.34% CPU and 7.23% elapsed savings at 1M. At 1.1M
  those become 7.39% and 3.36%. The 10% cost criterion
  passes for deployment alone.

**At 50k, stick with the original even for cost.**
73.63% becomes 73.02%, a loss of 0.62 points
[−0.96, −0.29] calculated before rounding, and 57.96%
becomes 56.84% on longer cases. Savings of 10.11% CPU
and 8.69% elapsed also miss the joint threshold.
At the last affordable limit of 55k, the early check
still trails by 0.42 points [−0.78, −0.08]. At 62.5k
it gets 73.39% at −0.94% CPU and +0.75% elapsed.
At 75k it reaches 73.65% [−0.38, 0.40 for the change]
and costs more on both clocks. The two intermediate
limits of 62.5k and 1.25M, each cheaper only on CPU,
are omitted from the figure.

This used the frozen submitted-path learners and
self-generated backward steps, with 10% of the budget
reserved for reverse search and indexing off. The early
check uses at most 20% of the reverse allowance. When
it misses, ordinary expansion continues and the late
check gets what remains. Used deployment jobs in fresh
processes, rotating the order, with the original training
and discovery bills for the sensitivity. Checked the
frozen policies, timers, early debits, stored prefixes,
matching earlier 50k outcomes and independent grades.
The paired source intervals group all orders of a request.

The first run stopped at a config check that omitted the
new mode. Another stopped on a reader treating an optional
exit stage as an indicator. The precheck confirmed the
field holds the stage percentage or null. Fixed the reader
and reused the completed timings without changing the
search. See `launch/{ptfold.py,ptocheck.py,patience.py,patience-src/}`,
`early-return-pto{,-resume,-audited}.log`,
`pto-{base-precheck,charge-check}.log`,
`pto{1000,50}-read.json`, `pto*v*b*`,
`audit-pto*v*b*.json` and `launch/plot-early-check-budget.py`.

## Can a learned rule ask a second backward question at the end?

Before testing, 2026-12-26 Pacific. A [cycle-based
queue](learning-to-undo-search.md#multiple-inverse-steps)
recovered few new programs. The [early lookup table](#early-questions-save-work-but-miss-the-target-2026-12-25-pacific)
used a tiny chart. Try the learned menu from independent
exploration on a mature forward chart. Use the ordinary
one-step procedure first. Then allow an inferred value
missing from that chart to become the goal of a second
lookup. Both steps may have an independently computed
sibling. For example, if the learner has found how to
undo addition and multiplication, it might solve
`a + b * c` given values for a, b and c even if it
has not built the intermediate product.

* Keep forward search fixed. Give ordinary one-step
  search half the 10% reverse allowance first, then
  try another step on up to eight distinct intermediate
  goals from low-cost proposals. Allow up to a quarter
  of the remaining work to propose the goals, then
  divide the balance among their single-step searches.
  Also try a smaller share of a quarter for this
  extension and vary goal capacity from two to 32.
  Reuse already materialized siblings for generating
  goals. Deduplicate subgoals. Replay both forward
  steps on every example for any returned program.
  Charge every inverse query and forward application.
* Screen on tune with learned prices and the same
  independently discovered one-operation rules.
  Test the corrected student and the ungraded learner
  after 25k practice on visible requests. Start with
  10k and 50k, the same caching, delayed execution and
  lifting. Check original one-step parity, displacing
  the same share of one-step work but assigning inner
  inverse bodies at random within compatible types,
  and a higher one-step cap if needed. Record how
  often a second step is used and its net benefit.
* Expect more opportunity at 10k. Require a gain
  of half a point averaged over limits and models,
  no loss on either learner on average, a gain on
  4+ and improvement over the shuffled inner step
  before trying this on training folds. Use the
  primary setting first. Treat a gain only with
  another capacity or share as exploratory, requiring
  another order on tune. Otherwise close this avenue.
  Require a positive paired lower bound on excluded
  sources vs the ordinary control given enough extra
  search to cover CPU and elapsed including learning.
  No dev or locked test. Prefix `lc` under
  `checkpoints/learning-value-20261221/`.

## A second inferred goal can work but seldom adds a solve

**Keep a single backward step.** The extra step gained
0.26 points on average over the limits and policies at
equal attempts. On 4+ it lost 0.22. The favorable 50k
results both disappear on 4+.

| Tune | Limit | One step | Two available | Shuffled inner | Used both | Correct via both |
|---|---:|---:|---:|---:|---:|---:|
| Corrected | 10k | 71.82% | 71.82% | 71.48% | 0.34% | 0.34% |
| Corrected | 50k | 74.57% | 75.26% | 74.57% | 1.03% | 0.69% |
| Visible practice | 10k | 67.70% | 67.35% | 67.01% | 0.69% | 0.34% |
| Visible practice | 50k | 71.13% | 71.82% | 71.13% | 0.69% | 0.69% |

The last columns use all requests. The extension spent
1.61% to 2.05% of charged attempts. With fewer or more
goals the mean changes were +0.17 and 0.00 points. With
a quarter share the change was +0.34 and 4+ tied. No
variant passed. Covering both clocks on the corrected
policy took 11k and 55k for one step, scoring 71.82% and
74.91%. With visible practice the original limits
covered. This is a screen on one practice order.

The first archive check used a set operation on a
dictionary. Corrected it to compare keys and resumed
the completed cell. The first ordinary cell in the
private build directory included compilation. Repeated
with a warm build and verified decisions and work.
The disabled extension matched the ordinary solver.
Independent grading passed. See `launch/latechain.py`,
`launch/latechain-src/`, `launch/lcgrid.py`,
`two-backward-steps.log`, `join-two-deep.log`,
`lc-results.json`, `launch/lcwarm.py` and
`lc-pdi-warm.json`. 2026-12-26 Pacific.

## Optional earlier check in the shared solver

Add `--early-joins` to the delayed, attempt-limited
runner to reproduce the 20% check. The
[guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
explains the timing and the risk of an earlier wrong
answer. Search behavior without this flag is unchanged.
The native entry point is now `fragment_search_v6`.

Checked order zero on the first excluded training fold
at 50k and 1M against both the earlier implementation
and ordinary search. Programs, grade, attempts,
executions and join charges agreed throughout. The
initial private copy omitted two dependencies used
by the run digest and stopped before search. Completed
that copy, then repeated verification from the shared
tree. See `launch/oncecheck.py`, `ocmirror-check.json`,
`ocprod-check.json` and `ocprod-verify.log`. The
verification runs carry no new timing claim.
2026-12-26 Pacific.
