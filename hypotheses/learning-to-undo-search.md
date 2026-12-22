# Can wasted search teach the solver how to work backward?

## Initial comparison, 2026-12-21 Pacific

**Learn from cycles.** An action followed by another action
that returns the original value wastes a trial in forward
search. It also reveals how to undo a computation. On a
future request, apply the second action to the *goal* to
guess a predecessor. Check the first action on that guess.
Learn both directions from black-box observations, without
an inverse table, extra demonstrations or a look at a
reference implementation.

This combines [self-supervised reversibility](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0e98aeeb54acf612b9eb4e48a269814c-Abstract.html)
with the aim of [bidirectional program search](https://arxiv.org/abs/2110.11536).
The [traced solver](traced-open-search.md) has a few
hand-supplied inverses for final joins. The [typed search](search-learning-across-machines.md#a-common-estimator-on-both-machines)
has none. Start on the latter, where simply [inventing more
actions](search-learning-across-machines.md#invented-functions-cost-more-opportunities-on-typed-lists)
was expensive and lost solves.

1. Use the same discovery stream as [the common-estimator
   comparison](search-learning-across-machines.md#a-common-estimator-on-both-machines),
   from equal initial prices, with the same type bound, type
   and relation features, updates and charges. Observe the
   normal first 12.5% forward search. Keep counts of ordered
   pairs tried and how often the pair returns to its parent,
   using exact search keys. Exclude unchanged intermediate
   states. No extra trials for collecting evidence. Freeze
   the pairs for the remaining stream. Keep learning action
   costs from submitted paths at the usual times.
2. Give a forward operation its best observed undo action,
   ranked by returns divided by trials plus two, requiring
   at least two returns. Consider both passing all such
   pairs and requiring the score to reach 20%. Work from
   the target in order of short, cheap forward suffixes.
   Test each predecessor by forward execution. Store the
   witnessed suffix under the predecessor key. A forward
   visit can then complete that suffix. Count every actual
   computation in both directions, including verification,
   exceptions and rejected guesses, in the same call cap.
   Charge all elapsed time including learning and the usual
   independent grading. Preserve signed zeros for merging.
3. Try up to 32 or 128 calls in the reverse search from
   the 1024 allowance. Compare one step and multiple steps.
   Compare with the original forward learner, the same code
   with reverse search disabled, a type-compatible shuffled
   assignment of undo actions, and a control that tries
   cheap compatible pairs without observing returns. Use
   fresh processes and matching orders. Check the original
   answers and work are exactly reproduced with no reverse
   steps. Replay all winning paths with the original executor.
   Confirm the model updates use earlier submissions only.
4. Predict +2 percentage points on the original stream
   vs forward only, including a gain on distance 4+.
   Advance if seed 0 gains at least a point with positive
   long change, or saves 10% CPU and elapsed at no loss.
   Prefer the cheapest variant within half a point. If
   promising, repeat orders 0, 1, 2 and change every target
   as in the earlier replication, starting over. Give the
   cheaper competitor 10%, 25%, 50% then 100% extra calls
   if needed for CPU and elapsed coverage. Attribute an
   effect to learning which operations reverse others only
   with positive paired 95% intervals resampling roots and
   positive long changes at covered cost against the original
   and the strongest unlearned backward comparison. Also
   compare with learning frequencies alone.

All input is stripped discovery data. No evaluation tasks,
world-v3 tuning or locked test. Keep the previous prepared
inputs and metadata under `checkpoints/traced-open-20261220/`
and new results, pilot code and digests in
`checkpoints/learning-value-20261221/`. Test on traced after
the typed pilot, distinguishing any gain from the effect of
extra handwritten inverses.

## Initial typed result and replication plan

![From observing failures to solving longer chains](../reports/learning-value-20261221/undo-pilot.png)

**A cycle only needs to suggest a way back.** On the first
order 3.27% of observed pairs returned to the parent. One
example is applying half after double. Some pairs were
unreliable on other inputs. Each candidate answer still
had to work in the forward direction.

| Typed search, 1024 calls | First encounters | Distance 4+ | Actual calls vs forward |
|---|---:|---:|---:|
| Forward | 45.05% | 14.19% | — |
| Observe only | 45.05% | 14.19% | 0.00% |
| Cheap compatible undo, 32 calls | 46.17% | 15.79% | −0.12% |
| Shuffled, 32 calls | 45.48% | 14.78% | +0.66% |
| One step, 32 calls | 50.00% | 22.00% | −6.85% |
| Up to eight steps, 32 calls | 51.01% | 23.43% | −7.40% |
| Up to eight steps, 128 calls | 51.33% | 24.35% | −4.36% |
| Same, require 20% | **51.54%** | **24.69%** | **−5.91%** |

The last version gains 6.49 points [5.27, 7.71], and 10.50
[8.65, 12.34] at 4+. It used 15.86% less job CPU and 18.48%
less elapsed in this order. Timing varied even for identical
answers, so use the repeats. With the 20% threshold and a
32-call limit, one step gives 49.79%, multiple steps 50.80%.
Cheap compatible one-step guessing tied cheap multi-step at
32 calls. Giving cheap guessing 128 calls gave 45.85%.

Use **128 calls, up to eight steps, 20%** for replication.
Keep the earlier criteria and repeat even the pilot order
with a balanced rotation. Also compare an unlearned rule
that tries the operation itself when it maps its type to
itself, and the cheapest compatible one otherwise. This is
a stronger test for involutions such as reversal or negation.
Use the cheap 32-call multi-step control, this rule and the
shuffled control at 128. Include unconditional frequencies
with and without learning undo. Charge both clocks over fresh
processes. Estimate the effect of opportunity cost with a
larger forward budget even if both clocks are covered.

Original forward answers and call counts reproduced exactly.
The first audit command consumed its identity comparison as
the output name. Reran the full audit with the correct output
argument. Every solution and update prefix checked. See
`launch/{undo.py,undo-run.py,undo-pilot.sh,undo-check.py,undo-pilot-proof.sh,plot-undo-pilot.py}`,
`u0-*.{json,rows.jsonl}` and `u0-proof-full.json`.

### Traced check, before collecting cycles

Observe full columns of valid operations in the ordinary
delayed forward search. No extra trials for collection.
Look for compositions that return a changing argument to its
original value simultaneously across the shown cases. Include
unary pairs, doubling up one operand and binary pairs sharing
the other operand, keeping its position. Count a pair once
per complete trial, even when it returns a duplicate value.
Delayed search only materializes part of its frontier. This
bias and the exclusion of failed executions limit interpretation
as an inverse probability.

Use the corrected student on mine and test joins on tune,
50k, 10% reserved as usual. Learn per forward operation
and operand role the highest-scoring reverse partner with
the same support and shrinkage as on typed. Try zero, 20%
and 80% cutoffs. A cheap predecessor has to occur in the
forward chart and the forward operation must reproduce the
whole target. Count guesses, failed guesses and checks.
Compare to the usual handwritten inverse table, no joins,
a shuffled assignment matched by call types, and a cheap
compatible assignment. Try replacing the table or spending
a quarter or half of the reserve before the existing joins.
Keep the cost of fitting separate, and charge it when
projecting a complete run. Expect less benefit here due to
the existing joins and fewer reversible functions. Advance
for +1 point vs handwritten with 4+ positive, or within
half a point with only learned inverses and both clocks
covered. Repeat with excluded sources including profile
collection only on the remaining groups. Require positive
intervals vs the unlearned rules before concluding the
inverses transfer. Do not train from evaluation examples.

## Learning an inverse transfers to changed targets

![First encounters with backward search](../reports/learning-value-20261221/undo.png)

**Search can learn from attempts that go nowhere.** The
first 12.5% of requests use forward search alone. Keep
statistics of consecutive actions that return to their
starting state. Use a promising second action to suggest
how to undo the first on *later* requests, retaining the
backward link only if executing forward reaches the target.
The solver continues learning prices in every arm.

| First encounters | Original goals | Distance 4+ | Changed goals | Distance 4+ |
|---|---:|---:|---:|---:|
| Forward | 44.95% | 14.33% | 44.13% | 13.95% |
| Forward, 25% extra calls | 46.40% | 16.26% | 46.15% | 16.67% |
| Cheapest compatible | 45.74% | 15.53% | 45.02% | 15.25% |
| Use the operation itself if possible | 46.08% | 16.18% | 45.71% | 16.56% |
| Shuffle learned partners within types | 47.00% | 17.46% | 46.35% | 17.30% |
| Learn reverse partners | **51.40%** | **24.46%** | **50.78%** | **24.17%** |
| Frequency prices alone | 44.06% | 12.23% | 42.70% | 11.30% |
| Frequency prices plus reversal | 50.46% | 22.59% | 49.59% | 21.90% |

Over orders 0, 1 and 2, the change over forward search
is **+6.45 points [5.43, 7.48]** and **+6.65 [5.62, 7.66]**.
Actual calls fall 5.89% and 5.59%, CPU 6.13% and 6.65%,
elapsed 7.64% and 5.38%, respectively. The learned partners
beat the strongest shuffled comparison by +4.40 [3.53, 5.28]
and +4.43 [3.63, 5.27], also at lower CPU and elapsed. The
additional forward budget still trails by 5.00 and 4.63
points despite using over 20% more of both clocks. Each
stream learns from scratch. Every target changes in the second
stream, with the same roots. Intervals resample roots and keep
all appearances together within a stream.

Even dropping all context features, learning reverse links
improves solve rate by 6.40 and 6.90 points and reduces
job CPU by 11.85% and 9.22%. With backward search enabled,
conditional prices add 0.94 and 1.19 points at an extra
4.14% and 4.02% CPU, 5.21% and 6.29% elapsed. Check the
registered cost ladder for that incremental comparison.

The new forward runs matched the earlier answers and call
counts, cold replays verified 100% of submissions, and
the opportunity counts, chosen rules and update histories
checked. This is a result for `wl-core-v1` on discovery
streams, separate from the traced benchmark. See
`launch/{typed-confirm.sh,ur-run.py,ur-check.py,undo.py,plot-undo.py}`,
`ur{1,2}-proof.json` and corresponding raw rows. Before
adopting this in the typed solver, require exact paths and
work on these same comparisons for the integrated method
and unchanged forward control.

## Can learned reverse operations replace the handwritten table?

On traced training search **3.57% of eligible completed
pairs** gave the original argument back. Reverse twice,
increment then decrement, and subtract then add back the
shared argument are examples. Learned joins check the
forward result on every shown example before submission.
The word price model, tagged operators and library are
identical for all methods. The table below is tune, 50k.

| Terminal procedure | Solve | 4+ | Change in solver CPU vs handwritten |
|---|---:|---:|---:|
| No backward search | 70.79% | 61.95% | −15.01% |
| Handwritten | 73.88% | 64.60% | — |
| Disabled learning in pilot build | 73.88% | 64.60% | +1.74% |
| Cheap partner | 71.13% | 61.06% | +11.78% |
| Shuffled partners, 20% cutoff | 72.16% | 61.95% | +20.00% |
| Learned only, 20% cutoff | 74.23% | 65.49% | +13.80% |
| Learned only, 80% cutoff | 74.23% | 65.49% | +9.08% |
| First half learned, 80% cutoff | 74.57% | 66.37% | +3.26% |

For each allocation of the reserve, the cutoffs 0%, 20%
and 80% give identical aggregate scores. A quarter of the
reserve before the handwritten procedure also gives 74.57%.
The hybrid misses the one-point improvement criterion and
the learned-only method needs less work or a cost-covered
control. A single 50k training pass with observations
costs 65.69 CPU s and 9.62 elapsed s including all solving.
This pass also returns programs. It does not measure the
incremental cost of recording pairs.

The disabled variant agrees exactly with the unmodified
engine and all grades replayed independently. See
`launch/{cycles-src/,cycle.py,cycle-cyt.sh,cycle-check.py}`,
`cyt-{profile,proof}.json`, `cyt-*.rows.jsonl` and
`audit-cyt{,-profile}.json`.

### Stop proposing predecessors earlier

Keep the same forward frontier at 45k. A contribution from
a quarter of the reserve suggests that we can eliminate
most of the 5k reverse work. Try 128, 512, 1024 and 2048
calls including checks, leaving unused work unspent.
Keep the selected partners fixed at 80% and include the
handwritten comparison at each allowance. Check the stronger
control with 10%, 25% more total search if either clock
makes coverage necessary. Compare both to the original
handwritten 50k procedure. Prefer the smallest reverse
budget within half a point overall and at 4+, saving both
job CPU and time. Verify the full 50k result with extra
control budget regardless. If a comparison passes, repeat
on held-out training folds against no joins, the strongest
handwritten and shuffled controls. The empirical test of
learning requires positive intervals over sources against
the unlearned *generic* controls. Compare separately
against the domain knowledge in the existing solver.

### Shorter reverse searches on tune

A short reverse phase passes the screen. With 45k forward
attempts and **128 reverse attempts**, the generic learned
rules score 73.54%, 64.60% at 4+ vs 73.88%, 64.60% for
the original handwritten 50k procedure. Job CPU falls 9.58%
and elapsed falls 10.85%. Handwritten at the same short cap
gets 73.54% and 63.72% and costs less still. With 512 or 1024
learned attempts, the scores are 73.88% and 64.60%. At 2048
and 5k the scores are 74.23% and 65.49%. Giving the handwritten
control 62.5k total gives 74.57% and 66.37%. Cost ordering
changed for the 5k method between blocks, even the 55k control
ran faster than the 50k comparison in this block. The first
timing alone cannot establish a win. Independent regrades
agreed throughout. See `launch/{reverse-cost.sh,cq-check.py}`,
`cq-proof.json` and `audit-cq.json`.

Take the registered minimum of 128 to the held-out folds.
Use both 128 and 5k for the type-compatible shuffled and
handwritten comparisons. Include no joins at 50k total,
the cheap partner control, the full learned version and
the larger handwritten budget. Fit each reverse table
only on the mining groups of the corresponding policy.
Keep the same 80% cutoff. Group repeated observations by
source code. Require positive intervals vs generic controls
at covered costs. Give the control 10% and then 25% more
total work as necessary. Profiler cost is separate because
the forward pass also returns programs.

### Multiple learned steps in traced search

Before measuring, try the transfer that mattered for typed
chains. Apply learned predecessors to predecessors. When
a forward action re-creates the current target on *all*
examples, its input becomes a new target with a witnessed
continuation. Order the backward search by accumulated price.
Keep seen columns, store the path, and look up a meeting
point in the existing chart. Count all attempts including
checking the forward direction in the same reverse reserve.
No operation-specific inverses. Require a v4 check before
adoption. The [earlier depth-two experiment](traced-open-search.md#negative-screens-and-reproduction)
tested an ordering of prescribed suffixes.

Use the learned tables already fixed, unchanged prices, 10%
reserve on 10k and 50k caps on tune. Compare the one-step
algorithm, one step under the new scheduler and depth limits
2, 4 and 8. Include shuffled partners and the original
handwritten joins. Give cheaper controls 25%, 50% and 100%
more work as needed. Require at least a point over the best
one-step learned control plus positive change at 4+, or
at least 15% lower job costs without solve loss. Check for
a positive paired change at covered cost over the held-out
training groups before claiming a benefit from longer paths.
Require a separate gain over the handwritten solver before
claiming improved accuracy over the deployed system.

### Paying for context on typed chains

Combining conditional prices and learned reverse steps gives
51.40% and 50.78% on the original and changed goals. With
only frequencies and backward search, allowing 10% more
work gives 51.31% and 50.51%. That control still costs
1.86% and 1.58% less elapsed. With 25% more work the
control scores 52.07% and 51.54%, covering both costs.
Timing changes considerably between blocks. At this larger
cap the conditional learner used 26.99% and 27.01% less CPU.
No evidence that the incremental gain from conditioning
covers its own cost here. The reversal result comparing
like policies stands. See `launch/typed-extra-{ue,ue25}.sh`,
`ue{1,2}-proof.json` and `ue25{1,2}-proof.json`.

## What transfers to held-out traced groups?

**The tune result overstates the replacement value.** All
methods use the same corresponding student per group. At
50k, learned joins transfer well over forward search, but
lose to the existing hand-supplied knowledge and are more
expensive. Shortening the reverse pass hurts accuracy
substantially on these groups. The gain over shuffled
partners is small. Shuffling preserves the matching types
and the selection of actions for which an inverse is known.
It also preserves some useful pairings by chance. In
particular the partner for addition survives in every fold.

| Procedure | Solve | 4+ | Change in job CPU vs learned at same reverse allowance |
|---|---:|---:|---:|
| Handwritten, 128 | 74.04% | 57.72% | −3.18% |
| Shuffled, 128 | 73.06% | 55.76% | +0.28% |
| Cheap, 128 | 71.31% | 53.51% | −6.91% |
| Learned, 128 | 73.65% | 56.60% | — |
| Forward only, 50k | 70.87% | 53.09% | −18.07% |
| Shuffled, 5k | 74.57% | 58.43% | −0.73% |
| Handwritten, 5k | 75.69% | 60.96% | −1.72% |
| Learned, 5k | 74.91% | 58.99% | — |

With 5k reverse attempts, learned vs handwritten gives
−0.78 points [−1.37, −0.20]. Learned vs forward is +4.04
[3.13, 4.99] with 22.05% more CPU and 23.08% more elapsed.
Learned vs shuffled is +0.34 [0.10, 0.64] at 0.73% higher
CPU and 0.04% higher elapsed. These deployment comparisons
omit the separate training pass. The table uses the short
or long learned run as the denominator within each block.
Intervals group by source code. All models and inverse
profiles exclude their own scoring groups. Every return
regraded successfully. See `launch/{cycle-holdout.sh,cycle-pool.py}`,
`cy{0,1,2}-profile.json`, `ch{0,1,2}-proof.json`,
`ch-pooled.json` and the corresponding audits. Follow the
registered ladder with larger generic controls.

### Multiple inverse steps

No promotion. On traced tune, the new scheduler with one
step reaches 70.10% at 10k and 74.23% at 50k. With up to
two, four or eight steps these become 70.79% and 74.91%.
The legacy one-step method scores 70.45% and 74.23%. The
multi-step method gains at most 0.69 points over this control,
and its 4+ rates of 54.87% and 65.49% are lower and tied.
Deep joins account for 0.69% of tasks at each cap. The
handwritten solver gives 71.48% and 73.88%. The shuffled
control with depth four gives 69.42% and 72.85%. No method
satisfies the speed criterion against both one-step
controls. The new queue retains only the first admitted
witness per predecessor, so it can drop other suffixes
that would have fit the remaining depth. Independent
regrading agrees on every answer. See
`launch/{back-src/,back.py,back-tune.sh,back-check.py}`
and `{audit-bt10,audit-bt50,bt10-proof,bt50-proof}.json`.

### Shuffled inverse partners with more work

The contribution from assigning the right partners is
uncertain at matched compute on traced. The short rule
gives 73.65% vs 73.31% after giving the type-compatible
shuffle 10% more work, +0.34 points [−0.10, 0.79]. With
the full reverse pass it gives 74.91% vs 74.82%, +0.10
[−0.25, 0.45]. The shuffled full-length control costs
more on both clocks. The forward-only control at 62.5k
gets 71.36% and 53.93% on 4+, still short of covering
both costs by 12.05% CPU and 16.63% elapsed for the full
rule. The cheap pairing at 10% extra work scores 71.55%
and 53.93%, also cheaper on elapsed. See
`launch/{cycle-cover.sh,cycle-pool-cover.py}`,
`chn-pooled.json` and `audit-chn{0,1,2}.json`.

**Fill the missing cost comparisons.** Give forward-only
75k and 100k, the cheap partners 25% then 50% more work.
Use the first covering comparison. This can establish
the contribution from bidirectional search. It cannot
establish the advantage of choosing the particular partners,
which failed its test above.

### What the simpler controls buy

![Cost controls for learning from cycles](../reports/learning-value-20261221/cycle.png)

On held-out training groups, the 5k reverse allowance at
50k total reaches 74.91% against 71.75% for 75k forward,
+3.17 points [2.29, 4.08]. At 4+ the change is +4.35
[2.54, 6.28]. Job CPU falls 17.16% and elapsed falls
20.51%. Even doubling forward work to 100k gives 72.33%.
For the shorter allowance of 128 attempts, the first
larger cheap-partner control covering both clocks is
56,410 with 160 reverse attempts. It reaches 71.75%
against 73.65%, a difference of +1.90 [1.22, 2.61].
These measurements exclude profiling the cycles.

The type-compatible shuffled control already reached
74.82% with 10% more attempts. The covered advantage over
shuffling is uncertain. Handwritten inverses still do
better. Keep the comparison as evidence for searching in
both directions. To isolate what is learned, test
[synthesizing procedures](traced-synthesizing-inverses.md)
instead of only searching over existing words. Regrading
agreed throughout. See `launch/{cycle-extended.sh,cycle-pool-extended.py,plot-cycle.py}`,
`audit-chx{0,1,2}.json` and `chx-pooled.json`.

### Checking the integrated typed solver

[The implementation](../experiments/typed_prices.py) at
`24c8ce2` reproduces the original and changed-goal experiments.
Both methods have identical paths and work to their corresponding
pilots. In the new alternating-order jobs, observed cycles change
44.95% to 51.40% for the original goals, with 6.91% less CPU
and 0.93% less elapsed. For the fresh goals the change is
44.13% to 50.78%, with 11.87% less CPU and 9.84% less elapsed.
The work savings are 5.89% and 5.59% respectively. Absolute
times for both methods increased appreciably since the first
runs. Compare costs within a block. See
`launch/{integrated.py,typed-integrated.sh,typed-implementation.sh}`,
`ui{1,2}-proof.json` and the corresponding `ui*.rows.jsonl`.

### A search key alone cannot certify a suffix

A post-implementation review found a counterexample for
extended function sets. A dictionary can have the same
search key as a differently ordered dictionary. Asking for
its entries observes the difference. A backward path
verified on one can therefore fail on the other. The
earlier measurements on the fixed vocabulary check each
submitted answer by replay, so this issue does not invalidate
any recorded solve. It limits the implementation's guarantee.

Before rerunning, change the solver to replay every
proposed suffix on the **actual** state where the two
searches meet. Charge each replay step, including failures,
against the shared call budget. Do not start an unaffordable
replay. Keep the key as a proposal index and leave forward
pruning untouched. Add a regression on reversed dictionary
order and check both a direct and an interior join.
Expect little change at 1024 calls but allow paths and
work to change. Repeat both goal sets and all orders from
scratch, including forward controls. Retain the result if
each improvement still exceeds four points with less work
and job CPU. Include comparison to shuffling and a larger
forward allowance again if the work or paths change.

The fix landed in `d08526e`. The initial regression
fixture passed a whole definition where `FunctionDef`
expects just the function body. With the fixture corrected,
the tests accept the matching insertion order, reject a
reversal and check the full charges on direct and interior
joins. See `typed-sound.log`, `typed-order.log` and
`typed-recheck.log`.

## Replaying at the meeting point

![Forward controls and charged inverse search](../reports/learning-value-20261221/undo-checked.png)

The correction in `d08526e` reproduces **100% of returned
paths and grades** on both goal streams. Charging suffix
replay increases actual calls by 0.061% on the original and
0.054% on changed goals relative to the earlier algorithm.
Forward paths and work match exactly. Independent replay
agrees throughout. A follow-up review of the dictionary
counterexample found the new checks cover both join sites.

| Goals | Forward | Reverse enabled | Gain and 95% interval in points | Calls | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 44.95% | 51.40% | +6.45 [5.43, 7.48] | −5.83% | −9.11% | −8.02% |
| Changed | 44.13% | 50.78% | +6.65 [5.62, 7.66] | −5.54% | −10.02% | −10.74% |

Both learners update from their own answers. Use 1024
calls including reverse guesses, forward checks and
replay. Restricting to distance 4+ gives +10.13 points
[8.59, 11.70] and +10.22 [8.72, 11.77]. Shuffling
partner functions within compatible types gives 47.00%
and 46.35%. Giving forward search 25% more calls gives
46.40% and 46.15%. Time varies from block to block.
The table uses the newly interleaved comparisons and
supersedes the pilot timing for the integrated solver.

See [the implementation](../experiments/typed_prices.py),
[the tests](../tests/test_typed_prices.py) and the main
run directory, `launch/{typed-verified-rerun.sh,typed-verified.sh,typed-verified.py,undo-check.py,plot-undo-checked.py}`
and `us{1,2}-proof.json`.
