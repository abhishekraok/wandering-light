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
