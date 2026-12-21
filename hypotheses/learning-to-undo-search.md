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
