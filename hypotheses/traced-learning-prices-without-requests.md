# Can learning how a machine works set its own search prices?

## Before reconstructing operations, 2026-12-25 Pacific

[Exploration](traced-learning-without-requests.md) teaches useful
inverse programs using only the machine. Hand-set prices still have
a strong advantage in forward search. Try a simple source of goals
that will be available on a new machine. Hide one operation and
train the solver to replicate it using the others. Reward operations
whose removal would lengthen solutions to many different problems.
This uses the component reuse idea in [DreamCoder](https://arxiv.org/abs/2006.08381)
with problems constructed from the actions themselves.

* Use the small-value pool from the exploration study, equal prices,
  fixed reads, and distinct teaching and validation operands. Remove
  aliases matching the target on the teaching values. Synthesize
  expressions for each nonconstant operation with up to 50k attempts
  and 16 fits, replaying them on separate arguments. Require at least
  four different outputs in both pools. Keep one vote per distinct
  target behavior.
* Compare credit for being present in every shortest verified fit
  with fractional presence in such fits. This measures alternatives
  found, so a missing alternative may be an artifact of the search.
  Ignore reads in lengths and repeated calls in votes. Give actions
  mass one plus their evidence relative to the average, cap at
  eight and normalize. Compare with uniform prices, valid-call
  frequency, containment in other expanded definitions, inverse
  definition length, shuffling within signatures, and manual prices.
  Give every method the same operations and ordinary read cost.
* First predict a gain on new synthetic goals at 10k. Withhold
  related definitions from the votes using their input signature
  and quotation structure. Use a fresh exploration seed and omit
  argument tuples from the training trials. Report coverage and
  outcome on fresh arguments. Require a gain over uniform, valid-call
  frequency and shuffled credit here before proceeding to real
  tasks. Check sensitivity to operation order or other exploration
  seeds if a conclusion depends on a small gap.
* For a survivor use the same self-taught inverse rules for every
  price model, 10k and 50k on traced tune, then excluded groups.
  Require a point over uniform and within one point of manual
  at one budget, with 4+ also improving, or halve the remaining
  deployment cost gap with no accuracy loss. Credit a learning gain
  only for beating the cheaper controls at covered CPU and elapsed.
  Price all discovery and report amortization separately. No
  training on shown dev or tune tasks. No locked test.

Evidence in `checkpoints/learning-value-20261221/` in the main checkout.

## The synthetic objective chose the wrong prices, 2026-12-25 Pacific

**Stop this route to setting prices.** Reconstruction on separate
operands reached 54.62% during training for 20.8 CPU seconds.
Crediting operations that occur in every shortest solution led
on fresh synthetic goals. That ranking reversed on traced tune.
The synthetic column gives equal weight to the exploration seeds.
All traced columns use the same small-value inverse learner.

| Price source | Synthetic | Tune 10k | Tune 50k | 4+ at 50k |
|---|---:|---:|---:|---:|
| Equal | 43.94% | 56.70% | 62.89% | 49.56% |
| Hand-set | 33.86% | 61.51% | 67.01% | 49.56% |
| Fractional presence | 45.73% | 53.61% | 59.11% | 44.25% |
| Present in every shortest fit | **46.62%** | 53.26% | 57.04% | 43.36% |
| Valid calls | 43.05% | 56.01% | 61.17% | 46.90% |
| Contained in definitions | 45.56% | 58.76% | 65.29% | 49.56% |
| Inverse definition length | 45.75% | 57.73% | 64.26% | 49.56% |
| Shuffled within signature | 41.80% | 53.95% | 61.17% | 47.79% |

Complete agreement among short solutions improved on equal pricing
on average, with sensitivity to the exploration seed. This measure
can overvalue an operation when the search missed an alternative.
Even the best static definition statistic missed the transfer
criterion. At 50k it used 21.38% less job CPU and 18.25% less
elapsed time than equal prices. Hand-set prices saved 44.91%
and 37.05% respectively. No amortization claim, excluded-group
run or dev selection. Use real requests to learn demand for calls.
The separate [inverse experiment](traced-learning-without-requests.md)
shows that the machine itself can teach a transformation.

See `launch/{selfprice.py,reconstruct-op.sh,reconstruct-op-extend.sh,prior-traced-oq.sh,opproof.py}`,
`op/train.json`, `op/paths.jsonl`, `op/cross-*.json`, `op/*.npz`
and `oq{10,50}-proof.json`.
