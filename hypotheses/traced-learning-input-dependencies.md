# Which inputs does a new computation need?

## Before predicting variable use, 2026-12-25 Pacific

A program can waste time by looking at the wrong thing.
The [tree grammar](traced-expression-grammar.md) charged
each compatible input equally. [Search](../experiments/traced_fragments/search.cpp)
normally pays three units to read any argument. Learn which
variables to favor by observing what previous solutions
actually read. The target is a property of a program found
by search, as in [DeepCoder](https://arxiv.org/abs/1611.01989).
Use a shared predictor on each variable, so the policy
transfers across arities and input orderings. Neither names
nor positions should be necessary.

* On verified mining solutions from the corrected teacher's
  archive, label every argument by whether it appeared in
  the final expression. Restrict to multiple inputs. Use
  the existing descriptions and comparisons of that single
  argument and the desired output over the examples, plus
  differences from the rest of the arguments. Also measure
  whether changing the argument coincides with changing the
  answer across pairs. Fit regularized binary logistic
  regression. Compare to just argument type, just input
  variation, and constant use probability. Weight questions
  equally. Keep results invariant to permuting inputs.
* Diagnose by excluding generating programs in each fit.
  Measure held-out binary log loss and whether used inputs
  outrank unused ones on the same request. Search found
  these labels before the split. This only tests whether
  a small predictor can represent them. Proceed to live
  tune if the full model improves log loss by 5% over a
  constant and gets 65% pair accuracy with ties worth half.
  Include any simpler model meeting both.
* In live search keep all inputs available, retaining the
  first direct matching read. For each input whose predicted
  probability of use is p, try adding rounded −2 log p to
  the read price, and twice that rate. Cap at 12 extra
  units. Try a relative penalty that leaves the preferred
  variable at its usual price, and a centered change that
  can also make a read cheaper, clipped at one. Contrast
  with a constant probability, shuffling within each
  request, no adjustment and the unchanged solver. Give
  every single-input problem the original price. Preserve
  the binding in emitted code, including references to the
  original stack position. Test all solutions independently.
* Use the corrected learner, lifted vocabulary, delayed
  execution, cached calls and 10% handwritten joins at
  10k and 50k on tune. Require 10% lower total search CPU
  and elapsed at equal or higher solve rate, or a point
  gained with positive 4+ at one cap and at most half a
  point lost at the other. Require superiority to shuffling
  and constant probability to credit the learned dependence.
  If promising, reharvest and refit inside each excluded
  training fold. Include reading the archive, fitting,
  feature time and the full solver job. Increase attempts
  by 25%, 50%, 100%, then double to first cover both clocks
  for the cheaper side. Require a positive grouped 95%
  lower bound and a gain at 4+ at that comparison before
  any dev proposal. Keep the locked test closed.

Private evidence under `checkpoints/learning-value-20261221/`
in the main checkout.

## Variable use is predictable on the saved archive

The shared model reduces binary log loss by 23.75%
relative to constant probability. On questions where
the verified program reads only some variables, it ranks
a read above an unused variable 82.46% of the time,
compared with 61.43% for type alone, 55.47% for variation
alone and 50.00% for constant probability. The type and
variation predictors cut loss by 1.94% and 0.18%.
The mean share of arguments used on multi-input tasks
is 69.07%. Only 62.25% of such programs supply a mixed
comparison. Evaluate solves on the complete tune split.

Each fit excluded its scored source groups. The labels
came from the original teacher, which had access to
the full archive. The input reversal check preserved
the features under the same reversal. Proceed with the
full predictor. Include type as a simple diagnostic
control. See `launch/variable_fit.py`, `vi-use.json`
and `vi-use.log`.

## Can a useful input also be recognized halfway through search?

**Before the transfer check, 2026-12-25 Pacific.** A stored
intermediate result is a possible input to the rest of
the program. If the learner has observed that an input with
a certain relation to the requested output tends to be read,
can it recognize an intermediate result with that relation?
This could give a value estimate even before any direct
credit on intermediate results. The
[earlier partial value model](traced-fragment-search.md#cheap-search-partial-values-and-a-check-on-candidate-selection)
was trained on comparisons between intermediate results.
[Contrastive goal-conditioned learning](https://arxiv.org/abs/2206.07568)
also relates states to future outcomes. We ask for
transfer from a different supervision signal.

* Use [the saved reservoir](traced-learning-from-discarded-work.md)
  of 10k searches on the mining requests. Replay each
  verified expression. For each computed, varying, proper
  subexpression, choose up to four stored alternatives
  matching type and nearest in price. Exclude actual
  answer columns and input reads. Compare direct operands
  of the final call separately from deeper computations.
  Require agreement on replay of the observed answer.
  Treat membership in the returned expression as useful,
  without assuming every other expression is useless.
* Fit the input predictor outside the scored generating
  groups using only reads of **original** variables.
  Apply to a virtual question offering the two computed
  columns as inputs. Their shared centering cancels when
  comparing logits. Use the same type and input variation
  controls. For a low-cost diagnostic also compare how
  often equal operand values coincide with equal target
  values. A deterministic unary continuation cannot restore
  a lost distinction. Multiple inputs might do so.
* Check how much can be learned directly by fitting
  logistic regression to differences of exactly these
  features on other sources. Keep the original split.
  Measure averaged accuracy per request, ties worth
  half, then aggregate over requests. Require at least
  60% and a lower source-group 95% bound above chance
  on the proper subexpressions before considering a
  cheaper approximation for live search. To credit
  reuse require the transferred predictor to do better
  than the simple controls. This diagnostic uses the
  recorded policy's full-data history in all folds.
  Actual solver confirmation would require fresh
  policies and a clocked comparison.

## An input predictor recognizes useful work midway through a solution

![Comparing equally priced intermediate results](../reports/learning-value-20261221/recognizing-progress.png)

**On same-price pairs the input model chose the useful
intermediate result 73.80% of the time.** It only saw
labels about reading original inputs. A model trained
directly on other programs' intermediate results reached
78.59%. This tests recognition of a value used in the
particular expression that solved the problem. A lower
scoring alternative could also occur in a valid answer.

| Paired choice | Preserves distinctions | Lower price | Input use | Direct training |
|---|---:|---:|---:|---:|
| Nearest in price | 60.13% | 64.06% | 72.07% | 77.18% |
| Direct operand of the answer | 60.99% | 60.28% | 73.93% | 78.96% |
| Deeper operand | 55.94% | 86.70% | 63.22% | 66.36% |
| Same price | 62.62% | 50.00% | 73.80% | 78.59% |

Ties earn half credit. Comparisons are type matched.
An estimated reduction in the number of colliding
pairs is useful. So is the original price, especially
below the root where the observed answer tends to have
much cheaper subprograms than a random alternative.
A simple model using only input variation reached
52.67% on the first row. The 95% interval for transfer
is [69.74%, 74.35%] overall and [70.68%, 76.81%] for
equal price. Eligible comparisons exist for 52.04% of
verified training solutions. All checked answers and the
sampled alternatives agreed on replay. The archived search
policy had seen the whole mining split. This is a screen
before live work. See `launch/{value_transfer.py,cutdata.py,variable_fit.py}`,
`hv-collect.rows.jsonl`, `vr1-value.json` `vr1-value.log` and `launch/plot-recognizing-progress.py`.

### Before using a cheaper value estimate

Computing full input features for every intermediate
would be expensive. Compile a linear model on cheap
binary features into a table. Index by result and target
kind, equality, equality after taking a first item if
present, nesting, sign, near-zero magnitude, and comparison
of magnitudes including closeness within one or a factor
of two. Use absolute value or list length as magnitude.
Average over shown pairs, optionally augment with one bit
indicating a collision of outputs under the candidate
value. Fit on original input-variable labels or on paired
intermediate results, excluding the scored source groups.
Also test just the first example as chosen by delayed
search. Advance encodings getting 60% with positive
lower bound vs chance. Keep the earlier controls.

* Use a solver with the corrected student and 10%
  ordinary joins, lifted calls, lazy evaluation and
  caching on tune. If the first-example model passes,
  postpone the delayed proposal according to the price
  of its first result. For full columns change the
  expansion price only after materializing a novel
  nonconstant computation. Keep input copies and
  direct checks unchanged. Add one or three units per
  standard deviation below the training score center,
  rounded and capped at six units. Carry this penalty
  into the parents. Compare with reversing the direction,
  adding a constant, and a disabled check.
* Match the first and full signature implementations
  against Python on synthetic cases. Verify answers
  through independent replay. Use the existing 10k
  and 50k solve and price criteria. Require improvement
  over simpler alternatives to credit the learned
  ranking. Include replay and fitting in any positive
  claim, and check the transferred estimator separately
  from fitting to intermediate values. No dev on the
  basis of this diagnostic.

## Full columns retain most of the signal

The compact model using original input labels ranked the
useful partial result first 66.61% of the time [64.21%,
68.98%]. Learning directly from other intermediate results
reached 70.32% [68.04%, 72.58%]. On equal-priced pairs
these reached 68.37% and 71.87%. Restricting the model
to the first example cut the overall rates to 57.71%
and 58.95%. Neither clears the 60% screen.

Advance the average over the entire column plus the
collision bit. Normalize the score by the empirical mean
and standard deviation on the original feature rows, or
both columns of the observed training comparisons for
a preference fit. No proposal is penalized before
materialization. Keep the first-example modes out of
the live comparison. See `launch/{value_table.py,vtbase.py}`,
`vc1.json`, `vc1.log` and `vc1-*.npz`.

## Strong input prediction made little difference to search

**Keep uniform reads.** The primary adjustment yields the
same solve decisions as shuffling the probabilities at 50k
and ties its overall score at 10k. The lighter price penalty
is twice the negative log predicted use, rounded. It changed
attempts by +0.95% and −0.67% respectively at 10k and 50k.
On problems both solvers answered correctly at 50k, executions
fell 3.95%, close to the 3.72% decrease with shuffling.

| Read penalty | 10k | 4+ | 50k | 4+ | Solver CPU at 10k | At 50k |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 71.48% | 59.29% | 73.88% | 64.60% | base | base |
| Learned | 71.48% | 59.29% | 74.23% | 65.49% | +14.4% | +1.0% |
| Learned, doubled | 70.45% | 57.52% | 73.88% | 65.49% | +10.2% | +4.5% |
| Relative | 71.48% | 59.29% | 74.23% | 65.49% | +14.2% | +4.1% |
| Centered | 71.48% | 59.29% | 74.23% | 65.49% | +17.1% | +3.8% |
| Shuffled | 71.48% | 59.29% | 74.23% | 65.49% | +20.1% | +3.3% |
| Reversed | 71.13% | 58.41% | 73.88% | 64.60% | +18.7% | +4.7% |
| Constant | 70.79% | 57.52% | 73.88% | 64.60% | +9.1% | +2.3% |
| Type only | 71.13% | 58.41% | 73.88% | 64.60% | +10.1% | +6.5% |

**The shuffle was weak.** It initialized the same seed
on every task, so two-argument cases get the identity.
On tune, 59.11% have multiple arguments and 42.61% overall
receive unequal rounded prices. Of those with unequal prices,
shuffling changed 33.87% of price vectors. Reversal changed
100.00%. Even against unmodified search the best gain was
only 0.34 points. None passes either screen.

All solutions regraded, and disabling the adjustment
restored all programs, attempts and joins at both caps.
Timing includes feature construction. See
`launch/{variable.py,variable-src/,price-variables-vi.sh,viswap.py}`,
`vi-position.json`, `vi{10,50}-proof.json` and
`audit-vi{10,50}.json`. No refits on excluded groups or dev.

## Comparing cheap prices inside search

**Stop this way of ranking intermediate values.** Only
the constant penalty gains a point at 50k and it loses
more than half a point at 10k. Transferring knowledge of
which inputs matter can separate useful from other
intermediate values, but the resulting priority changes
little at either budget. Solver CPU is relative to the
original at the same cap and excludes fitting.

| Penalty | 10k | CPU | 50k | CPU | 4+ at 50k |
|---|---:|---:|---:|---:|---:|
| Original | 71.48% | base | 73.88% | base | 64.60% |
| Constant 1 | 70.79% | +7.9% | 74.91% | +3.9% | 66.37% |
| From inputs, 1 | 71.48% | +7.7% | 73.88% | +1.0% | 64.60% |
| From inputs, 3 | 71.48% | +13.5% | 74.23% | +3.7% | 65.49% |
| From values, 1 | 71.48% | +6.7% | 74.23% | +0.1% | 65.49% |
| From values, 3 | 70.79% | +12.2% | 74.23% | +1.1% | 66.37% |
| From inputs, reversed 3 | 69.07% | +10.8% | 71.82% | +11.8% | 60.18% |
| From values, reversed 3 | 69.07% | +15.5% | 72.51% | +11.5% | 61.95% |

The disabled build matches every original program, grade,
attempt count and join count. Regrading agrees on 100%.
See `launch/{value-tables-vc.sh,relevance.py,relevance-src/}`,
`vc{10,50}-proof.json` and `audit-vc{10,50}.json`.
