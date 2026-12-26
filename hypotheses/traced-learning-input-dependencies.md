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
