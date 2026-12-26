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
