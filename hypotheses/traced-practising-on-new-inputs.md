# Can a solved problem teach the learner what to practise next?

## Before generating new versions of old programs, 2026-12-25 Pacific

**Re-run a verified solution on a different request's
inputs.** This gives another exact problem for the same
program. The new outputs come from execution. A donor
can be a request the solver has never solved. The
learner need not guess what that request was asking.
Unlike [moving both ends of a path](traced-learning-from-discarded-work.md#changing-the-starting-point-as-well-as-the-goal),
the computation to learn stays the same. Every variant
uses the same amount of supervision on each action.

[DreamCoder](https://arxiv.org/abs/2006.08381) trains the
search model on imagined and replayed problems. Here the
interesting decision is which of many possible variants
could improve the learner on *other* questions. Try a
first-order estimate of progress, related to
[learning example weights from gradients](https://proceedings.mlr.press/v80/ren18a.html).
Also test where two predictors disagree about how hard
the new problem is, inspired by
[reducible holdout loss](https://proceedings.mlr.press/v162/mindermann22a.html).
There is no separate clean validation oracle here.

* Use only the verified corrected student's **mining**
  data, programs and learned vocabulary. For each real
  training problem, pair its program with shown inputs
  from unrelated sources having the same arity and outer
  types. Randomly try up to 40 panels and keep at most
  eight valid, nonconstant panels that do not just copy
  an input. Check the original execution. Record undefined
  or unsupported results. Use no held-out outputs or
  grades to choose among alternatives. Include sampling
  the original shown pairs with replacement. Never use
  tune, dev, the locked test or world evaluation tasks
  for training.
* Split the mining groups by generating program. Build
  a cheap regularized action predictor on each half,
  using the common vocabulary, feature scales and
  action identities. For a new panel, compute the
  gradient of its action loss under the predictor for
  the originating half. Compare it to the gradient
  on *real* problems from the other half under this
  same predictor. The normalized inner product estimates
  agreement on a small update. The donor inputs may
  belong to either training half. The shared upstream
  search and representation make this a teaching
  heuristic only. Confirm the meaning of the score
  with an explicit small step on the real loss.
* Choose a panel per original training program. Compare
  most and least aligned, random valid panel, easiest
  and hardest under the predictor, highest loss gap
  to the other predictor, closest to the original
  question and original-pair bootstrap. Use the
  original if no variant is available. Try a shuffled
  pairing of selected panels and labels. Predict an
  advantage for alignment over sheer difficulty.
* Fit the same convex prices and neural policy as
  in [learning from discarded work](traced-learning-from-discarded-work.md).
  Substitute 25% or 50% of supervision while holding
  the targets, steps, learning rate schedule and
  marginal prior fixed. Compare action loss on the
  previous correct paths on tune. Test the best mix
  by mean relative loss overall and on 4+ among
  aligned runs, and the best alternative on each
  architecture, with matched controls. Keep the
  original student, verified-only and shuffled
  controls. Test actual solves at 10k and 50k,
  delayed evaluation, cached calls and 10% joins.
* Require a point gained overall with positive change
  on 4+ at one cap and at most half a point lost at
  the other, or 15% CPU and elapsed savings with
  no solve loss. For a winner confirm across seeds,
  include the full cost of generation and fitting,
  refit on excluded training source groups, and
  extend the cheaper comparison by 25%, 50%, 100%,
  then double further until covering both clocks.
  Credit choosing what to practise only if the gain
  survives random inputs and reversing the criterion.
  Require a positive paired interval by source at
  covered cost before any new dev registration.

See `checkpoints/learning-value-20261221/` in the main
checkout for scripts and evidence.

## Learners that disagree select useful practice, 2026-12-25 Pacific

**The loss gap selects better examples for action prediction
than maximizing surprise.** The halfway neural blend trained
on 50% gap-selected views lowers loss by 4.63% overall and
3.92% at 4+ relative to the original linear predictor.
Actual solve rates are still open.

| How the new inputs are chosen | Linear, 25% | Linear 4+ | Neural, 50% | Neural 4+ |
|---|---:|---:|---:|---:|
| Original, no substitution | same | same | −1.64% | +0.82% |
| Sample shown pairs with replacement | +0.24% | +0.16% | −2.17% | −0.35% |
| Random transfer | +0.72% | +0.02% | −3.36% | −2.85% |
| Aligned update | +0.22% | +0.10% | −3.71% | −2.72% |
| Least aligned | +0.93% | +0.69% | −2.80% | −1.70% |
| Easiest | +0.41% | +1.31% | −2.99% | −1.43% |
| Hardest | +0.88% | −0.36% | −3.39% | −2.81% |
| Largest loss gap | −0.09% | −0.98% | −4.63% | −3.92% |

Changes in per-action negative log likelihood on solutions
already found on tune. The evaluation uses rounded and
clipped costs. Lower is better. For the neural policy,
the strongest result for the hardest problems alone uses
25% substitution, with −3.75% overall and −3.34% at 4+.
The best result from inputs close to the original is
−2.23% and −0.77% at 25%. Shuffling the correspondence
between the selected questions and programs raises loss
by 2.86% and 3.35% for the 50% neural gap condition.

* Split the original action labels by generating source
  between the two ridge learners. They share a vocabulary
  and feature scaling. The loss
  gap is the average cost of predicting the program's
  operations for the learner from its own half minus
  the cost for the learner from the other half. Among
  possible inputs for the same program, favor those
  where the other learner has the larger advantage.
  This choice differs from random for 85.85% of the
  original labels.
* For the gradient comparison use the cosine between
  the proposed update of the first learner and the
  direction reducing its loss on the other half. Central
  differences agree to within 0.000001 absolute RMS error.
  A step of norm 0.01 decreases opposite-half training
  loss by 0.0632% for aligned views, 0.0142% for
  anti-aligned and 0.0519% for random. This uses the
  comparison data to choose views. It is a check on the
  mechanism, not an independent result.
* Native replay reproduced the original output for
  99.32% of the labels. The whole-program probe has
  a shorter fuel limit than grading. No new transfer
  is attempted after a failed replay. 98.81% of labels
  acquired new inputs, 98.18% had a choice, and 14.10%
  of the accepted inputs came from requests without a
  verified training label. The prototype used 15.70
  CPU seconds to generate all choices and 1.31 CPU
  seconds to score them. Timings are provisional, with
  training on separate cores for another comparison.

For the solve screen select 25% for linear and 50%
for neural, with the decisions above, original-pair
bootstrap and shuffled controls. Test reversing the
loss gap for a gain from the gap selector before
attributing it to that choice.

See `launch/{dream_inputs.py,dreamselect.py,regenerate-dn.sh,regenerate-dnt.sh}`,
`dn-raw.npz`, `dn-selection.json` and `dn-proxy.json`.
