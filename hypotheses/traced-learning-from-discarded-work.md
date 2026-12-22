# Can a failed search teach the solver new problems?

## Before collecting intermediate programs, 2026-12-21 Pacific

A search may not answer the assigned question, yet solve
many other questions on the same inputs. Retain some
of these questions as examples for the next policy. The
interesting test is transfer back to problems someone
else posed. Does the learner benefit from the work that
would have been thrown away?

Earlier [hindsight and composition tests](traced-fragment-search.md#can-the-search-make-more-varied-training-goals-from-its-solutions)
reused successful programs and their parts. They missed
their promotion criteria. This experiment samples across
the retained chart, including dead ends and searches
that found no program. The actual program is known, so
the new learning problems need no outside labels. This
combines the relabeling idea in [hindsight experience
replay](https://arxiv.org/abs/1707.01495), the program
setting of [CodeIt](https://proceedings.mlr.press/v235/butt24a.html)
and execution during [bottom-up search](https://arxiv.org/abs/2203.10452).
One risk is teaching the model its own habits. Keep
a control that preserves the distribution of words while
removing the link to what they computed.

* Use the corrected student's vocabulary, 10% reverse
  reserve and delayed search. Start at 10k attempts
  on mining tasks only. Collect a deterministic reservoir
  sample of distinct, nonconstant, computed columns before
  reverse search. Use only values already evaluated on
  every shown input. No extra VM calls for generation.
  Up to 64 per request, with smaller subsamples of 4
  and 16 as cost controls. Log omissions, verify replay
  on a deterministic sample and compare original answers,
  attempts and execution counts. Reuse an existing mining
  pass if the student and vocabulary match. For a separate
  pass charge it in full.
* Compare verified demonstrations only to adding the
  intermediate examples. Keep the original feature encoder,
  prior and vocabulary. Try a log-linear model with real
  examples defining normalization and initial prices.
  Normalize auxiliary word mass to 25% or 100% of the
  original. Match total word mass, regularization and
  optimizer. Include examples from only failed requests
  or only successful ones. Compare equal weights with
  priority for examples where the original model has high
  word loss, capped at the top decile. Also compare to
  adding the same programs with targets permuted across
  synthetic examples. Here targets for training are word
  counts, separate from the example outputs.
* To test whether capacity limits the benefit of the
  extra data, allow a small nonlinear network with one or
  two hidden layers, width 128 or 256, predicting a
  correction to the marginal prices. Keep a matched
  real-only control with the same steps, supervised word
  budget per update, learning rate schedule and architecture.
  Try initialization on synthetic examples then adaptation
  to the real archive, or mixing during training. Avoid
  validation stopping. Use training seed zero first. For
  a result that depends on seed noise, repeat promising
  comparisons with independent seeds and check a same-seed
  repeat. Preserve weights, features and provenance.
* On tune measure per-word loss on correct paths found
  by the original model, but decide by actual solve rate
  at 10k and 50k, including 4+ steps. Run deployment with
  fresh processes and warm binaries. Include the
  unchanged student, matched architecture and shuffled
  associations. Give cheaper baselines 25%, 50% or 100%
  more work as needed for job CPU and elapsed coverage.
  Recheck close comparisons in rotated order. Advance for
  at least one point gained at a covered cap with a
  positive 4+ change and at most half a point lost at the
  other cap, or 15% savings on both clocks at equal or
  better scores. Require a gain over shuffling to credit
  relabeling. Compare the full learning cost separately.
* For a promoted method, regenerate and retrain on folds
  excluding each scoring group. Require positive paired
  intervals on those groups before registering any dev
  comparison. Use original source groups throughout.
  Keep tune, dev and test out of all training. No locked
  test. Evidence under `checkpoints/learning-value-20261221/`
  in the main checkout.

## How much is left behind?

On the mining groups, the instrumented search at 10k
attempts reproduces the original programs, actions,
charges and grades on 100% of requests. It reaches
78.62% in sample. Distinct, varying, fully executed
intermediate results are available for 72.38% of
requests. There were no serialization omissions or
truncations. Even after sampling at most 64 examples per
request, the candidate programs contain 36.55 times the
word mass of the real archive. Of the alternatives,
38.08% come from unsuccessful searches and 22.12% from
searches that returned no answer. Independent stack
replay on a 2% random sample reproduces 100% of the
sampled outputs. The feature preparation also reproduced
the real policy's normalization and vocabulary. It ran
on separate cores while a dev archive audit ran and is
not a timing comparison.

See `launch/{harvest-src/,harvest.py,relabeled.py,learn-discarded.sh,hvprep.py,harvest-training.sh}`,
`hv-{base,collect}.json`, `audit-hv.json`, `hv-prep.npz`
and `hv-prep.log`.

## Linear diagnostics

Compare rounded prices converted back to probabilities,
on correct 50k tune solutions with at least one action
other than an input copy. The real-only refit on CUDA
agrees on loss to two decimal places with the original.
With auxiliary mass a quarter of real mass before common
rescaling, word loss changes by −0.56%, −0.81% and −0.85%
in order of increasing reservoir size. At full reservoir
size, examples solely from unsuccessful searches give
−0.44%, successes only −0.97% and permuted associations
+4.56%. Prioritizing high loss gives −0.42% overall,
−0.71% on longer programs. Equal mass from the two sources
hurts on longer programs by 1.17%. The model appears to
learn something from the discarded examples. The relevant
test is still how many new problems it can solve.

See `launch/{hvlib,hvlinear,hvdiag}.py`, `launch/learn-hl.sh`,
`hl-fit.json`, `hl-*.npz` and `hl-proxy.json`.

### Holding optimization fixed in the nonlinear comparison

Use the exact same real archive, operation prior and feature
scales in every fit. Train on batches of 128 word occurrences
sampled with replacement for 400 updates. Use AdamW, peak
learning rate 0.003, 10% warmup, cosine decay to one tenth,
weight decay 0.1 and dropout 0.2 after each SiLU activation.
Compare one hidden layer of width 128 to two of width 256.
Mix 25% or 50% auxiliary occurrences per batch, or spend
the first half of the steps on auxiliary examples and
the rest on real ones. Match the entire training schedule
including optimizer state through the transition. Compare
with a real-only schedule and permuted auxiliary associations.
Use the same precomputed reservoir. Start at seed zero and
repeat the real and mixed fits for a reproducibility check.

Also try halfway interpolation of the resulting logits with
the original linear predictions. Use the loss on frozen
ordinary tune paths to choose which nonlinear models to run
first. At minimum take the best per-word model, the best
on longer paths and their matched controls. Run a mixed
and a sequential fit even if there is no loss gain. Use
the solve-rate decision above. For the linear family,
test the smaller auxiliary weight across the reservoir
sizes and origins, plus uncertainty weighting, shuffled
controls, one full-weight mixture and the real-only refit.
