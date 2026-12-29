# Do corrections teach the learner to discover better programs?

## Before separating data collection from the final update

When earlier labels change the search, the program traces
used to train the final policy also change. A teacher can
help twice. It can teach a good program directly, and it
can make later practice more productive. This distinction
is motivated by [learning under changing data distributions](https://proceedings.mlr.press/v15/ross11a.html)
and [alternating search and imitation](https://arxiv.org/abs/1705.08439).
Here a first answer always comes from the learner itself.

[Correcting mistakes during practice](traced-learning-from-corrections.md#one-pass-corrections-on-excluded-sources)
helped longer problems but cost extra time. [Filtering
an unchanged set of submissions](traced-selective-verification.md#trajectories-alone-nearly-tie-the-filtered-learner)
gave a small and uncertain change with a different learner.
Can we locate the benefit of corrections **in the original
online learner**?

* Use the archived 50k two-way practice streams on each
  training complement and order. Requests and order are held
  constant within a comparison. During practice the learner
  imitated all submissions, kept only verified first answers,
  or sought corrections using counterexamples. Extract the
  **first** answers in each case. Replay their actions in the
  library available at the time. Inline any references to
  active definitions before changing how the final learner
  uses a path. Do not feed a different history back into the
  recorded practice. Check the original audit records and
  model arrays, program identities, stage definitions and
  order. Also compare initial answers later in practice.
* For every history fit the original one-pass estimator
  from either all first answers or verified first answers.
  Also reproduce the original learner from the corrected
  targets. The alternate estimates use only training
  traces, including training grades where specified.
  Use 50k search on excluded sources, learned backward
  steps, the same initial prices and both cost-saving
  scheduler options. Check every usual deployment against
  the archive and regrade all new answers independently.
* Decompose the change from filtering to correcting.
  First change the practice history while fitting both
  students on verified **first answers**. Then keep that
  history and allow the final estimator to learn the
  corrected programs too. The sum of the changes must
  reproduce the original difference. Similarly separate
  collection and final supervision for simple filtering.
  Report the complementary contrasts and 95% intervals
  paired by source over orders. This is an accounting
  of one route between learners, not a unique assignment
  of credit in the presence of interactions. No claims
  about the cost of learning from recompiled traces.
* Predict the larger 4+ effect of correction comes from
  including the corrected programs at the final update.
  Require a positive paired lower bound on that contrast
  and a larger point estimate than the discovery change.
  To motivate using strong feedback for discovery alone,
  require a positive paired lower bound for discovery and
  a gain of at least 0.4 points overall or 1 point at 4+
  without a loss on the other measure. No tune, dev or
  test. Evidence under `checkpoints/learning-value-20261221/`,
  using `ro` histories and prefix `d28s`.
  2026-12-28 Pacific.
