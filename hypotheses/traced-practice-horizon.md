# When has the solver practised enough?

## Before freezing the early learners, 2026-12-25 Pacific

**Try stopping early.** [Selecting half the questions](traced-choosing-questions.md)
spends time estimating which ones would help. A learner might
simply take the first part of a stream, stop updating and spend
the balance on deeper search. This makes no assumption about
the inputs or how to compare them. The answer could depend on
[how many future problems share a training bill](https://proceedings.mlr.press/v235/sardana24a.html).

* Rebuild the [bounded learner](traced-stream-statistics.md)
  from its own logged submissions at the original update
  boundaries. Start from equal prices. Consider ungraded
  forward practice, ungraded two-way practice and
  [forward practice with corrections](traced-learning-from-corrections.md).
  Use the same training streams as before, 50k attempts,
  shuffled orders 0, 1, 2. Use only submitted paths for
  ungraded learners, and only accepted solutions in the
  corrected one. Check each snapshot against the next
  update's digest, vocabulary and extra definitions, and
  reproduce the final model numerically. Plot position by
  the average share of the training stream already seen.
* Evaluate snapshots on all of tune. Use the same one-call
  learned backward rules, delayed execution, caching, 10%
  joins and lifts. Compare 10k and 50k, including no
  practice and full practice. Begin with every boundary on
  order 0. Repeat the last two partial prefixes and the
  final estimate on the other orders. Report the share
  of the gain over no practice preserved, including 4+
  accuracy. Predict the last partial prefix retains
  at least 80% of the solve gain at 50k and the previous
  one at least 50%, even without grades. Separate the
  costs of replay from estimates of what an actual short
  practice session would cost.
* If a partial prefix retains 80% of the gain with a
  loss under two points at both budgets, measure the cost
  from scratch with that stopping rule. Contrast to the
  ordinary full stream, to keeping the corresponding
  fraction from every batch at random, and to active
  selection at a comparable share. Include an implementation
  that consumes only visible examples when learning from
  submissions. Any diagnostic replay of ungraded training
  happens separately. No held-out grades enter that learner.
  Keep evaluation grading in every deployment budget.
* Include complete training and inverse discovery in the
  job. At 50k, then 10k for the complete practice reference,
  reinvest in the cheaper method by increasing deployment
  attempts by 25%, 50%, 100% and doubling again until the
  reference is covered on both CPU and elapsed clocks.
  Report last affordable and first covering caps. The
  screen to continue requires a positive lower paired
  95% bound on solve gain, better 4+ accuracy and both
  bills no higher. To credit selection it needs to improve
  on stopping early. Require replication on excluded source
  groups with independent fits before proposing a dev test.
  Do not train on tune or dev. No locked test.

See `checkpoints/learning-value-20261221/` in the main
checkout for the private pilot and its inputs.

## Reconstructing practice, 2026-12-25 Pacific

All stored training digests, numerical state sizes, extra
definitions and word lists reproduce at every boundary for
each training recipe and order. The final estimates match
the original arrays exactly. The reconstruction used shown
features and the paths accepted by each configured rule.
It checked order and group membership, payload and stream
digests and the original independent audits. It used
separate cores during other work. Rebuilding a snapshot
from a log does not measure the cost of earning its labels.

See `launch/prefixes.py`, `px-prefixes.json`,
`px-prep.{time,log}` and `px?-{b,f,r}*.npz`. Letters b, f
and r distinguish ungraded two-way, ungraded forward and
corrected forward practice, respectively.
