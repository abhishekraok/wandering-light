# Can a synthesizer invent its own backward search procedures?

## Before generating reverse problems, 2026-12-21 Pacific

[Two-step cycles](learning-to-undo-search.md) reveal inverse
pairs but only when the needed reverse function already exists
and gets tried on an informative value. Instead, ask **the same
solver** to synthesize the missing computation. Each time the
solver evaluates a function it has observations in both
directions. For example, after seeing a function return a
value given two arguments, pose a new question with the result
and second argument shown and the first argument as target.
Repeat with the operands exchanged. Check a proposal on fresh
arguments. Use surviving procedures to ask for missing pieces
of solutions to future requests. This is a learned version of
[witness functions](https://www.microsoft.com/en-us/research/project/prose-framework/tutorial/)
for [bidirectional synthesis](https://arxiv.org/abs/2110.11536).

* Use the vocabulary of the corrected student. Sample
  argument values from shown inputs and outputs on mining
  groups, recombining them by type to reduce correlations,
  and run the black-box functions. Partition generated calls
  into discovery and validation. Require both the result
  and the missing argument to vary. Exclude trivial identity
  inverses and constant answers. Give ordinary forward search
  1k then 10k attempts on the synthetic problems, with fixed
  prices or the current model. Also check the diagonal
  call where both operands are the same. Keep the shortest
  useful rule per role. Compare what a single operation
  can recover to a synthesized expression.
* Keep proposals that recover the missing argument on at
  least 80% of fresh calls, with a strict 100% variant.
  Report coverage and reliability. The denominator for
  reliability includes failed inverse evaluations on valid
  forward results. Include validation from different source
  groups or additional unseen values before claiming
  generalization. The result is an empirical proposal,
  never a proof. Require exact forward checking in the VM
  on every shown example before emitting any solution.
* Apply frozen rules on traced tune with the same corrected
  policy, delayed search, lifts and 10% reverse allowance
  at 10k and 50k. Debit every inverse query and forward
  verification to the same budget. Use ordinary operations
  and compositions separately, a control with type-compatible
  reassignment of partners, the original observed-cycle
  procedure, forward only and the original handwritten
  procedure. Include a hybrid sharing the reserve equally.
  Do not expose the synthesized calls to ordinary forward
  enumeration. Compare job time, CPU and training cost,
  not just attempts. For an expensive winner give
  comparison methods 25%, 50%, 100% more work to cover
  both clocks. Recheck close timing differences.
* Expect composition to recover useful procedures missed
  by the cycles, especially operations which create structure.
  Advance if the learned procedure beats the observed
  cycles by a point at a matched budget with no 4+ loss,
  or comes within half a point of handwritten search
  overall and on longer problems at no more than 10%
  extra job CPU. Confirm on held-out training groups,
  relearning from scratch with their corresponding policy.
  To credit a gain to synthesis require beating the
  single-operation variant on unseen groups. Compare
  against the original handwritten solver separately and
  require positive paired intervals at covered cost
  before claiming a stronger system.

Artifacts under `checkpoints/learning-value-20261221/`.
Everything trained or generated here uses the mining groups
only. No tuning on dev or use of the locked test.
