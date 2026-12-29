# Can counts from search also make the policy cheaper to fit?

## Before using the curvature at the starting policy

The [stream update](../experiments/traced_fragments/stream.py)
gives every action a common curvature bound. It
has to accommodate a classifier that's torn between
two alternatives, even if this action has only
ever been rare. The solver has already counted how
often it used each action. Can this information
also control the size of each update? Try to recover
the same policy with fewer passes over experience.

Keep the [verified learner](../experiments/traced_fragments/policy.py),
including its multinomial objective and fixed bias.
Let X be its standardized task features, n the
number of action labels per task, p the smoothed
action frequencies and λ the existing penalty. At
zero weights the Hessian is exactly

    λI + (Xᵀ diag(n) X) ⊗ (diag(p) − ppᵀ).

Diagonalize only the feature factor. In the resulting
basis, for each eigenvalue s, invert the diagonal
λ + s p and account for the rank-one term. Use
the resulting preconditioner for the entire fit.
This is related to [Kronecker-factored curvature](https://proceedings.mlr.press/v37/martens15.html).
It differs from [using counts for a Gaussian
prediction](traced-action-density.md) because the
target of optimization is unchanged.

* Before timing, reconstruct the label matrices for
  each `d28z` training complement, 100k practice with
  the verified 20% exit. Check vocabulary, prior and
  standardization against the archived fit. Preserve
  everything else including the learned functions.
  No new search or feedback. Score the price paid
  for each action on the requests excluded from
  that fit with no grades or solutions exposed.
* Compare preconditioned nonlinear conjugate
  gradients (Polak–Ribière+, restart on ascent) with
  the initial Hessian, with action counts permuted,
  with uniform probabilities, with the stream
  bound and with the identity. Keep the same line
  search using directional curvature then halving
  until sufficient descent. Compare the original
  accelerated stream update too. Report passes
  evaluating logits and gradients separately from
  additional step-size checks that reuse logits.
  Include an ablation omitting the rank-one term.
* Compare after 10, 20, 40 and 80 updates with the
  existing PyTorch fit. Also estimate distance from
  convergence with the regularized gradient bound
  ‖g‖²/(2λ) on loss above optimum. Compare to a
  longer fit with a bound below 10⁻⁷ per label.
  Check gradients by finite differences and inverse
  curvature against a direct calculation on a small
  input. Verify the integer price calculation against
  the deployment policy.
* Expect at least 99.90% agreement with converged
  integer prices at 40 updates and at most half
  the mismatches of both the original stream update
  and shuffled counts. Require this on the pooled
  folds with the same direction on each. For any
  such update take the first qualifying limit at
  or below 40 into fresh timing. Prefer the simpler
  diagonal version if it meets the same criteria
  at the same or smaller limit. Include the stream
  alternative if it achieves 99.90% by 40. Compare
  fitting in isolation as well as cold process cost
  and the entire paid job before claiming savings.
  Score solves separately from price agreement.
  No tune, dev or test. Prefix `d28au` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
