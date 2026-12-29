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

## Counting each action makes a difference to the optimizer

![Fitting the prices with action counts](../reports/learning-value-20261221/fitting-with-counts.png)

At 40 steps using the **full initial curvature**
reproduced **99.971%** of the converged integer
prices. Shuffling the same counts gave 94.649%.
The pricing error dropped on every excluded fold.
Even so, 8.13% of requests had some price change.
By 80 steps every price matched. The existing
PyTorch fit also matched every converged price.

| Scaling, 40 updates | Changed prices | Requests touched | Loss gap bound per action |
|---|---:|---:|---:|
| Existing accelerated stream update | 40.826% | 100.00% | 0.0571 |
| Same bound, conjugate gradients | 7.853% | 100.00% | 0.00196 |
| No scaling | 0.397% | 62.40% | 0.000152 |
| Shuffled counts | 5.351% | 100.00% | 0.0128 |
| Uniform probabilities | 0.438% | 58.60% | 0.0000270 |
| Counts without rank-one term | 0.327% | 38.58% | 0.0000120 |
| Full initial curvature | 0.029% | 8.13% | 0.000000695 |

At 40 steps the line search needed no extra trials
for full curvature, the diagonal, the common bound,
shuffled counts or plain gradients. Uniform took
0.83% more trials on average. Step counts do not
price the eigendecomposition, exponentiation or
initialization. Only the full update passed the
joint criterion at 40. The data show that assigning
a typical frequency everywhere is safer than using
another action's actual frequency.

The reference ran to a gradient gap bound under
2 × 10⁻¹⁷ per action on every fold. On a small dense
input the directional derivative error was below
2 × 10⁻⁹ and the inverse error below 5 × 10⁻¹⁵.
All price audits, previous data digests and label
reconstructions passed. Offline calculation on a
separate logical CPU during list validation. See
`d28au-results.json`, `d28augrid.log`, `launch/d28augrid.py`
and `launch/d28auopt.py`. 2026-12-29 Pacific.

## Before paying for the new update

The [first comparison](#counting-each-action-makes-a-difference-to-the-optimizer)
suggests that a fit with 40 updates might preserve
the decisions. A fresh process also pays to load
a runtime. Distinguish the two sources of savings.

* Use the same frozen training complements, labels,
  price model, library and excluded sources as above.
  Compare the current PyTorch fit and the new update
  at 40 steps. Include 80 steps to test decision
  parity, the 40-step stream fit as a lighter control,
  and the unscaled conjugate gradient at 40 steps
  to attribute the effect of the scaling.
* Time the optimization alone on prepared matrices
  after warm-up. Include all optimization costs
  including forming and diagonalizing the curvature
  matrix. For each implementation compare to that
  implementation's complete fit weights. Then start
  fresh processes and include initialization, loading,
  mining the library, constructing features, fitting
  and saving. Compare CPU and monotonic elapsed
  medians over three rotated orders. Use one thread
  and identical hardware settings. Require repeated
  models and verified public baseline parity.
* For decisions, run the fitted models at 200k on
  the excluded sources. Regrade answers and check
  baseline execution and grade parity. Include changes
  to work and wrong answers. A single shared deployment
  timing per model is diagnostic. Count the archived
  100k practice cost once in each job estimate.
* Predict that 40 steps preserves solves within
  0.20 points with at least 30% less cold fit CPU
  and elapsed. Prefer it for timing complete jobs
  if it also preserves every answer. If answers
  change, prefer 80 for exact decisions with the
  same cold savings. Otherwise require at most 0.20
  points lost in solves, 0.40 on 4+ and 0.20 more
  wrong for a follow-up. For the optimization itself
  require at least 10% on both clocks to call it
  faster. Report cold savings independently. Run
  fresh complete jobs before deployment guidance.
  No tune, dev or test. Prefix `d28av`.
  2026-12-29 Pacific.

## The quicker fit preserved every submitted program

![Cost and accuracy of alternative fits](../reports/learning-value-20261221/time-to-fit-prices.png)

Using the starting policy's curvature for 40 steps
saved **58.68% CPU and 58.72% elapsed** on prepared
matrices. From a fresh process through writing the
model it saved **70.95% and 70.84%**. Each optimizer
paid for its own initialization and preconditioning.
The faster fit submitted exactly the same programs
as PyTorch, with some differences in work. At 80
steps all non-time deployment fields matched.

| Fit | CPU saved, optimize | CPU saved, cold | Same program | Solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch L-BFGS | — | — | 100.00% | 76.42% | 62.92% | 18.07% |
| Initial curvature, 40 | 58.68% | 70.95% | 100.00% | 76.42% | 62.92% | 18.07% |
| Initial curvature, 80 | 19.42% | 59.77% | 100.00% | 76.42% | 62.92% | 18.07% |
| Unscaled, 40 | 61.02% | 71.71% | 99.95% | 76.47% | 63.06% | 18.02% |
| Stream, 40 | 70.86% | 74.15% | 95.66% | 76.23% | 62.36% | 18.12% |

Matching includes shared abstentions. Same excluded
sources and 200k search as before. No evidence
for more solves from better conditioning. Unscaled
steps were also fast, and the stream fit was cheapest.
The strongest result for the counts is reproducing
the old policy to higher precision at similar cost.

Weights repeated and matched the isolated fits,
and the original solver and all grades replayed.
The 40-step method saved 70.7–71.2% cold CPU across
orders. Combining those fits with archived 100k
practice and a single deployment timing per fold
suggests 3.71% CPU and 19.47% elapsed savings in
the whole job. That estimate needs fresh timing.
Take the 40-step version forward. `d28av-results.json`,
`d28av.log`, `launch/d28aventry.py`, `launch/d28avgrid.py`
and `launch/d28auopt.py`. 2026-12-29 Pacific.

## Before running the public optimizer on complete jobs

Implement the selected 40 steps as an opt-in
`--optimizer pcg` for the ordinary offline price
command. Check the default fit against the archived
PyTorch models and the new fit against the research
implementation. Test rank-deficient inputs,
near-empty classes and the preconditioner separately.

* Use the [public short recipe](traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583)
  with 100k practice, selective verification, 96
  functions, both scheduling options and end-only
  answers. No early checks. Run each practice anew
  on every training complement in three orders.
  Charge the same practice once to both alternatives.
  Include the entire fit in its own fresh process
  and one deployment including ordinary grading.
  Use warm builds. Independently replay grades and
  check repeat parity. Compare the medians of the
  summed CPU and elapsed times across orders.
* Primary comparison at 100k deployment for both.
  Predict at least 2% job CPU and 10% elapsed savings
  with the same solutions. Run the new fit at 110k,
  125k, 150k, 175k and 200k then double as needed.
  Stop at the first limit covering both reference
  medians. Freeze the affordable limits before
  scoring any differences. Use the largest contiguous
  increase fitting each order and both medians as
  the primary reinvestment. Give the median-only
  limit too. Pair by generating source, grouping
  all repetitions. This is a test of replacing one
  part of a particular learning system.
* For dev first require the savings above, cheaper
  overall on both clocks in every order, lower 95%
  bounds above −0.25 points on solves and −0.50
  points on 4+, at most 0.25 more wrong. Then
  repeat on full practice and previously used dev,
  with the same rules. Also test the public 400k
  deployment for price transfer and time savings
  at fixed attempts. Only claim more solves for a
  positive paired lower bound at covered cost with
  no 4+ loss. No tune or locked test. Prefix `d28aw`
  for the training folds. 2026-12-29 Pacific.

## The public fit preserves submissions and cuts elapsed time

![Full cost of using the new fit](../reports/learning-value-20261221/public-price-fit.png)

At 100k the optimizers submitted **identical
programs** and solved 75.74% on excluded sources.
Preconditioning saved **3.27% CPU and 20.61%
elapsed** on the complete job. CPU savings ranged
from 3.18% to 4.31%, elapsed from 20.61% to 21.01%.
The first increase to 110k fit every order and did
not increase overall solves. Take the optimizer
to the planned dev comparison.

| Fit and deployment | Solved | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| L-BFGS, 100k | 75.74% | 61.52% | 17.29% | — | — |
| PCG, 100k | 75.74% | 61.52% | 17.29% | 3.27% | 20.61% |
| PCG, 110k | 75.74% | 61.66% | 17.49% | 1.72% | 19.62% |
| PCG, 125k | 75.89% | 61.94% | 17.54% | −0.78% | 17.65% |
| PCG, 400k | 77.30% | 64.04% | 18.07% | −37.63% | −8.38% |

PCG is preconditioned conjugate gradients. At
110k the solve difference was 0.00 points [−0.15,
0.15] and 4+ gained 0.14 [0.00, 0.43]. At 150k the
gain was 0.29 [0.05, 0.58] at 4.92% **higher**
CPU. Faster elapsed time alone cannot pay for that.

Fitting alone saved 70.89% CPU and 71.11% elapsed.
Practice plus fitting saved 5.75% and 28.32%.
Warm builds. Excluding times, all repeats agreed.
The default fit reproduced the archived parameters,
and [the new fit](../experiments/price_fit.py) reproduced
the research weights. At 100k, 1.90% of requests
used different attempt counts. All grades checked.

The first integration passed a new keyword to a
substitute for the old fit and broke a test. Keeping
the old interface and choosing the function at the
command fixed this. Lint and the traced and pricing
suites passed. The payload integrity test skipped
in the worktree. `d28aw-tests.log`, `d28aw-land.log`,
`d28aw-frozen.json`, `d28aw-results.json`, `d28aw.log`
and `launch/d28awgrid.py`. 2026-12-29 Pacific.

## Before checking the new public fit on dev

Use the [registered whole-job design](#before-running-the-public-optimizer-on-complete-jobs)
with all non-tuning training sources and previously
used traced dev. No other data. Preserve the chosen
40 steps, library size, settings and ladder. Pay for
one deployment in each comparison. Time a separate
400k pair in addition to the price ladder even if
the ladder reaches that limit. Check both default
limits against the earlier dev rows. Require matching
prices from the implementation and the research
fit on the same data, with a check of every weight.
Expect matching solve rates and lower elapsed time
at both limits. Measure CPU too. Require the same
timing and solve criteria on the 100k job to recommend
the new fit. At 400k require the same solve and error
bounds and lower medians on both clocks. Prefix
`d28ax`. 2026-12-29 Pacific.

## The quicker fit gives the same programs on traced dev

![Time savings with the public optimizer](../reports/learning-value-20261221/dev-price-fit.png)

Use [`--optimizer pcg`](../docs/GUIDE.md#fit-action-prices-with-preconditioned-conjugate-gradients)
for a fresh one-pass fit at these budgets. **Every
submitted program and abstention was unchanged**.
Including practice and grading, 100k deployment
saved 3.51% CPU and 18.02% elapsed. At 400k the
savings were 1.90% and 11.72%. Both comparisons
met their criteria. Leave the search limits
unchanged for the jobs tested here.

| Budget on traced dev | Solve | 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| L-BFGS, 100k | 65.83% | 41.00% | 19.33% | — | — |
| PCG, 100k | 65.83% | 41.00% | 19.33% | 3.51% | 18.02% |
| PCG, 110k | 65.83% | 41.00% | 19.83% | 0.43% | 15.72% |
| PCG, 125k | 65.83% | 41.00% | 20.00% | −2.92% | 13.28% |
| L-BFGS, 400k | 67.50% | 43.67% | 22.33% | — | — |
| PCG, 400k | 67.50% | 43.67% | 22.33% | 1.90% | 11.72% |

Fitting saved 67.43% CPU and 67.55% elapsed.
Practice plus fitting saved 4.66% and 24.67%.
The advantage shrinks as deployment grows. At
400k, deployment on its own saved 0.21% CPU
and 0.14% elapsed. Credit the optimizer with
cheaper training. Price differences changed
the attempt count on 2.50% and 3.17% of requests
at the short and long limits respectively.

The 110k option fit the smaller reference in
every order, with CPU to spare ranging from
0.06% to 1.25%. It gave the same successes and
0.50 points [0.00, 1.16] more wrong. More search
has not earned a recommendation here.

Full training complement, previously used dev,
warm builds and single-threaded numerical kernels.
All archived default decisions and practice rows
matched. The research and public PCG weights agreed.
All grades replayed. The 400k fixed comparison
uses its own rotated deployment timings. The
separate 400k timing in the short-job ladder is
only for establishing a crossing. The locked test
remains unused. See `launch/d28axgrid.py`,
`launch/d28awgrid.py`, `d28ax-frozen.json`,
`d28ax-results.json` and `d28ax.log`. 2026-12-29 Pacific.
