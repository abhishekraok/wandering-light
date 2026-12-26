# Do new functions have to accept intermediate results?

## Before restricting where calls are allowed, 2026-12-26 Pacific

The [replay audit](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
shows that a learned function and a primitive often appear
together on a successful path. That could happen if learning
just provided new input features, such as a list length.
A reusable function can also operate on an answer built
during search, as in `double(min(a,b))`. Is that ability
worth its cost? [Rebinding old expressions](traced-program-rebinding.md)
tested a separate lookup graph. Here change only the
legal calls in ordinary search.

* Freeze the delayed learner after its 25k ungraded
  practice. The learner with no functions had the same
  experience. Use all training folds and presentation
  orders at 100k on excluded sources. Keep every learned
  definition, price and execution rule fixed when changing
  the allowed calls.
* **Inputs** allows a learned operation only on reads
  of the original inputs. **Last** allows it on any
  arguments, but no other forward operation may use
  its output. It can still be the input to the final
  backward join. **Both** imposes both restrictions.
  **No adjacent calls** forbids just one learned
  operation immediately taking another as input.
  A primitive in between remains legal. Use the pair
  restrictions supported by the [existing solver](../experiments/traced_fragments/search.cpp)
  and its usual limit on attempts after filtering.
  Discovered joins only use primitive operations.
  Check the actual returned paths against each rule.
* Include full and price-only references. Compare
  programs, attempts, executions and grades with the
  earlier launches. Independently grade new submissions.
  Report calls on computed arguments and uses by
  later forward operations among correct answers. A
  removed path can have an alternative derivation, so
  estimate effects by running search again. Check the
  interaction of the two restrictions.
* Primary prediction is that **full** beats **inputs**,
  with a positive source-paired 95% lower bound at equal
  and covered cost and better 4+ at covered cost.
  I expect little loss on forbidding directly adjacent
  calls. For a simpler restricted learner to win require
  the same improvement over full in reverse, or at least
  10% savings on each clock with a lower bound above
  −0.50 points. Track wrong answers and 4+ too.
* Include the recorded cost of preparation and fitting,
  mask construction, fresh deployments and grading.
  Sum folds before taking medians over orders, rotate
  launch order and report sensitivity to order. For
  comparisons to full, give the cheaper side 10%, 25%,
  50%, 100% then doubling more search up to the first
  cap covering both CPU and elapsed. If the clocks
  disagree cover in both directions. No dev or locked
  test. Prefix `edge` in `checkpoints/learning-value-20261221/`.

## Operating on original inputs retains most of the gain

**The primary prediction failed.** At 100k the
unrestricted solver scores 75.01%. Restricting its
new functions to reading the original inputs reaches
74.88%, retaining **89.33%** of the measured gain.
Compared with learning only prices this is +1.09
points [0.52, 1.68] and +1.69 [0.77, 2.65] at 4+.
The result concerns the choices available at deployment.
An input transformation can be a complicated learned
program in its own right.

| Calls allowed | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Unrestricted | 75.01% | 59.97% | 17.96% | — | — |
| Inputs | 74.88% | 59.97% | 18.22% | −1.13% | −0.46% |
| Last forward step | 72.84% | 55.95% | 19.27% | +8.50% | +6.81% |
| Both restrictions | 72.63% | 56.13% | 19.81% | +6.36% | +5.35% |
| No adjacent learned calls | 75.03% | 60.07% | 17.94% | +0.25% | +0.48% |
| Prices only | 73.79% | 58.29% | 19.14% | +0.94% | +0.47% |

* At equal limits full beats inputs by 0.13 points
  [−0.25, 0.51]. At 110k inputs covers the full
  cost in every order. Full then leads 75.01% to
  74.98%, +0.03 [−0.36, 0.42], and trails by 0.19
  points on 4+. Its changes by order are −0.15,
  +0.29 and −0.05 points. Cutting this capability
  saves little and does not meet the replacement
  criterion.
* **Use on a path need not imply necessity.** Of
  unrestricted correct answers, 38.46% used at least
  one learned function, 15.02% passed a computed
  argument to one, 17.25% fed a learned output into
  another forward step and 3.77% used one learned
  operation directly inside another. Forbidding
  adjacent calls changes solves by +0.02 points
  [−0.13, 0.15]. Giving full 110k covers its small
  extra cost and reverses the difference to −0.16
  [−0.30, −0.05].
* Restricting subsequent uses costs 2.18 points
  [1.36, 3.04] at equal limits and 2.70 [1.89, 3.55]
  against 150k full. Both restrictions cost 2.66
  [1.87, 3.48] against 125k full. The equal-limit
  interaction is −0.08 [−0.59, 0.44]. **Do not assign
  this entire loss to missing compositions.** The
  solver stores one representative per value. A
  learned result with restricted uses can displace
  another derivation that could continue. Test this
  next.

Costs include the archived practice cost, exporting
the restrictions, deployment and grading. Verified
the exact prices, legal paths, original controls
and independent grades. See `launch/{edgelib.py,edgetest.py,edgecheck.py}`,
`edge-preflight.log`, `calling-edge.log`,
`edge-verified.json` and `audit-edge*.json` in
`checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.

## Does a restricted value displace a usable one?

Registered 2026-12-26 Pacific. Two expressions that
agree on all examples can have different legal
continuations after a restriction. When a learned
call is useful only at the end, it must not prevent
a later primitive expression with the same output
from entering the rest of search.

* Use the previous models, requests and 100k limit.
  Keep all prices, masks and program checks. As a
  diagnostic retain one additional representative
  when a value was first produced by a call with
  restricted uses and is subsequently reached by
  an unrestricted operation. Pay that operation's
  original price. Only the first representative
  is eligible for the final join on that value.
* Check the previous paths with the change off,
  and unrestricted parity when on. Record the
  prevalence of these collisions. Compare **last**,
  **both** and **no adjacent calls** with and without
  the extra representative. Audit restrictions and
  independently regrade. Use a synthetic example
  to verify the mechanism.
* Primary prediction is that this recovers most of
  the gap between last and unrestricted. Require
  the 95% source-paired lower bound on the gain
  less half the original gap to exceed zero. Report
  the remaining gap and the effect at 4+. Use fresh
  processes and check deployment costs, but make no
  speed claim. No dev or locked test. Prefix `alias`
  in the same directory.

## A second route restores most of the loss

![How call restrictions interact with value reuse](../reports/learning-value-20261221/calling-functions.png)

**The original loss exaggerated the need to compose
learned outputs.** Restoring a legal continuation
recovers 70.15% of the loss from putting learned
functions last. The gain minus half of the original
loss is +0.44 points [0.07, 0.82]. A smaller gap of
0.65 points [0.16, 1.17] remains against unrestricted
search. The intervention changes which other candidates
get tried too. This is the cost of the restriction in
this search, not a count of uniquely necessary calls.

| Uses allowed | One route | Keep another | Change in points [95%] | 4+ change | Wrong after | Collision | Used in a correct program |
|---|---:|---:|---:|---:|---:|---:|---:|
| Last forward step | 72.84% | 74.36% | +1.53 [0.94, 2.17] | +2.62 | 18.35% | 57.28% | 8.54% |
| Inputs and last | 72.63% | 73.91% | +1.28 [0.74, 1.85] | +2.01 | 18.96% | 59.17% | 10.30% |
| No adjacent calls | 75.03% | 75.09% | +0.06 [0.00, 0.15] | +0.14 | 17.88% | 56.10% | 0.69% |

A collision means a request where search encountered
a value it could use more widely than the representative
it had already kept. The last column gives the share of
correct paths using such an extra representative.
Changes use unrounded scores.

* Without forward uses, keeping both routes changes
  8.36% of submitted paths or abstentions. The gains
  by order are +1.61, +1.51 and +1.46 points. At 4+
  the corrected score of 58.57% still trails full by
  1.40 points [0.38, 2.53]. With both restrictions
  the overall gap is 1.10 [0.51, 1.72]. Blocking
  adjacency alone leaves no clear gap.
* Equal 100k attempts. Against unrestricted deployment
  the corrected last-only run uses 7.18% more CPU and
  6.22% more elapsed, both restrictions use 4.74% and
  4.32% more. No timing claim. Disabling the additional
  route reproduced the earlier paths and work counts.
  Unrestricted search was unchanged. Verified charges
  and legal uses on synthetic cases, checked returned
  trees, and independently regraded all runs.

See `launch/usealias-src/`, `launch/aliastest.py`,
`usable-values.log`, `audit-alias*.json`,
`alias-verified.json` and `launch/plot-calling-functions.py`
in `checkpoints/learning-value-20261221/`. Excluded
training sources, 2026-12-26 Pacific.
