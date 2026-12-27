# Should an unused invention remain callable?

## Before measuring later demand, 2026-12-26 Pacific

[Inventing functions while learning](traced-learning-during-service.md#new-functions-account-for-most-of-the-library-gain)
helps. Creating shortcuts also grows the number of
actions to store, price and consider. The [streaming
learner](streaming-function-discovery.md) chooses functions
by estimated compression, whether the search ever
uses them or not. Test the simplest evidence available
after activation. Did the learner actually call the
function in a later answer?

In the [visible-only practice logs](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems),
the median library shares 85.42% of definitions with
the menu active in the last practice batch. A median
37.50% of all exported definitions had this opportunity
but no use in a submission in that batch. This checks
only the training condition. A function could be
useful despite no recent demand.

* Reproduce the 25k ungraded practice learner that uses
  calls from the start. Preserve every practice answer
  and earlier update. During each batch keep one flag
  per active call. Mark it on a submitted path, even a
  potential mistake. At **final export only**, omit an
  otherwise selected function if it was callable in the
  last batch but unused. Match by typed pattern, never
  by a recycled name. Keep unseen functions and leave
  removed slots empty. Recompute prices on each menu.
  Measure the share of subsequent calls retained on
  correct answers in the unchanged deployment, without
  feeding that information to the learner.
* Compare the complete learner, this policy, a random
  choice among the same eligible definitions and
  keeping the highest-ranked ones by the existing
  compression score. Both controls must keep exactly
  the same number and identities of new functions,
  and the same number of previous functions. Check
  that the production policy, all earlier decisions
  and the selection rule reproduce independently.
  Count numerical policy bytes, complete file bytes,
  learned definitions and body tokens separately.
  A smaller export does not shrink the training table.
* Use the same excluded training sources and orders.
  Rotate the timing order. Include preparation, discovery,
  learning, selection, export, 100k deployment and
  grading. Give the full learner and size controls
  10%, 25%, 50%, 100% and then doubling more attempts
  if needed for the first covering median CPU and elapsed
  after summing folds. Check 4+, errors and individual
  orders. Use source-paired 95% intervals over orders.
* Expect at least 25% fewer functions, preserving
  at least 90% of later calls. Require a solve lower
  bound above −0.50 points against full at covered
  cost and less than 5% overhead at equal limits.
  Credit the use flag as a better selection rule only
  if its lower bound is positive over both controls.
  To claim a compute win require both clocks to fall
  by at least 10% with the solve bound, or a positive
  solve lower bound and better 4+ over full at covered
  cost. No dev or locked test. Prefix `ret` in
  `checkpoints/learning-value-20261221/`.

## A smaller export with little change in compute

**Keep the full menu for solves.** Removing recently
unused functions cut definitions by 37.73%, numeric
policy bytes by 11.99% and file size by 11.67%. It
met the half-point solve criterion against full,
−0.16 points [−0.42, 0.10]. It increased wrong
answers by 0.29 points [0.03, 0.56]. No compute win.

| What survives | Definitions | Body tokens | Later calls covered | Solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Full | 100.00% | 100.00% | 100.00% | 75.13% | 60.11% | 17.65% |
| Recently used or new | 62.27% | 65.32% | 82.15% | 74.96% | 60.07% | 17.94% |
| High compression or new | 62.27% | 64.83% | 77.10% | 74.96% | 59.78% | 17.91% |
| Random survivors or new | 62.27% | 61.78% | 51.53% | 74.17% | 58.90% | 18.57% |

* Recent use predicted more later calls than compression
  at this size, but missed the 90% target. It tied
  compression in solves, 0.00 [−0.28, 0.28], and
  beat random removal by 0.80 [0.34, 1.27]. Coverage
  counts learned calls in the full solver's **correct**
  answers. None of the learners see that measure.
* Compared with full, the solve change by order was
  −0.24, +0.10 and −0.34 points. On 4+ it was −0.05
  [−0.55, 0.42] overall. The paired intervals group
  by generating source. Estimates reuse the same
  questions across presentation orders.
* Full, compression and random all covered recent use
  at 100k on medians, by 0.49% / 0.15%, 0.33% / 0.15%
  and 1.74% / 1.08% of their total CPU / elapsed.
  These differences are small. In the middle order,
  recent use cost 1.45% more CPU and 0.77% more elapsed
  than full. All learners used the same training table.
  Removing a function here saves no space during practice.

Replayed learning, checked identities and weights at
export, reproduced the earlier full policy and audited
the deployments. No dev or locked test. In
`checkpoints/learning-value-20261221/` see
`launch/{retire.py,retire_test.py,retverify.py,retdriver.py}`,
`ret-replay.log`, `use-and-keep-ret.log`,
`ret-verified.json` and `audit-ret*.json`.
2026-12-26 Pacific.

## Can a learner change its basic operations without growing its menu?

Before trying replacements, 2026-12-26 Pacific. The
[earlier experiment](#a-smaller-export-with-little-change-in-compute)
removed only invented functions. Is there a reason to
protect the initial language forever? [Taking operations
away before learning](traced-recovering-operations.md)
hurt search. Try changing what is directly callable
**after** practice. A useful but rarely invoked
operation can survive inside another function.

* Use the [learner that waits to deploy its inventions](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
  It keeps the initial actions throughout 25k ungraded
  practice, records counts and ranks proposed functions
  by estimated compression. Spend only the original
  number of menu slots at deployment too. **Swap**
  an original action absent from all submitted paths
  for one of the proposed functions, in rank order,
  until either runs out. This rule needs no thresholds
  on observed frequencies, resource tracing or grades.
  Take replacements in original menu order. A second
  rule, **exchange all**, promotes the entire proposal
  list and retires the least used originals, stable by
  menu position. Recompute normalized probabilities on
  the resulting support. Keep the original observations
  and feature transformation. Standalone inverse proposals
  disappear with their forward operation. The underlying
  interpreter can still run the same code.
* Compare with original prices learned on the identical
  submissions, with the complete enlarged menu and with
  adding just the selected inventions while retaining
  all primitives. Also retire without replacing, and
  randomly retire as many primitives of each argument
  signature as in swap, using the practice seed. Count
  active operations and numerical prediction bytes.
  A fixed menu controls branching choices, not the bytes
  of definitions or the size of the candidate table.
* On training tune use the order-zero 25k practice
  solver with discovered inverses and all controls at
  10k and 100k deployment. Reproduce every practice
  answer, both unmodified model arrays and independent
  grades. Expect swap to beat prices by half a point
  averaged across caps with no decline overall at
  either, positive average on 4+ and no more than
  half a point lost to the enlarged menu on average.
  Give exchange all the same test as a secondary rule.
  A diagnostic fit can be reconstructed from practice
  observations. No claims about compute at this stage.
* Advance qualifying rules to live deployment on the
  excluded training groups with 100k, all orders and
  full training cost, against added calls, prices,
  and removal alone. Give cheaper controls 110k, 125k,
  150k, 200k and doubling as needed. Require at least
  half a point vs prices with a positive source-paired
  95% lower bound, positive 4+ and a lower bound above
  −0.5 vs full at covered cost to consider dev. A gain
  over removal alone is needed to credit invention.
  No dev or locked test. Prefix `swap` in
  `checkpoints/learning-value-20261221/`.

## Replacing unused operations loses answers on longer searches

![Changing what the solver can call directly](../reports/learning-value-20261221/replace-unused-operations.png)

**Keep the originals.** Adding the selected inventions
at 100k solves **72.51%**. Replacing unused actions
with those same inventions solves **71.13%**. On 4+
the drop is **62.83% to 59.29%**. Just removing the
unused operations also hurts, from 71.82% to 70.45%
overall. The short search gives the opposite impression.
Replacement solves 68.73% at 10k against 68.04% with
the initial choices.

Replacing unobserved operations changed 32.84% of
the choices. Numerical prediction state stayed at
0.314 MiB and active definitions used 22.56% fewer
tokens than the originals, 42.11% fewer than the
enlarged library. This excludes candidate storage.
The complete exchange retired 0.94% of observed calls
and did worse. Neither replacement passed the screen.
Even a signature-matched random replacement was much
worse, retiring 26.70% of observed calls.

Training tune, one order. Reproduced practice, the
unmodified model arrays and independent grading.
No timing claim. See `launch/swapping.py`,
`launch/swaputil.py`, `launch/swaptune.py`,
`replace-unused-operations.log`, `swap-tune.json` and
`launch/plot-replace-unused-operations.py` under
`checkpoints/learning-value-20261221/`.

## Before checking what was lost, 2026-12-26 Pacific

Distinguish the need for an operation from the effect
of changing prices and search order. For each regression
at 100k check whether the previous correct answer
explicitly called any removed operation. Compare swap
to adding the same inventions, removal to keeping
the originals, and complete exchange to adding all.
Also check 10k. A majority of losses with a removed
call would favor retaining access to rare actions.
Otherwise investigate the cost of changing probabilities
before trying to learn what to remove. Inspect returned
paths only. Another expression could still compute
the same function.

## Every lost answer used a removed action

At 100k, **100% of regressions** in every comparison
had a removed operation in the earlier correct answer.
For swap vs addition, the selected programs invoked
an unused primitive directly on 2.41% of requests.
They solved 2.06% of all requests with one and lost
1.37% after the operation was removed. No new solves
compensated. The shorter search lost just 0.34% and
those losses also involved a removed action.

An operation can be absent from every submitted
practice program and still useful for composing
something new. Avoid treating nonuse as evidence
that the solver has learned a substitute.
This checks paths on training tune, without ruling out
a different or more expensive equivalent program.
See `launch/swd.py`, `swd-analysis.log` and
`swd-results.json` in the same directory.
