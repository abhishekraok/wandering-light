# Can a solver translate a forecast by solving the request itself?

## Before learning names without additional calls

[Buying more tests](learning-to-use-uncertain-functions.md#carry-spare-python-calls-into-search)
lost to banking the allowance for search.
What if finding a program can also teach
the solver how to interpret its policy?
A planner predicts unfamiliar names for the
current request. A solution names operations
the machine really ran. Neither says which
prediction corresponds to which operation.

Borrow the alignment idea from
[statistical translation](https://aclanthology.org/J93-2003/)
and [incremental learning of word meanings](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1551-6709.2010.01104.x).
The forecast plays the role of an utterance
and the calls in a discovered solution supply
the observed events. Here the learner helped
generate the events. An early association
could reinforce its own mistake.

* Use the [anonymous Python forecast](learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names)
  with the same training exclusions, masks
  and streams. After fitting, discard the
  teaching tasks. Keep only the policy,
  observed signatures and its prior. No
  tests, caller examples, translation key,
  extra solver or channel of grades.
* For each observed name keep a distribution
  on native functions, initialized with one
  unit of evidence uniformly divided among
  compatible functions. Start with the same
  prices as the anonymous policy. For each
  native function used in a successful search,
  divide one unit of credit among compatible
  **observed** names in proportion to their
  predicted use times the chance they mean
  that function. Count repetitions. Update
  the rows only after answering and normalize
  for the next request. Keep unobserved slots
  at the anonymous fallback. Permit aliases.
* Compare to the frozen policy, counting
  native frequency alone by sharing each
  vote evenly, using prior use in place of
  predicted use and using the prediction
  without the current translation probabilities.
  Each system observes only its own successes.
  Charge the same 256 application limit per
  request with no carry. Count failed calls.
  Record actual use. Start a fresh dictionary
  every 128 requests, also check the earlier
  short streams of length eight. Retain their
  ordering and reset at each fold boundary.
* Predict at least 0.5 points over frozen
  with a positive paired 95% lower bound
  using noisy lessons at the longer horizon,
  no loss at 4+ and no more than 1% more
  applications. Require a positive lower
  bound against frequency and prior to
  credit the forecast. Check separately
  whether feeding back the translation helps,
  and repeat with clean teaching. Pair whole
  streams after averaging observation draws.
  Only after freezing, compare probability
  on the true meanings, equally weighting
  names with multiple possibilities. Check
  all fees, transitions, charges and answers.
  No elapsed claim, dev or locked test.
  Prefix `d28vk`, 2026-12-30 Pacific.

## Native frequencies improve Python search without buying more tests

![Successes teach a dictionary and a simpler count](../reports/learning-value-20261221/translating-by-solving.png)

**Count native calls within each signature.**
The primary translation gained 0.92 points
[0.19, 1.57] over the frozen forecast but
only 0.02 [−0.30, 0.30] over counting and
−0.02 [−0.23, 0.21] over using the prior.
Simple counting gained 0.90 points
[0.30, 1.53] on noisy teaching and 0.80
[0.16, 1.43] on clean teaching with
slightly fewer applications than frozen
in both cases.

| After each success | Noisy | Noisy 4+ | Clean | Clean 4+ | Noisy name accuracy | Noisy budget spent |
|---|---:|---:|---:|---:|---:|---:|
| No updates | 36.70% | 5.70% | 37.71% | 6.89% | 21.19% | 70.09% |
| Count native uses | 37.61% | 7.17% | 38.51% | 8.14% | 22.70% | 69.72% |
| Prior and dictionary | 37.64% | 7.31% | 38.46% | 8.14% | 23.92% | 69.72% |
| Forecast alone for credit | 37.70% | 7.39% | 38.30% | 7.89% | 25.72% | 69.64% |
| Forecast and dictionary | 37.62% | 7.31% | 38.40% | 7.97% | 26.73% | 69.63% |

* At the longer horizon, counting gave
  1.47 points [0.60, 2.47] more at 4+ on
  noisy lessons and 1.25 [0.25, 2.36] on
  clean. At the short horizon the noisy
  gain was just 0.12 [−0.12, 0.37]. The
  primary learner gained 0.20 [−0.07, 0.46]
  there. A fresh 256-call cap applied to
  each request. Fitting and updating the
  small table are outside that limit.
* The primary dictionary gave the right
  native function 23.56% mean probability,
  compared to 21.84% for frequency alone
  and 21.19% with no updates. Name accuracy
  gives shared credit to tied maxima. Both
  average equally over ambiguous names
  then streams at the end. Identifying the
  correct action and learning its usefulness
  for a request are distinct achievements.
* Only a program that matches the requested
  Python result teaches later requests.
  Checked previous answers and costs, policy
  fits, all transitions, every price and
  every answer. The renaming is fixed.
  Paired intervals resample whole streams
  after averaging teaching draws. The clean
  forecast repeats identically. No claim on
  fresh renamings, timing, dev or locked test.
  Registration `efd45cca`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vk-prepared.json`, `d28vk-frozen.json`
and `d28vk-results.json`. Under `launch/` see
`d28vkprepare.py`, `d28vkgrid.py` and
`d28vkscore.py`.

## Before learning from ungraded stack solutions

[Earlier online learning](traced-stream-learning.md#first-encounter-at-10k)
used request features directly. Here the only
request information used for changing prices
is a frozen forecast with hidden action names.

* On the stack use the same anonymous plans
  and excluded training streams as the
  [paid tests](learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis).
  Start with no assignments. Group consecutive
  short streams in blocks of 16 for a horizon
  of at most 128. Respect source and fold
  boundaries. Reset after each block.
* Use the frozen plan to predict a distribution
  of primitive names. Redistribute a template's
  predicted use among its distinct dependencies
  since no templates can yet be executed. Use
  an anonymous distribution within input
  signatures. Share unknown signatures among
  all operations. Charge no tests. Update only
  after a submission using its native calls
  other than reads. The solver never sees
  whether the program passed grading.
* Compare the same frozen, frequency, prior,
  forecast and full dictionary rules as
  Python. Add the ordinary fixed search and
  a native frequency control with no forecast
  or signatures and one initial vote per
  operation. Cap each search at 10k or 100k.
  Keep the limits in independent streams.
  Check the old fixed results. Compare
  retrospectively to paid tests, reporting
  both types of work separately.
* Expect frequency with the anonymous plan
  to gain a point at 10k over keeping the plan
  frozen with a positive stream-paired 95%
  lower bound, no loss at 100k or at 4+,
  at most 0.5 more points wrong and no more
  executions. Require positive lower bounds
  against fixed and native counts without the
  forecast to credit preparation. Require
  positive lower bounds over frequency and
  the prior to credit learned correspondences.
  Reconstruct the updates and prices, grade
  all programs independently. No dev, test
  or timing. Prefix `d28vl`, 2026-12-30 Pacific.

## Anonymous stack forecasts can learn from their own answers

![A dictionary improves over counts but still trails fixed prices](../reports/learning-value-20261221/names-from-live-stack-programs.png)

**The forecast matters more here than in Python.**
At 10k, using both the forecast and dictionary
gained 1.67 points [1.04, 2.30] over counting
within signatures and 0.89 [0.50, 1.30] over
using the prior. But at 100k fixed prices
still beat this strongest update by 1.77
points [0.30, 3.28] with fewer wrong answers.

| Available signal | Solve 10k | Solve 100k | 4+ at 100k | Wrong at 100k | Executions vs fixed at 100k | Name accuracy at 100k |
|---|---:|---:|---:|---:|---:|---:|
| Anonymous | 54.23% | 63.63% | 42.88% | 20.86% | 121.79% | 3.47% |
| Native counts alone | 57.28% | 67.02% | 49.44% | 20.85% | 114.49% | — |
| Within-signature counts | 58.22% | 66.91% | 48.31% | 20.93% | 105.83% | 4.38% |
| Prior and dictionary | 59.00% | 67.15% | 49.02% | 21.19% | 105.94% | 4.34% |
| Forecast alone for credit | 59.65% | 67.93% | 50.28% | 20.98% | 101.34% | 11.80% |
| Forecast and dictionary | 59.90% | 68.03% | 50.61% | 21.07% | 100.76% | 16.28% |
| Fixed | 60.20% | 69.80% | 51.83% | 18.36% | 100.00% | — |
| [Paid tests and ties](learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis) | 67.14% | 73.34% | 58.52% | 19.03% | 76.46% | — |
| Full tests | 69.05% | 74.78% | 60.07% | 18.05% | 70.42% | — |
| Named policy | 70.87% | 75.74% | 61.52% | 17.29% | 69.98% | — |

* At 10k the simple within-signature update
  gained 3.99 points [2.85, 5.14] over frozen
  and 6.37 [4.04, 8.76] at 4+ with 9.30% fewer
  executions. It failed the comparison with
  native counts alone, +0.94 [−0.11, 2.01],
  and lost to fixed by 1.98 points.
* At 100k, using the forecast and dictionary
  gained 4.40 points [3.10, 5.78] over frozen
  with 17.27% fewer executions and 25.15%
  fewer attempts. The gain was 1.12 points
  [0.59, 1.64] over counting within signatures,
  0.88 [0.63, 1.15] over the prior and 0.10
  [−0.13, 0.35] over forecast credit alone.
  Use the forecast. Feedback through the
  dictionary itself looks less valuable.
* Accuracy on ambiguous names gives shared
  credit for ties. Mean probability on the
  correct name improved from 3.47% to 9.34%.
  Both weight names then completed streams
  equally. The learner can only reinforce
  functions it already found useful.
* All prices, updates, fixed outputs and
  grades replayed. Intervals pair whole
  blocks with sources kept together and
  renamings averaged first. Tests and
  preparation are outside the execution
  column. The paid, full and named rows
  are earlier comparisons with access to
  additional information, including executable
  learned templates. This study covers excluded
  training sources. No dev, locked test or
  timing. Registration `2c867f22`, 2026-12-30
  Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vl-frozen.json`, `d28vl-merged-frozen.json`
and `d28vl-results.json`. Under `launch/`
see `d28vlgrid.py` and `d28vlscore.py`.

## Before transferring evidence relative to an existing solver

The stack solver's fixed word prices carry
useful information. Replacing them with
anonymous frequencies throws this away.
Try transferring only how a request changes
the predicted use of an operation. That
change may carry over between machines even
when their vocabularies and overall use differ.

* Repeat the earlier excluded-source stack
  streams with no paid tests, using the same
  forecasts, resets, limits, smoothing and
  forecast-based dictionary update. Do not
  consult a native submission until the next
  request. For each request let p be the
  forecast after mapping through today's
  dictionary, q the mapped training prior
  through that same dictionary, and b the
  distribution proportional to exp(−cost/2)
  from the fixed native costs.
* Primary rule multiplies b by p/q then
  renormalizes. Charge each original cost
  minus twice the log of the change in
  normalized probability. Retain original
  costs when the ratio is one, even if the
  fixed costs by themselves do not describe
  normalized probabilities. Keep rounding
  and clipping. Check the same rule without
  any dictionary updates and with the
  within-signature count update instead.
  Also try omitting the signature channel
  altogether. Start with all entries uniform
  and allow every name to explain each call.
* Compare with a geometric mean of b and p,
  normalized and priced in the same way. Use
  the evolving forecast-based dictionary.
  Replay the fixed, anonymous and plain
  dictionary results. Compare to the earlier
  paid tests as context. Rebuild updates,
  prices and grades independently.
* Expect the primary rule to beat fixed by
  at least one point at 10k with a positive
  stream-paired 95% lower bound against
  fixed and the plain dictionary, no loss
  at 100k or at 4+, at most 0.5 points more
  wrong and no more executions than fixed.
  Require a positive lower bound against
  frozen mapping and counts to credit the
  alignment update. Compare to the geometric
  mean to attribute the gain to using changes
  relative to the prior. Keep no
  special method unless it beats the simpler
  controls. No timing, dev or locked test.
  Prefix `d28vo`, 2026-12-30 Pacific.

## Keep the local solver and transfer a change in forecast

![Relative forecasts improve search but lead to more wrong answers](../reports/learning-value-20261221/transfer-a-change-in-action-prices.png)

**Keep the native prices as a starting point.**
The main update gained 2.40 points [1.82, 2.89]
over fixed at 10k and 1.22 [0.34, 1.93] at
100k. It also saved 9.17% and 5.72% of
executions respectively. But wrong answers
rose by 1.02 and 0.41 points. The short search
breached the 0.50-point limit. This is a useful
transfer result with a tradeoff, and the named
policy still leads.

| Local prices and update | Solve 10k | Wrong 10k | Solve 100k | 4+ at 100k | Wrong 100k | Executions vs fixed at 100k |
|---|---:|---:|---:|---:|---:|---:|
| Fixed only | 60.20% | 14.52% | 69.80% | 51.83% | 18.36% | 100.00% |
| Replace with translated forecast | 59.90% | 17.03% | 68.03% | 50.61% | 21.07% | 100.76% |
| Transfer change, frozen translation | 61.13% | 15.39% | 69.75% | 50.98% | 19.37% | 98.26% |
| Transfer change, counts by signature | 61.18% | 15.41% | 69.70% | 50.98% | 19.35% | 98.22% |
| Transfer change, learned translation | 62.61% | 15.54% | 71.02% | 52.67% | 18.77% | 94.28% |
| Same without signatures | 61.52% | 15.77% | 70.81% | 53.23% | 18.95% | 96.60% |
| Geometric mean with translation | 61.88% | 15.02% | 70.45% | 52.67% | 18.79% | 97.48% |
| [Paid tests with ties](learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis) | 67.14% | 17.03% | 73.34% | 58.52% | 19.03% | 76.46% |
| Named learning | 70.87% | 15.64% | 75.74% | 61.52% | 17.29% | 69.98% |

* At 10k the primary rule improved over
  replacing prices by 2.71 points [1.45, 4.18],
  freezing the translation by 1.48 [0.99, 1.93]
  and counting by 1.43 [0.93, 1.91]. At 100k
  those gains were 2.99 [1.62, 4.34], 1.27
  [0.73, 1.75] and 1.32 [0.76, 1.81].
  Gains over the geometric mean remain uncertain,
  0.73 [−0.09, 1.67] and 0.57 [−0.11, 1.27].
* With no shared signatures or names, the
  learner still beat fixed by 1.32 points
  [0.45, 2.13] at 10k and 1.01 [0.44, 1.59]
  at 100k. It picked the correct function
  only 11.60% of the time at the end of 100k
  streams on ambiguous names. This motivates
  [different source languages](learning-to-use-a-foreign-policy.md).
* Matched the earlier controls and independently
  checked all prices, assignments and grades.
  The first two verifier drafts failed on a
  syntax error and a shadowed variable. Fixed
  them against unchanged frozen submissions.
  Intervals pair whole source-grouped streams
  after averaging the masked policies. All
  use excluded training sources. Test calls,
  learning and elapsed time are outside this
  comparison. No dev or locked test.
  Registration `fb9a2d3f`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vo-frozen.json`, `d28vo-merged-frozen.json`
and `d28vo-results.json`. Under `launch/`
see `d28vogrid.py` and `d28voaudit.py`.
