# Can a learner improve its course without answering any question twice?

## Before using a new policy on the rest of practice

A [second try with a new policy](traced-revising-practice.md#a-second-pass-does-not-beat-spending-the-time-on-new-problems)
solved earlier mistakes but cost too much. Instead
try the policy immediately on questions still to
come. [Learning online without grades](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
found little extra value from letting the learner
call its new functions during practice. Here a
teacher checks the first answer to every question.
An improved answer can therefore change which
examples get into the next lesson as well as how
those answers are expressed.

* Use archived 100k one-pass PCG practice, including
  the existing source complements. Take turns keeping
  a source group partition for last. Each prefix
  was searched once without a model. The final part
  was searched once with the prefix policy, then
  graded. Use those answers for teaching only in
  this experiment. The ultimate score is on training
  tune, which never enters practice. Keep the
  original verified one-pass learner with no
  intermediate fit as the comparison. Verify each
  archived result against the correct training
  subset, model hash and previously audited labels.
* **Rebuild** the dictionary from all verified programs
  after expanding the calls used in later answers.
  Each request contributes at most one program.
  Put the records back in their original order for
  breaking ties. Refit the same action model. Compare
  with keeping the prefix dictionary and fitting from
  all solutions expressed with it. This also avoids
  the mass rescaling that ordinarily accompanies
  `--extend`. Include a prefix-only control.
* On the same vocabulary induction and budget, try
  the following diagnostic substitutions using
  both recordings of the last portion. Keep all
  first-pass answers but add only new successes from
  the updated search, or retain exactly the original
  successes but substitute the new paths where both
  were correct. Rebuild the vocabulary in both cases.
  These controls require extra search. Do not
  recommend them on cost.
* Evaluate at 100k and 400k on tune. Compare practice
  coverage, training attempts, change in solutions
  from the last part and turnover of library entries.
  Do not treat repeated scores on tune as independent
  experiments. Predict fewer attempts and more
  verified solutions from early use of the learner.
  Pursue a paid test on excluded sources if the main
  learner gains half a point on average with at most
  half a point lost on 4+, or saves 10% of practice
  attempts with at most a quarter point lost overall
  and half a point lost on 4+. Require nonnegative
  mean improvement on solves or attempts in the
  relevant direction in at least two thirds of the
  orders. Prefer rebuilding when both qualify.
  No cost claim before fresh live training that
  charges both fits and extra search for the cheaper
  control. No dev or locked test. Evidence in
  `checkpoints/learning-value-20261221/` with
  prefix `d28ee`. 2026-12-29 Pacific.

## Using the first lessons saves attempts on the remaining questions

![One intermediate fit changes the lessons](../reports/learning-value-20261221/learn-midway.png)

**Test the cost of using the learner during practice.**
Fitting after 66.67% of practice and using the new
policy for the rest reduced total practice attempts
by 12.93%. The final part went from 69.80% solved to
75.74%. Rebuilding the library reached 76.00% on tune
across search limits, up from 75.77%. Keeping the
early library reached 76.12%. Both meet the attempt
criterion. Neither improvement reaches half a point.

| Lessons for final fit | Tune 100k | Tune 400k | Mean solved | Mean 4+ | Mean wrong |
|---|---:|---:|---:|---:|---:|
| Single fit at the end | 74.91% | 76.63% | 75.77% | 69.91% | 17.70% |
| Rebuild the library | 75.26% | 76.75% | 76.00% | 69.76% | 17.58% |
| Keep early library | 75.37% | 76.86% | 76.12% | 70.21% | 17.47% |
| Stop after early fit | 73.65% | 75.60% | 74.63% | 67.11% | 18.10% |
| Also use new successes | 75.95% | 77.55% | 76.75% | 70.80% | 16.90% |
| Only replace shared successes | 75.14% | 77.21% | 76.17% | 70.06% | 17.30% |

* On the final portion 8.67% became correct and
  2.73% were lost. Programs changed on 44.36%
  of shared successes. Overall verified practice
  rose from 69.80% to 71.78%. Rebuilding changed
  19.44% of the full dictionary. Keeping the
  early one changed 23.96%.
* The last two rows use **both** recordings of
  the final questions. Adding only new successes
  looked best. It also kept every earlier answer
  and used more search. Its result motivates
  checking which successes get displaced.
* Reconstructed the course from audited practice
  and first deployments on the withheld portion.
  Replayed tune separately. The same tune set
  appears in every order. Results average orders
  and limits equally. Extra fitting and startup
  are still unpriced. See `d28ee-frozen.json`,
  `d28ee-results.json`, `launch/d28eegrid.py` and
  `launch/d28eefit.py`. 2026-12-29 Pacific.

## Before charging the intermediate fit on excluded sources

* Use the one-pass training complements again.
  Hold each incoming evaluation source completely
  out of both practice stages, including library
  induction. Within the complement, search a
  deterministic two thirds of the sources first.
  Use a seeded order of source groups independent
  of search outcomes. Fit 96 functions and prices,
  then use this model to solve the remaining
  questions. Selective verification after each
  search, PCG for all fits. Only one search per
  practice question, with the same 100k limit.
  Rebuild for the primary result, and also keep
  the first functions and update only prices.
* Give the single-fit control the same opportunity
  to share startup and loading. Also measure the
  public commands separately if the cost decision
  depends on these savings. Include data preparation,
  searches, grading and fitting. Record the bill
  for an entire job in a fresh process, then add
  one fresh deployment including grading. Recheck
  training grades, dictionary expansion and model
  alignment independently, and verify all submissions.
* At 100k on excluded sources use one order as a
  first timing and solve screen pooled over folds.
  If a treatment saves 2% on both clocks with at
  most 0.25 points lost, or the gain is 0.25 points
  or more, repeat with rotated timings. Require at
  most half a point lost at 4+ and at most half a
  point added to wrong submissions. Otherwise
  diagnose where the attempts went. Prefer
  rebuilding if both pass. Keep service prices fixed
  through deployment. No dev or locked test.
* For a survivor use medians of three timings of
  the same fits, extending the cheaper method from
  100k to 105k, 110k, 125k, 150k, 200k then doubling
  until both CPU and elapsed are covered. Report
  mixed costs as such. Choose limits by timing
  alone. Require an affordable gain of 0.25 points
  with a positive 4+ mean or at least 5% cheaper
  on both clocks with no solve loss, and at most
  half a point added to wrong submissions, before
  checking robustness to the order of practice.
  Pair by source across all timings. Only claim
  a solve gain with a positive 95% lower bound.
  I expect some of the gain in attempts to be
  absorbed by the extra fit. Evidence in
  `checkpoints/learning-value-20261221/` under
  `d28em`. 2026-12-29 Pacific.

## An intermediate fit saves attempts but takes longer

![Practice and deployment costs](../reports/learning-value-20261221/midway-cost.png)

**Fit at the end.** The single fit solved 75.74%
on excluded sources. Rebuilding the functions
scored 75.69%, a difference of −0.05 percentage
points [−0.89, 0.80]. Keeping the early functions
scored 75.26%, down 0.49 points [−1.40, 0.43].
Neither plan saved time on both clocks or reached
the solve threshold. Stop at the first timing
screen. The intervals resample sources, with
training and order held fixed.

| Fit | Solved | 4+ | Wrong | Total CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Once at the end | 75.74% | 61.52% | 17.29% | — | — |
| Rebuild functions | 75.69% | 62.08% | 17.34% | +1.15% | +7.67% |
| Keep early functions | 75.26% | 60.67% | 17.83% | −1.21% | +5.45% |

**Why the attempt saving disappeared.** With
one update, practice solves rose from 69.80% to
71.12%. Total practice attempts fell 11.15%.
The last 33.46% of practice went from 69.14% to
73.07% solved. In that part alone, rebuilding
saved 34.20% of attempts, 24.07% of executions,
7.10% of retained states and 9.16% of search CPU.
Each attempt cost 38.05% more CPU on average,
including policy inference. Search CPU omits
grading. The two fits used 13.22% of elapsed
time versus 8.42% for the single fit.

On questions taking over 1k attempts originally,
the early learner moved practice from 61.37% to
67.97%. It recovered 26.42% of the final part's
previous failures. These are diagnostic groups.
Better performance during practice did not make
the final policy more successful on average.

* Every question received one 100k practice
  search. The single-fit control shared startup
  and loading with its fit as well. Added a fresh
  graded 100k deployment for each learner.
  The observed bills were already unfavorable with
  shared startup. Did not time separate commands.
* All active parameters and answers matched the
  historical control. The first check also expected
  the unused failure diagnostic. The new course
  omits it in every arm and risk pricing was off.
  Verified the same practice sources without
  overlap, every submission and each PCG fit.
  The first audit expected both practice blocks
  to cover the same questions. Replayed each
  block separately, then checked their union.
  Compared expansion trees after canonicalizing
  commutative arguments and regraded changed
  expansions. No scoring or training change.
* See `d28em-cost0.json`, `d28em-screen.json`,
  `d28em-where.json`, `launch/d28emteach.py`,
  `launch/d28emcell.sh`, `launch/d28emfix.py`,
  `launch/d28emverify.py` and `launch/d28emwhy.py`
  in `checkpoints/learning-value-20261221/`.
  Earlier check logs are `d28em.log`,
  `d28emscore.log` and `d28emaudit.log`.
  2026-12-29 Pacific.
