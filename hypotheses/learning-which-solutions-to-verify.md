# Which practice solutions are worth checking?

## Before separating the uses of feedback

An unverified answer can teach both a new
operation and when it might help. The cost of
one mistake can differ between the two. If
a reviewer can only look at a fraction of
practice, where do we want that information?
The [earlier teacher](traced-asking-for-feedback.md)
answered questions to help resolve current
ambiguities. Here the objective is to solve
**other problems**. No review changes a
practice submission.

* First establish what is gained by checking
  everything. Use ordinary fixed 100k practice
  before any feedback, with every generating
  program touching a scored training fold
  excluded from that learner. Use submitted
  fits only. A check supplies the binary grade
  on that practice program, no examples or
  replacement. Compare accepting every fit to
  keeping just successes. No unverified
  solution can be a lesson when checking all.
* Cross the choice of solutions for inventing
  functions and the choice for training prices.
  Re-encode every eligible lesson under the
  chosen library. Use the original 96 function
  limit and PCG fit. Compare a random removal
  control of about the overall error rate
  fixed in advance at 25%, with seeds 0, 1, 2.
  Also use fixed prices with no learning at all.
  Check exact reproduction of the verified
  solver on saved 100k rows.
* Mask all excluded outcomes until plans and
  submissions are written. Compare at 10k
  and 100k deployment, lifting the words,
  caching calls, delaying by type and allowing
  the same 10% for joins. No extra probes,
  feedback or example selection during
  deployment. Pair over the generating programs,
  average removal seeds first. Report 4+,
  changes in errors, execution and proposal
  counts. Distinguish gains over fixed search
  from the effect of seeing grades.
* Expect the value of feedback to be larger
  for prices. Try active review if all checks
  together gain at least 0.50 points on
  average or one point at either cap. A
  gain within one channel instead warrants
  targeting that channel. A weak effect
  overall favors checking whether we need
  the grades at all. This screen reuses the
  practice searches. Charge discovery, query
  decisions, training, evaluation and any
  extra work before claiming efficiency.
  No dev or test. Prefix `d28sl`.
  2026-12-30 Pacific.

## Feedback helps decide when to use an invention

![Verified priorities with unverified inventions](../reports/learning-value-20261221/checking-to-learn-search.png)

**Keep the inventions from every fit.
Use the grade to teach search priorities.**
At 100k this reached 75.74%, tying the
learner that checks both decisions and up
0.54 points [−0.29, +1.37] over trusting
every fit. On 4+ the gain over trust was
**1.97 points [0.28, 3.70]**. Wrong answers
fell 1.17 points [0.34, 2.02] overall.
At 10k the gain was 0.83 [0.00, 1.65]
overall and 1.83 [0.27, 3.46] on 4+.

* Restricting only invention to verified
  solutions fell short of checking both
  decisions by 0.88 points at each budget,
  with paired 95% intervals [−1.66, −0.10]
  and [−1.68, −0.10]. Restricting only prices
  beat checking both by 0.44 [−0.14, +1.01]
  at 10k and 0.00 [−0.55, +0.55] at 100k.
  No clear case for discarding known grades.
* The practice error rate among visible fits
  was 20.83%. The unverified library shared
  84.38% of definitions with the verified one.
  The original [verification comparison](traced-agreement-across-searches.md#checking-just-the-doubtful-lessons-fails-to-improve-learning)
  changed both channels. Here **checking
  both** gained 0.39 and 0.54 points over
  trust, below the average threshold. Checking
  prices alone passed it. Focus limited
  reviews there.
* Trust alone gained 10.28 and 5.41 points
  over fixed search. Randomly withholding
  25% of lessons reduced solves by 0.61 and
  0.47 points vs trust. At 100k trusting
  everything took 5.94% fewer executions than
  full feedback. Checking prices alone saved
  0.35%. These are deployment work measures.
  No end-to-end timing in this comparison.
* Reused ordinary 100k practice without
  feedback during search. Re-encoded the
  relevant solutions with each library.
  Reproduced the verified models, 100k
  decisions and grades, checked source
  exclusions and independently replayed
  each proposed answer. Random removal
  averaged before pairing by generating
  program on reused training exclusions.
  Registered in `5c06874d`.

See `checkpoints/learning-value-20261221/`
for `d28sl-results.json`, `d28sl-frozen.json`,
`d28sl-0-choices.json` and the corresponding
files for the other folds, `launch/d28slgrid.py`,
`launch/d28slscore.py`, `d28sl.log` and
`d28slscore.log`. 2026-12-30 Pacific.

## Before asking for a grade where it can change priorities

With limited feedback the goal is for the
student to make better decisions. [Active
label cleaning](https://www.nature.com/articles/s41467-022-28818-3)
motivates checking likely errors. [Gradient
embeddings](https://mlanthology.org/iclr/2020/ash2020iclr-deep/)
motivate including the size of an update.
A large but isolated gradient and an update
many mistakes reinforce may merit different
amounts of attention.

* Freeze the unverified library and the
  ordinary 100k practice as above. Start
  with a uniform 5% of visible fits per
  training complement. Regress error on
  the [early stopping features](../experiments/traced_fragments/stopping.py),
  log attempts, log executions and whether
  the answer came from a join. Standardize,
  use ridge 16, clip to [1%, 99%]. No
  grades except those requested in this
  fold. Request a further 20% using the
  estimated mistake probabilities p.
  Seeds 941201 through 941203.
* At the unverified empirical action
  frequencies, compute each lesson's price
  gradient G, using the standardized
  question and a constant coordinate for
  the marginal. The other factor is observed
  action counts minus expected counts on
  the same length. For the primary ranking,
  ask which checks would most reduce the
  expected squared norm of the gradient
  due to uncorrected errors. Assuming
  independent errors, the expected reduction
  from checking i alone is

      pᵢ (‖Gᵢ‖² + 2 ⟨Gᵢ, ∑ⱼ≠ᵢ pⱼ Gⱼ⟩).

  Zero out the already checked gradients.
  Compute scores once for the whole batch.
  Verify the expression by enumeration on
  small examples. This approximates the
  effect on the initial gradient only.
* Compare the diagonal term alone, estimated
  error alone, uncertainty p(1−p), longest
  paths by call count, a random continuation,
  pilot alone and the previous fully checked
  and trusted models. Also try weighting
  unchecked lessons by 1−p, after the pilot
  alone or with the primary ranking. Preserve
  each checked grade exactly. Refit prices
  with the usual objective. Use the same
  normalization as the unweighted fit on
  the retained set for the weighted arms.
* At 10k screen solves, wrong answers and
  execution work with the same exclusion,
  independent replay and averaging over seeds.
  Separately check how many actual errors
  the selectors removed and the remaining
  gradient. Advance a rule at least 0.35
  points over random or 0.50 over trust,
  with gains at 4+ vs trust, at least half
  a point fewer wrong than trust and at most
  5% extra executions over checked prices.
  Give priority to the proposed ranking,
  then the simpler qualifying rule with
  best average solve, preferring fewer
  grades within 0.10 points. Require a
  separate 100k check and paid comparison
  before a recommendation. No dev or test.
  Prefix `d28sm`, 2026-12-30 Pacific.

## Finding influential mistakes does not improve solving

![How many errors and how many new solves each review buys](../reports/learning-value-20261221/choosing-influential-grades.png)

**No selector passed the 10k screen.** Using
25.00% of the grades, the proposed ranking
by shared gradient direction found 36.68%
of the errors. It left 36.26% of the initial
squared gradient discrepancy. Asking randomly
found 24.33% of errors and left 66.05% of
the discrepancy. Yet the student solved
70.45% versus 70.77% for random, a difference
of −0.32 points [−0.75, +0.08]. The comparison
on 4+ was even at 52.86%.

* The simpler rule of asking about long
  paths after the pilot found 42.16% of
  errors and left only 24.00% of the
  discrepancy. Solves moved by −0.03 points
  [−0.53, +0.47] vs random and +0.26
  [−0.35, +0.88] vs trust. Errors on new
  problems were 16.20% vs 16.42% for random.
  The most useful checks for matching the
  **initial** gradient need not be the ones
  that change the ordering after fitting.
* The pilot alone used 5.00% and reached
  70.34%, both when trusting all other
  programs and with a fractional vote from
  their estimated reliability. All variants
  used the library from every submitted
  program. Full grade information for prices
  reached 71.31%. With the shared direction
  rule the gap to this was −0.86 points
  [−1.52, −0.21]. Leave all these review
  rules out of the solver.
* Used length in compressed actions without
  reads, and a success weight of exactly
  one on checked successes. For the grade
  predictor used the pilot for centering and
  all unlabelled features for scaling. Checked
  the gradient criterion by exhaustive
  enumeration on a small example. Recomputed
  every query set and fit, matched the prior
  controls and replayed the frozen programs.
  Averaged pilots before 95% intervals by
  generating source. No longer run or timing.
  Registration `d9f53e7a`. 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sm-results.json`, `d28sm-frozen.json`,
`d28sm-0-choices.json` and its counterparts,
`d28sm.log`, `d28smscore.log`, and under
`launch/` the code `d28smcore.py`, `d28smgrid.py`,
`d28smscore.py`, `d28slgrid.py` and `d28slscore.py`.
