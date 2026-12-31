# Can a learner ask for a different computation without new labels?

## Before challenging the first apparent solution

A program that passes the shown examples
supplies its own **negative goal**. On a
made-up input, ask for another program that
passes the same examples and disagrees with
that answer. There is no claim the first
answer is wrong. This is a method of finding
a second explanation. It adapts the idea of
[distinguishing inputs](https://people.eecs.berkeley.edu/~sseshia/pubdir/icse10-TR.pdf).
The [verification experiment](traced-asking-for-feedback.md#searching-with-the-failed-check-repairs-more-programs)
used a known failure and unlabelled checking
inputs. Here neither is available.

* Use the excluded training sources and the
  same policy learned from 20k practice as in
  [the forward price comparison](traced-rounding-search-prices.md).
  Reproduce first answers and ordinary menus
  at 10k and 50k. For any first program,
  including one that will eventually fail
  a test, generate probes from the shown
  inputs only using the [earlier changes to
  arguments and items](traced-behavioural-evidence.md).
  Try up to 32 edits to find up to four new
  inputs where the initial program returns
  one value. Keep the original question's
  prices. No hidden inputs, grades, source
  identifiers or descriptions for the decision.
* Use the first usable probe alone, then
  all available probes. For the latter, require
  disagreement on **at least one**. Add columns
  to distinguish intermediate results during
  a fresh forward search with the same cap.
  Compare filtering the ordinary proposals
  for that same disagreement, the next
  ordinary program, and keeping the original.
  All routes may retain up to 64 matches.
  Discard programs failing execution on the
  shown inputs or probes when checking a
  disagreement. On a missing second proposal
  keep the first. If there is no first proposal
  leave the search unchanged. Independently
  replay the expanded programs.
* Measure both wins and losses from **always**
  taking the first different program, the
  ceiling if the solver chose perfectly between
  them, and how often a new correct proposal
  exists beyond the entire ordinary menu.
  Never use the oracle to make a selection.
  Charge proposal attempts separately for
  any extra search. No timing claim.
* Predict more correct alternatives for a
  disjunction than one probe. At 10k require
  at least two points available over the first
  answer and one on longer programs for a study
  of learning which to keep. Before spending
  on an additional search require a further
  0.50 points of opportunity over filtering
  that same disagreement, with a positive
  lower paired 95% bound by source. Otherwise
  prefer filtering alone if it clears the first
  threshold. Check 50k for the direction.
  No tune, dev or test. Evidence in
  `checkpoints/learning-value-20261221/`,
  prefix `d28px`. 2026-12-30 Pacific.

## The next ordinary candidate offers more room to improve

![Wins, losses and proposal cost at the smaller budget](../reports/learning-value-20261221/search-for-disagreement.png)

**Drop the fresh search.** At 10k, asking for
disagreement on any edit adds just 0.19 points
[−0.05, 0.48] of opportunity over filtering
ordinary answers. Even choosing perfectly
between the first answer and this challenge
could add only 1.85 points overall. The next
ordinary program could add 2.14 points
[1.51, 2.85] for much less work. It is the only
alternative here reaching the opportunity targets
at 10k. These are ceilings on selection.

| At 10k | Always switch | Repair | Repair at 4+ | Spoil | Best of pair | Attempts |
|---|---:|---:|---:|---:|---:|---:|
| Keep first | 63.47% | 0% | 0% | 0% | 63.47% | 100% |
| Next ordinary | 59.28% | 2.14% | 1.26% | 6.33% | 65.61% | 138.69% |
| Filter on one | 57.96% | 1.22% | 0.98% | 6.72% | 64.69% | 272.57% |
| Filter on any | 52.70% | 1.66% | 1.54% | 12.42% | 65.12% | 256.65% |
| Search on one | 54.55% | 1.41% | 0.98% | 10.33% | 64.88% | 293.10% |
| Search on any | 48.03% | 1.85% | 1.54% | 17.29% | 65.32% | 269.92% |

* Each switch uses the earliest eligible
  alternative and defaults to keeping the first
  if none qualifies. Repair and spoil are shares
  of all requests in the column's population.
  The first program gives a usable probe on
  74.28% of all requests. Search on any edit
  adds correct proposals missing from the
  whole ordinary menu on 0.24% of requests.
  Against one edit it adds 0.44 points
  [0.05, 0.84]. Paired 95% intervals resample
  generating sources.
* At 50k first fit solves 69.02%. With the
  next ordinary program the ceiling is 71.36%,
  against 70.87% filtering on any edit and
  71.21% searching on any. The latter advantage
  is 0.34 points [0.05, 0.67]. On 4+ the
  opportunity is 1.26, 1.83 and 1.97 points
  respectively. A different prediction is a
  weak target by itself. [An actual failure](traced-asking-for-feedback.md#searching-with-the-failed-check-repairs-more-programs)
  gives a reason to prefer that difference.
* Attempts are relative to first fit. Include
  continued or fresh search through the first
  eligible program or exhaustion. The research
  run materialized longer menus for all controls.
  Even these prefix costs exclude probe generation,
  checking and any learned choice. [Earlier
  reranking](traced-behavioural-evidence.md#a-larger-first-search-wins-at-lower-cost)
  lost to a longer first search.

Registration `1f390a84`. Reproduced every
ordinary menu and original first program,
checked the modified solver with no extra
columns, froze all proposals and replayed edits,
shown fits and grades independently. See
`checkpoints/learning-value-20261221/` for
`d28px-frozen.json`, `d28px-results.json`,
`launch/d28pxgrid.py`, `launch/d28pxcore.py`
and `launch/d28pxscore.py`. The terminal
watcher exited early. The bounded worker
completed and the final manifest passed
verification. Training sources only.
2026-12-30 Pacific.

## Before staying in the first search after an answer

[Changing advice to challenge an early program](learning-which-answer-to-challenge.md#the-same-learner-seldom-corrects-itself-by-changing-advice)
left little room to choose. The next ordinary
match looked more useful in the smaller
forward search above. Does that opportunity
survive the current solver and the cost of
finding it? A close rival on a problem that
took very little work might need only a
correspondingly short continuation.

* Take the [combined 175k search with 100k
  practice](learning-how-to-read-search-memory.md#retrieval-loses-on-excluded-program-sources)
  on excluded training sources. Leave joins,
  decompositions, affine answers and misses
  unchanged. Rerun each initial forward success
  with the same model, early decision, order
  and charges. After finding it, retain the
  effect for future use if eligible, continue
  forward with the same state, and disable
  any future backward search. Honor the original
  forward limit, including any earlier join
  charges. Keep up to 16 matches including
  the first within a further 8192 attempts.
* Freeze proposals and validate the initial
  programs, costs, attempts and executions,
  the nesting of shorter continuations and the
  displayed examples. Replay independently.
  Use 32, 128, 512, 2048 and 8192 more attempts,
  and a relative rule that adds the attempts
  paid so far, clipped to 32 through 2048.
  Separate the first distinct program and
  the rest. Price a decision by the additional
  attempts within its cutoff. Measure actual
  executions when replaying the relative rule.
* On all requests and on 4+, report the
  opportunity to change a wrong submission
  into a correct one, and the risk of replacing
  a success with an error. These require knowing
  the grades. Also compare a choice using
  the exact conditional code length, the
  marginal, the learned early error prediction,
  and the ordinary second program. Use the same
  read charge, first on ties. No new labels
  for making a choice. Keep the original answer
  on missing evidence.
* Expect at least 1.50 points of room overall
  and 1 point on 4+ for at most 5% extra
  attempts on the relative rule. If this fails,
  try learning a selector only where at least
  one absolute cap meets the same requirements,
  or a fixed choice gains 0.50 points with
  positive paired 95% lower bound by source
  and better 4+. Compare to the smallest useful
  cap and longer first search at matched CPU
  and elapsed before any dev proposal. No
  tune, dev or locked test. Prefix `d28uk` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## A short continuation finds useful alternatives

![Extra work, repairs and risks on the same questions](../reports/learning-value-20261221/a-short-continuation.png)

**Try a selector at 128 and 512 extra attempts.**
At 128 at least one later answer fixes the
first mistake on 1.95% of requests [1.34%, 2.60%].
The solver would need to recognize those answers.
On 4.48% a later submission could spoil a
correct answer. Favoring the lowest predicted
error fixed 0.83% and spoiled 0.83%. The
initial solver got 77.20% right.

| Extra limit | Attempts added | Alternative | Could fix | Could fix at 4+ | Could spoil | Next answer solves | Risk rule solves |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.12% | 17.63% | 1.51% | 0.70% | 1.85% | 76.91% | 77.30% |
| 128 | 0.47% | 29.13% | 1.95% | 1.12% | 4.48% | 76.38% | 77.20% |
| 512 | 1.85% | 43.69% | 2.73% | 1.69% | 9.06% | 75.84% | 77.11% |
| 2,048 | 6.90% | 58.16% | 3.56% | 2.11% | 16.12% | 74.77% | 76.91% |
| 8,192 | 24.05% | 69.22% | 4.63% | 3.37% | 24.21% | 73.94% | 76.04% |
| Match first effort | 2.39% | 28.06% | 2.24% | 0.98% | 2.73% | 77.01% | 77.55% |

* Match first effort clips the additional allowance
  to 32 through 2,048. It used 2.57% more VM
  executions but narrowly missed the 4+ screen.
  Its risk rule gained 0.34 points [−0.29, +0.98],
  with zero change at 4+. Choosing by exact
  conditional cost gained at most 0.05 points
  across limits. The marginal also gained at
  most 0.05. No rule clears the solve target.
* The original forward solver supplied the
  answer on 83.73% of requests. The remaining
  results stayed fixed. All alternative
  percentages include these unchanged requests.
  The maximum allowance used 26.82% more VM
  calls. Smaller fixed budgets use the replayed
  attempt prefixes. Checking and selection
  costs are extra.
* Matched the original forward programs, charges
  and early choices. Independently ran the
  relative limit and reproduced every prefix.
  Regraded all retained programs including the
  first and unchanged ones. No visible mismatch.
  Registration `d57bd63b`. 2026-12-30 Pacific.

See `d28uk-frozen.json`, `d28uk-checked.json`,
`d28uk-results.json`, `launch/d28ukshadow.py`,
`launch/d28ukgrid.py`, `launch/d28ukgrade.py`
and `launch/d28ukscore.py` in
`checkpoints/learning-value-20261221/`.

## Before asking which inputs a program ignored

The [input-use learner](traced-learning-input-dependencies.md#strong-input-prediction-made-little-difference-to-search)
had trouble changing a whole search. Instead,
let it decide between already matching answers.
If both appear plausible, an answer that ignores
a required input may be an accidental match.
But the first search might have that same bias.
Try learning which dependencies are more typical
of **correct than incorrect** practice submissions.

* Use the continuations on excluded training
  sources at 128 and 512 extra attempts. Keep
  the shorter and relative limits as diagnostics.
  Each program has a binary vector marking
  every distinct read in its path. This is a
  syntactic approximation to dependence. Compare
  the variables with the true inputs and outputs
  on displayed examples only, as in the previous
  logistic fit. Use the original 100k practice
  submissions in each training complement. Fit
  one input-use predictor to successes, another
  to errors, giving each program equal weight
  and using penalty 16.
* Among the visible fits, maximize the difference
  in the two predicted log probabilities of that
  vector, assuming independent bits. This reduces
  to summing differences in logits over the
  variables used. Check that identity. Compare
  predicting use on successes alone, types only,
  shuffled training grades, reversing the order of
  variables at query time, simply preferring more
  variables, and the original first program.
  Break ties in favor of earlier proposals.
  Also try requiring log odds above one nat
  relative to the first before switching.
* Freeze before rejoining outcomes. Report
  actual gains and losses, switches, wrong
  answers and 4+, paired by source program.
  Also measure potential repairs and spoils
  among options with different dependencies.
  Attribute a preference to errors only if it
  beats positive evidence alone and the grade
  shuffle. Prefer simpler rules within 0.10
  points. Expect a gain concentrated on requests
  with more than one input. Require 0.50 points
  with positive lower bound and a positive
  4+ change at either primary limit before
  timing vs longer search. No extra query for
  training. No tune, dev or test. Prefix `d28ul`,
  2026-12-30 Pacific.

## Practice errors improve the preference but only reach a tie

![Using programs that read different sets of inputs](../reports/learning-value-20261221/choosing-by-ignored-inputs.png)

**Leave the first program in place.** At 128
extra attempts the contrast between input use
on successes and mistakes gained 0.44 points
over studying successes alone. It tied the
original solver [−0.39, +0.38]. At 512 the same
rule lost 0.54 points [−1.04, −0.05]. Both
gained 0.14 points at 4+.

| Choice | 128 solve | Fix | Spoil | 512 solve | 512 wrong |
|---|---:|---:|---:|---:|---:|
| First | 77.20% | 0.00% | 0.00% | 77.20% | 18.27% |
| Contrast | 77.20% | 0.39% | 0.39% | 76.67% | 18.80% |
| Require a margin | 77.16% | 0.10% | 0.15% | 76.96% | 18.51% |
| Successes alone | 76.77% | 0.24% | 0.68% | 75.65% | 19.82% |
| Type alone | 76.57% | 0.29% | 0.93% | 75.50% | 19.97% |
| Shuffle grades | 76.67% | 0.24% | 0.78% | 75.50% | 19.97% |
| Reverse positions | 76.52% | 0.44% | 1.12% | 75.21% | 20.26% |
| More reads | 76.77% | 0.24% | 0.68% | 75.01% | 20.46% |

* Fix and spoil use 128. Only 4.09% of
  requests offered a change of input set
  there. Perfect choice among the different
  sets could fix 0.88% overall, 1.31% on
  multiple inputs, 0.13% on a single input
  and 0.42% on 4+. At 512 the ceiling was
  1.22% overall and 0.84% at 4+.
* The contrast changed 1.56% at 128. At
  the exploratory 32 it gained 0.19 points
  [0.05, 0.40] with no 4+ change. Matching
  first effort gained 0.15 [−0.10, +0.39].
  Neither reaches the target. Verified the
  logit identity and froze choices before
  rejoining grades. Registration `ebbba2b2`.
  See `d28ul-frozen.json`, `d28ul-results.json`,
  `launch/variable_fit.py`, `launch/d28ulgrid.py`
  and `launch/d28ulscore.py` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Before learning the value of changing an answer

An [earlier preference model](traced-behavioural-evidence.md#fitting-a-preference-rule-on-disagreements)
learned from pairs with opposite grades.
Usually a change does nothing. A solver
might learn when a new program is more
likely to help if it sees the many harmless
changes as well. Also distinguish a good
direction of change from one with frequent
ties. This is a comparison between earlier
and later solutions to the **same** request.

* Repeat the continuation for the fixed
  100k practice teacher, using the same
  early verification and type probes. Keep
  up to 16 matches within 512 extra attempts,
  freezing before grading any alternatives.
  Reproduce the original decisions, charges,
  and the data in each student training
  complement. Discard any new candidate
  failing an independent replay of the visible
  pairs. The shared teacher has no learned
  weights. Exclude the scored sources throughout
  each fit. No tuning, dev or locked test.
* Compare each distinct option with the first.
  Use a regularized linear score of differences
  in base instruction counts, total and distinct
  instructions, input reads, program size and
  log search effort. Include the gap in search
  price and the log additional effort, with
  an intercept. Use no learned function names,
  task identity, hidden pairs or guesses from
  a model trained on the scoring requests.
  The order of arrival can matter.
* Fit a ridge predictor of the change in reward
  (correctness) including zeros, and a logistic
  model on decisions that change it. Compare
  multiplying the latter's signed preference
  by a separate logistic prediction of any
  change, ridge on decisive cases alone, order
  alone, program alone, omitting operation names,
  and shuffling the signed improvements. Use
  a unit of total weight per request split among
  its comparisons. Standardize inputs with a
  scale floor of 0.25. Use a penalty of 16 and
  a free intercept. Check linear and logistic
  solutions. Keep the earliest maximal score
  including the first at zero.
* Train and compare at matching extra attempt
  limits of 128 and 512 on excluded sources,
  with 32 and matching first effort up to
  512 as diagnostics. Check opportunities
  against the prior continuation and pair
  outcomes by source. Report the frequency
  of predicted improvements, actual repairs,
  spoils, longer solves and wrong answers.
  Expect including ties to help on 512. Take
  any method gaining at least 0.50 points at
  either primary limit with positive lower
  bound, positive 4+ and at most 0.25 points
  lost at the other to a full-cost comparison.
  Prefer simpler models within 0.10 points.
  Measure training and decision costs before
  any claim of speed. Prefix `d28um`,
  2026-12-30 Pacific.

## The selector trained on harmless changes switches too often

![How often each selector repairs or spoils a first answer](../reports/learning-value-20261221/when-changing-an-answer-matters.png)

**Keep the first answer.** At 512 additional
attempts, predicting the change directly
lost 2.97 points [−3.95, −2.06]. Predicting
the probability of a change and the direction
separately lost 0.93 [−1.56, −0.34]. No
selector beat the first answer at either
primary limit. At 128 the direct predictor
had more repairs, but they came with even
more spoils.

| Practice lesson | 128 solved | 512 solved | 512 wrong | Switch | Repair | Spoil |
|---|---:|---:|---:|---:|---:|---:|
| Keep first | 77.20% | 77.20% | 18.27% | 0.00% | 0.00% | 0.00% |
| Regression | 76.72% | 74.23% | 21.24% | 27.72% | 0.63% | 3.60% |
| Direction among changes | 76.91% | 76.18% | 19.29% | 12.37% | 0.58% | 1.61% |
| Chance and direction | 76.91% | 76.28% | 19.19% | 12.37% | 0.58% | 1.51% |
| Regression on changes | 76.86% | 75.50% | 19.97% | 19.00% | 0.54% | 2.24% |
| Order alone | 76.47% | 76.81% | 18.66% | 11.79% | 0.34% | 0.73% |
| Code alone | 76.72% | 74.43% | 20.27% | 27.33% | 0.73% | 3.51% |
| Drop instruction names | 75.99% | 74.91% | 20.56% | 21.33% | 0.39% | 2.68% |
| Shuffle changes | 76.13% | 75.94% | 19.53% | 28.25% | 0.93% | 2.19% |

* The last three columns use 512. At 4+
  the two-stage selector lost 0.42 points
  at 128 and 0.56 points at 512. At 512 in
  practice, only 10.33% of alternatives changed
  the grade when requests had equal weight.
  Of all comparisons 4.15% helped and 6.18%
  hurt. That balance can change with learning.
* Verified that the same practice programs and
  bills supplied each complement. Checked the
  continuations and regraded all choices,
  including exact replay of the initial
  decisions and failed early exits. Checked
  fit residuals, recomputed preferences from
  coefficients, and reproduced the earlier
  opportunity estimates. The exploratory
  relative rule here stops at 512. No timing
  warranted. Registration `a07650af`,
  2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28um-practice.json`, `d28um-practice-checked.json`,
`d28um-frozen.json` and `d28um-results.json`.
Under `launch/` see `d28umshadow.py`,
`d28umgrid.py`, `d28umgrade.py`,
`d28umcore.py`, `d28umpick.py` and
`d28umscore.py`.

## Before teaching the choice with a different search policy

A learner can see many useful changes when
another solver makes mistakes **it has already
learned to avoid**. Check that shift before
adding features to the judge. Hold out every
scored source from every policy and selection
decision, including the upstream teachers.

* Keep the same scored students and 175k
  programs. Train the judge on continuations
  of the first match within 8192 efforts on
  practice problems plus 128 or 512 more
  attempts. This is before the early backward
  check. Use only forward matches with this
  allowance, both for training and for switching
  answers. Keep later and other answers as they
  are. Verify the shortened student reproduces
  the eligible programs and costs.
* Compare the original fixed teacher, the
  very student to be served solving its own
  earlier practice problems, and a student
  trained **without** the program source it
  must produce alternatives for. For the latter
  train on one other fold at a time, still
  excluding the outer assessment fold.
  Rebuild each policy from the original
  verified lessons, with 96 inventions where
  possible. This last student has less training.
* Measure the opportunity for repair or
  regression and the probability of a good
  revision among revisions that change the
  grade. Keep weighting alternatives equally
  per request and distinguish that estimate
  from a perfect decision per task. Use the
  same direction-only logistic model as before
  and the two-stage and direct regressions.
  Include a transfer of just the class odds
  from each new teacher added to the fixed
  teacher's logit. Train controls for switching
  less often by requiring odds of two and four
  on the original predictor.
* Predict fewer repairs relative to spoils
  as the policy improves. Expect the separately
  trained student to predict this balance better
  than the in-sample one. Advance on a 0.50
  point gain over keeping the first answer with
  positive lower bound by source, positive 4+
  at either primary limit and no more than
  0.25 lost at the other. Check the simpler
  threshold before crediting the new teacher.
  Freeze before grade comparisons. Charge
  for teacher search and verification before
  any dev comparison. No tune or locked test.
  Prefix `d28un`, 2026-12-30 Pacific.

## The learner needs a different balance of repairs and spoils

![What fraction of changes improve the answer](../reports/learning-value-20261221/which-mistakes-survive-learning.png)

**Teaching on unfamiliar problems predicts
the balance better. Keep the first answer.**
When a change affected the grade at 512 extra
attempts, 38.98% of changes helped the original
solver and only 24.30% helped the served learner.
Revisiting familiar practice overshot in the
other direction. A learner trained on fewer
sources and tested on new ones was closer at
both limits.

| Solver producing lessons | Helpful at 128 | Helpful at 512 | Can repair at 512 | Can spoil at 512 |
|---|---:|---:|---:|---:|
| Original | 46.59% | 38.98% | 8.47% | 11.28% |
| Familiar sources | 22.70% | 14.75% | 4.55% | 24.99% |
| Unfamiliar sources | 33.92% | 27.20% | 7.18% | 20.05% |
| Served learner on new sources | 29.62% | 24.30% | 6.36% | 21.11% |

The first columns condition on a changed
grade with equal weight per request and per
distinct alternative within request. The
last columns ask whether *any* choice helps
or hurts among requests with alternatives.
Average the teachers over outer splits.
Pool the served learner's predictions.

| Training and decision | 128 solved | 512 solved | 512 wrong | 512 switched |
|---|---:|---:|---:|---:|
| Keep first | 77.20% | 77.20% | 18.27% | 0.00% |
| Original direction | 76.86% | 75.89% | 19.58% | 10.57% |
| Familiar direction | 77.11% | 76.96% | 18.51% | 1.32% |
| Unfamiliar direction | 77.25% | 77.06% | 18.41% | 3.36% |
| Original chance and direction | 76.91% | 75.74% | 19.73% | 10.57% |
| Familiar chance and direction | 77.11% | 77.01% | 18.46% | 1.32% |
| Unfamiliar chance and direction | 77.25% | 77.01% | 18.46% | 3.36% |
| Original regression | 76.33% | 74.18% | 21.29% | 26.30% |
| Familiar regression | 77.25% | 77.50% | 17.97% | 14.52% |
| Unfamiliar regression | 77.16% | 77.30% | 18.17% | 18.46% |
| Original with familiar odds | 77.06% | 77.16% | 18.31% | 0.44% |
| Original with unfamiliar odds | 77.06% | 76.57% | 18.90% | 3.36% |
| Original requiring twice the odds | 77.20% | 77.11% | 18.36% | 1.75% |
| Original requiring four times the odds | 77.11% | 77.16% | 18.31% | 0.44% |

* The table includes requests without a
  choice. The best gain, 0.29 points
  [−0.24, +0.83] for familiar regression,
  included +0.42 points on 4+. It missed
  the screen before charging for extra
  practice or any switching.
* Reproduced the initial programs, prices,
  attempts, executions and early alternatives
  on the served learner. The first invocation
  requested join refinement with no reserve
  and failed before producing evidence.
  Disabled the unused refinement for this
  forward prefix. Checked the complementary
  source sets, recomputed choices from
  coefficients and compared grades only
  after freezing. Registration `c8caa28f`,
  2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28un-same-*-frozen.json`,
`d28un-part-*-frozen.json`,
`d28un-checked.json`, `d28un-frozen.json`
and `d28un-results.json`. Under `launch/`
see `d28unshadow.py`, `d28ungrid.py` (failed),
`d28unfix.py`, `d28ungrade.py`,
`d28unpick.py` and `d28unscore.py`.
