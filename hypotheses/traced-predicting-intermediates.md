# Can a learner foresee a useful intermediate calculation?

## Before predicting intermediate expressions, 2026-12-26 Pacific

Imagine that many old answers needed the sum of the
second input. A new problem might also become easy
given that value, even if its final computation has
never been seen. Can search teach us to create the
right extra input for each new question?

[Subgoal search](https://arxiv.org/abs/2108.11204)
generates states a few steps ahead.
[Execution decomposition](https://arxiv.org/abs/2307.13883)
models intermediate specifications. Here a prediction
is a **recipe** for new values using the current inputs.
The recipe can be selected without predicting the rest
of the answer. It applies to new input values too.
Unlike [reading a previous answer](traced-reusing-answers.md),
no related request is needed. Unlike [solving an inferred question](traced-solving-inferred-questions.md),
the step starts at the input and can be used in
different places, even more than once.

* Start from the [ungraded solver that makes functions
  callable at deployment](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
  Take its 25k practice submissions. Extract each proper
  subtree containing at least one operation and an
  input read. Keep the exact positions of the inputs.
  Count a recipe once per submission. Select the most
  frequent 256 with at least two observations, breaking
  ties lexically. Use an ordinary ridge estimate of the
  recipe distribution from the same question features
  and learner as for operation prices. No grades,
  source code, practice groups or references in the fit.
* For a new question restrict candidates to available
  input positions. Compare the best four ranked by
  the predictor to the four most frequent and the four
  cheapest according to the existing question-specific
  operation prices including input reads. Also measure
  the best single choice. A hit means an exact proper
  subtree in a correct program, after expanding learned
  functions. Report separately on programs absent in
  practice, 4+ and late answers found after 10k attempts.
  This measures predictability, not potential gains.
* Use archived 100k searches across excluded training
  groups and all orders for this diagnostic. Average
  over the correct answers in each population. Expect
  that grounded predictions will carry information even
  on novel programs. Advance if top four reach 10%
  on novel programs with at least three points more
  coverage than both controls, or five points more
  among late answers. Check position and call expansion
  by re-emitting programs or independent tree traversal.
* If so, add the selected values to the inputs of a
  live solver, substituting the expressions back into
  the submitted program. Compare at 10k and 100k on
  tune first against extra search and ordinary learned
  functions. Separate exact answers recalled directly
  from use inside larger programs. Charge prediction,
  execution and assembly. Register details before
  advancing. No dev or locked test. Prefix `lmx` in
  `checkpoints/learning-value-20261221/`.

## Operations already predict many of the useful calculations

**Keep the operation prices as the baseline.** Among
novel correct programs the learned ranking hits 26.84%
with four choices vs 28.45% for the existing prices.
The ranking does better on longer tasks but missed both
criteria. Skip the planned live test of hit prediction.

| Correct programs | Available | Learned, first | Learned, four | By frequency, four | Cheapest, four |
|---|---:|---:|---:|---:|---:|
| All | 60.84% | 12.14% | 27.49% | 13.77% | 28.14% |
| Absent in practice | 66.68% | 10.45% | 26.84% | 15.80% | 28.45% |
| 4+ | 74.40% | 14.75% | 32.86% | 16.55% | 28.57% |
| Found after 10k | 75.79% | 11.42% | 27.10% | 16.92% | 26.55% |
| Both late and absent | 75.60% | 11.64% | 27.07% | 16.69% | 26.51% |

Available means the learner's table includes a proper
subtree with a computation and an input. For novelty
expand local calls and put commutative children in a
fixed order. Different expressions can still have the
same meaning. The comparison can credit a prediction
already buried inside a single cheap call. Checked
independent expansion, no shared generating programs,
all archived models and grading audits. See
`launch/lmx.py`, `lmx-analysis.log` and
`lmx-results.json`. 2026-12-26 Pacific.

## Before measuring the price of the work predicted

The best possible shortcut for an expensive computation
may be worth more than several common cheap ones.
Distinguish operations a new input could actually
replace from ones already hidden inside an invention.
Use the same archived predictions, training and folds.

* Walk each correct answer **as searched**. At every
  proper subtree boundary, expand definitions to match
  each recipe. A matching subtree can cost just a
  single read (3) instead of the sum of its original
  operation prices and reads. Count every occurrence
  but never add the savings from nested occurrences.
  Divide total savings by that expression's total price,
  reconstructed from the policy. This measures a change
  in description length. Enumeration, discovery order,
  backward steps and generalization could all change
  in a live search.
* Filter each ranking to type-compatible reads using
  the direct parent of each input. Compare the same
  rankings and a fourth, estimated savings. Multiply
  the predicted probability by the price of the
  standalone primitive expression less a read. This
  ignores existing macro discounts. Use a fifth,
  frequency times savings, as a control. Require
  eligible recipes to involve an input, no access to
  the answer at selection. Measure best four and the
  possible savings with any recipes in the library.
* For novel and for late answers require at least 5%
  mean price savings and 20% **relative** improvement
  over every control for the same learned rule.
  Test estimated savings first, then learned probability.
  If this passes try the actual extra inputs on tune.
  No solve claim. See `lms` under the same directory.
  2026-12-26 Pacific.

## Expensive steps are harder to identify

**The candidate menu contains useful work. Choosing
it is difficult.** For late answers, substituting the
right calculations from the menu could save 20.70%
of the price of the recorded expression. The learned
predictions save 4.81%. No rule reached the cutoffs.
Stop predicting the extra inputs from the question alone.

| Correct programs | Frequency | Cheapest | Learned | Frequency × savings | Learned × savings | Whole menu |
|---|---:|---:|---:|---:|---:|---:|
| All | 4.78% | 6.87% | 6.85% | 3.63% | 6.53% | 18.48% |
| Absent | 5.77% | 7.80% | 7.52% | 4.36% | 6.86% | 21.36% |
| 4+ | 3.69% | 6.10% | 7.29% | 3.22% | 7.74% | 23.84% |
| Late | 4.55% | 3.97% | 4.81% | 3.77% | 4.56% | 20.70% |
| Late and absent | 4.52% | 3.96% | 4.78% | 3.73% | 4.52% | 20.63% |

Mean fraction of expression price saved. Whole menu
gives credit to every eligible recipe regardless of
the limit of four. No checks on the values the recipes
return yet. See `launch/lms.py`, `lms-analysis.log`
and `lms-results.json` in the same directory.
2026-12-26 Pacific.

## Before letting each computation show its results

Can running a calculation help it identify when to
offer its output? An [earlier predictor](traced-learning-input-dependencies.md#comparing-cheap-prices-inside-search)
adjusted priorities across the entire chart. Here
we select a small collection of calculations before
search, and learn from competing proposals on the same
problem. The program is one source of evidence and
the values it returns are another.

* Freeze the same practice data, predictions and
  price diagnostic as above. Shortlist up to 16
  grounded calculations by learned probability after
  the type check. Compute their results on shown
  examples. Remove failures, inconsistent types,
  constants, replays of existing inputs and exact
  target columns. A direct match is a different
  mechanism. Check the batched evaluator against
  individual calls, including failures.
* Fit one binary classifier shared across recipes to
  predict membership in the practice expression, using
  only each proposal's values and the displayed goals.
  Compare variation, equality patterns and the same
  relations as the existing solver. Include deviations
  from the average proposal. Use ridge logistic
  regression with penalty 16. No recipe identity or
  position. Teach from every practice submission with
  surviving proposals, including no matches.
* Reorder at test time by adding these log odds to
  the recipe score. Compare using the value scores
  alone, permuting them within each request and just
  filtering invalid proposals. Also compare to the
  first four under the old rankings. Hold out the
  generating programs as before. Prefer combined
  predictions, then values alone. Advance to a live
  test only for at least 5% savings on both absent
  and late answers, with at least 20% relative gains
  over filtering and the better earlier signal on
  both, and above shuffled values. This is a test
  of prediction only. Charge for learning and for
  the extra calculations before making any efficiency
  claim. Prefix `lmp`. No fresh dev or test searches.
  2026-12-26 Pacific.

## Seeing the results helps select work to reuse

**Try the selected inputs in search.** Among solutions
absent in practice, using the returned values as well
as the predicted recipes saved 11.35% of the expression
price, up from 7.84% with validity checks alone. Among
late answers the corresponding change was from 5.09%
to 7.10%. These are relative gains above 39% in both
cases. Knowing only the values worked nearly as well.

| Correct programs | Filter | Combined | Values alone | Shuffled | All surviving candidates |
|---|---:|---:|---:|---:|---:|
| All | 7.17% | 10.60% | 10.48% | 5.94% | 13.73% |
| Absent | 7.84% | 11.35% | 11.20% | 6.50% | 15.16% |
| 4+ | 7.77% | 11.89% | 11.74% | 7.08% | 16.96% |
| Late | 5.09% | 7.10% | 7.23% | 4.61% | 12.92% |
| Late and absent | 5.07% | 7.05% | 7.24% | 4.58% | 12.81% |

Both learners passed the price screen. Even the
values-only rule uses the learned shortlist. Across
practice and scoring, failures or inconsistent kinds
eliminated 5.52% of proposals, constants or unchanged
inputs another 6.61% and direct hits 0.75%. These
comparisons use independent calls to each recipe.
**No claim about timing or solves.** New inputs
also create extra combinations to search.

See `launch/lmpslow.py`, `launch/lms.py`,
`launch/variable_fit.py`, `lmp-serial.log` and
`lmp-reference.json`. 2026-12-26 Pacific.

## Before inserting a predicted result in a live search

A shortcut can shorten a good answer while making
it compete with many new bad ones. Use the [full
delayed solver](traced-retiring-functions.md#replacing-unused-operations-loses-answers-on-longer-searches)
from the menu comparison on tune. Refit the same
predictors on its visible submissions. Check the fast
probe against individual calls and the previous price
diagnostic. Count all learning and probing time
separately.

* Execute the same shortlist and apply the same
  exclusions. Select up to four different extra
  columns by the combined score. Also try the
  highest-scoring column alone. Compare both to
  ranking the survivors by the earlier recipe
  probabilities, by the value model alone and with
  value scores shuffled within the request. Fix
  prices from the original question. Make a new
  column as cheap to read as an original input.
  Replace every read in an answer with its actual
  expression before grading. Check expansion,
  work limits and independent grades.
* Compare at 10k and 100k with unmodified search,
  identical practice history. Prefer four then one.
  Screen on a half point gain on average with positive
  4+ overall, no loss above half a point at either
  limit and at least a quarter point vs filtering
  and vs shuffling. Test the combined score and then
  values alone. Require the solver to use the added
  inputs in new successes.
* For qualifying rules give unmodified search 10%,
  25%, 50%, 100% and repeated doubling until CPU
  and elapsed cover, charging all extra costs. If
  a positive solve difference remains, repeat on
  excluded training sources across folds and orders,
  requiring a source-paired positive 95% lower bound
  before advancing. No dev or locked test. Prefix
  `lml`. 2026-12-26 Pacific.

The fast evaluator has now reproduced every probe in
the earlier diagnostic, including failures. All fitted
arrays and price summaries in `lmp-results.json`
match `lmp-reference.json` exactly. See
`launch/lmp.py`, `launch/lmpbatch.py`,
`launch/lmp-src/probe.cpp` and `lmp-analysis.log`.
No live scoring on tune yet.

## The new inputs displace more solutions than they add

| Extra inputs | Ranking | 10k solved | 10k 4+ | 100k solved | 100k 4+ |
|---|---|---:|---:|---:|---:|
| None | Original | 69.42% | 55.75% | 72.51% | 62.83% |
| Up to four | Filter only | 64.60% | 46.90% | 71.13% | 58.41% |
| Up to four | Shuffle values | 63.57% | 46.02% | 70.45% | 60.18% |
| Up to four | Combined | 65.98% | 50.44% | 71.13% | 60.18% |
| Up to four | Values | 66.67% | 50.44% | 71.13% | 60.18% |
| Up to one | Filter only | 69.76% | 56.64% | 71.82% | 61.06% |
| Up to one | Shuffle values | 69.42% | 55.75% | 72.51% | 61.06% |
| Up to one | Combined | 69.76% | 57.52% | 71.82% | 61.95% |
| Up to one | Values | 70.10% | 58.41% | 71.82% | 61.95% |

The learner frequently used its proposed intermediate
computations. With four combined predictions at 10k,
52.23% of tune requests returned an answer that used
one. It gained correct answers on 2.41% of requests
and lost them on 5.84%. Even the promising single
value at 10k gained 2.41% and lost 1.72%, then
reversed at 100k. None passed, even before charging
7.71 CPU seconds and 2.27 elapsed to fit the
predictor. Stop here. The retrospective price of a
known solution omits all the other derivations that
would become cheap too.

The unmodified and zero-width paths reproduced the
original decisions. Independent checks covered
selection, substitution and grades. See
`launch/lmlfit.py`, `launch/lmlive.py`,
`launch/lmlgrid.py`, `lml-live.log` and
`lml-tune.json`. 2026-12-27 Pacific.
