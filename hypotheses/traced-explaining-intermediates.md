# If an intermediate were a goal, would the learner compute it this way?

## Before pricing a split inside an answer

An intermediate value in a candidate solution
defines another programming problem. Treat the
calculation up to that point as an answer to
this smaller problem. Would the same learner
be likely to choose it? Give the computed value
to the remaining expression as another input
and ask a second time. A solution may be easy
to understand in parts even if its steps are
hard to predict from the original request.

[Redirecting search to an inferred subgoal](traced-solving-inferred-questions.md#changing-the-question-loses-to-continuing-the-original-search)
changed which programs the solver found.
[Recognizing a program on new inputs](traced-behavioural-evidence.md#would-the-solver-recognize-the-answer-again)
needed extra probes. Here ask about the
structure of existing solutions on the visible
examples alone. No second solver, additional
teacher queries or training of a judge.

* Use the [same frozen 50k alternatives](traced-regularizing-by-computation.md)
  on excluded training sources, with tune
  reported separately. Keep the first eight
  visible fits within 4,096 attempts of the
  first. Repeat at 512. Use the actual policy
  from the corresponding search. Never drop
  a request. On an unreplayable choice or a
  failure to recover the tree, keep the first.
* Replay the calculation for each candidate.
  Each proper subtree containing an operation
  and reading an input is a possible cut if
  it produces a varying column different from
  the target and a raw input. Keep the learned
  functions as units. Score the operations
  in that subtree with the intermediate as
  target. Score the rest with that column added
  to the inputs. Use changes in conditional
  log probabilities of operations relative
  to the original question. Do not change
  input read costs. Score the same computations
  independently of their original search order.
* Start from negative half the actual search
  price. Add the log mean likelihood ratio
  over the possible cuts, giving half of the
  mass to leaving the statement intact and
  dividing the rest equally among cuts. If
  no cut applies, use no adjustment. Compare
  repricing just the producer, just the
  consumer and taking the best cut alone.
  As a control, rotate the intermediate
  among displayed rows before repricing
  either side. This preserves its marginal
  distribution but can break the relationship.
  Freeze scores before joining the grades.
* Predict a quarter point improvement in
  solves for the two-sided score on excluded
  sources at the wider window. Require this,
  a lead over rotating values, positive change
  on 4+ and no loss at the narrower window
  to consider timing it. Measure opportunity
  and mistakes as well. A selection gain may
  still be too small to pay for collecting
  alternatives. No dev or test.
  Prefix `d28gc` in the main checkout's
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Scoring each part separately changes the answer more often than the outcome

![Recoveries and losses from cutting solutions into two questions](../reports/learning-value-20261221/explaining-intermediates.png)

**Keep the first fit.** The adjustment for
both parts changed 12.13% of programs on
excluded training sources. It repaired 0.34%
and spoiled 0.63% of requests, a change
of −0.29 points [−0.73, +0.14]. It also
trailed rotating the values by 0.19 points
[−0.50, +0.10]. The intervals pair requests
by source.

| Score | Solved | 4+ | Wrong | Short window | Tune | Short tune |
|---|---:|---:|---:|---:|---:|---:|
| First fit | 75.69% | 60.96% | 16.46% | 75.69% | 73.88% | 73.88% |
| Both parts | 75.40% | 60.53% | 16.76% | 75.55% | 73.54% | 73.88% |
| Producer | 75.65% | 60.67% | 16.51% | 75.65% | 73.88% | 73.88% |
| Consumer | 75.30% | 60.53% | 16.85% | 75.40% | 73.88% | 73.88% |
| Best split | 75.40% | 60.53% | 16.76% | 75.60% | 73.88% | 73.88% |
| Rotated | 75.60% | 60.96% | 16.56% | 75.69% | 73.20% | 73.54% |

* The wider window offered a choice on
  65.17% of excluded requests. On 21.82%
  some candidates passed grading and some
  failed. A cut was available for 95.31% of
  this mixed group. Perfect selection could
  reach 79.44% overall. Scoring the first
  passing and failing programs head to head,
  splitting got 81.25% right with half credit
  for ties. Original cost got 82.14%.
* Verified 100% of the choices with multiple
  options. Reused whole-program replay from
  [the execution study](traced-regularizing-by-computation.md)
  and checked that the tree for each option
  expanded to the submitted program and
  reproduced the visible outputs. Used the
  original unrounded probabilities for score
  changes. Best split can incur a penalty.
  Allowing it to skip a split also got 75.40%.
  No timing or dev run.
* Registration `30d7f467`. See `d28gc-frozen.json`,
  `d28gc-results.json`, `launch/d28gcgrid.py`
  and `launch/d28gcscore.py`. 2026-12-29 Pacific.
