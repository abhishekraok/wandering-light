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
