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
