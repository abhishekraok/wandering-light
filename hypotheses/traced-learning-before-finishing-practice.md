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
