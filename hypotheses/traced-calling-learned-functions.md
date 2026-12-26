# Do new functions have to accept intermediate results?

## Before restricting where calls are allowed, 2026-12-26 Pacific

The [replay audit](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
shows that a learned function and a primitive often appear
together on a successful path. That could happen if learning
just provided new input features, such as a list length.
A reusable function can also operate on an answer built
during search, as in `double(min(a,b))`. Is that ability
worth its cost? [Rebinding old expressions](traced-program-rebinding.md)
tested a separate lookup graph. Here change only the
legal calls in ordinary search.

* Freeze the delayed learner after its 25k ungraded
  practice. The learner with no functions had the same
  experience. Use all training folds and presentation
  orders at 100k on excluded sources. Keep every learned
  definition, price and execution rule fixed when changing
  the allowed calls.
* **Inputs** allows a learned operation only on reads
  of the original inputs. **Last** allows it on any
  arguments, but no other forward operation may use
  its output. It can still be the input to the final
  backward join. **Both** imposes both restrictions.
  **No adjacent calls** forbids just one learned
  operation immediately taking another as input.
  A primitive in between remains legal. Use the pair
  restrictions supported by the [existing solver](../experiments/traced_fragments/search.cpp)
  and its usual limit on attempts after filtering.
  Discovered joins only use primitive operations.
  Check the actual returned paths against each rule.
* Include full and price-only references. Compare
  programs, attempts, executions and grades with the
  earlier launches. Independently grade new submissions.
  Report calls on computed arguments and uses by
  later forward operations among correct answers. A
  removed path can have an alternative derivation, so
  estimate effects by running search again. Check the
  interaction of the two restrictions.
* Primary prediction is that **full** beats **inputs**,
  with a positive source-paired 95% lower bound at equal
  and covered cost and better 4+ at covered cost.
  I expect little loss on forbidding directly adjacent
  calls. For a simpler restricted learner to win require
  the same improvement over full in reverse, or at least
  10% savings on each clock with a lower bound above
  −0.50 points. Track wrong answers and 4+ too.
* Include the recorded cost of preparation and fitting,
  mask construction, fresh deployments and grading.
  Sum folds before taking medians over orders, rotate
  launch order and report sensitivity to order. For
  comparisons to full, give the cheaper side 10%, 25%,
  50%, 100% then doubling more search up to the first
  cap covering both CPU and elapsed. If the clocks
  disagree cover in both directions. No dev or locked
  test. Prefix `edge` in `checkpoints/learning-value-20261221/`.
