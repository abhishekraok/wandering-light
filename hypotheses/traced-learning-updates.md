# Can a learner turn an answer into a rule for updating it?

## Before learning from prefixes, 2026-12-27 Pacific

If a function computes a result on an entire list,
it can make its own lessons. Given the answer so far
and the next item, what should the answer be now?
An update can be cheaper than doing all the work
again. It can also be useful with a different
initial value, on another list or inside another
program.

This follows the question of [synthesizing online
algorithms from batch programs](https://arxiv.org/abs/2404.04743).
Here use only the behavior of algorithms discovered
through search. The output is the only state initially.
We can detect when this is insufficient by seeing
the same state and item lead to different results.
The [earlier elementwise study](traced-solving-inferred-questions.md)
extracted examples for separate items of a requested
list. This question concerns the dependence across
items in a program the learner already has.

* Use all distinct submitted program bodies taking
  one list of integers in order zero of ungraded
  25k practice. Add the final inventions taking a
  list. Use no grades, hidden examples or reference
  programs. Test on randomly generated integer
  streams. Start with the result on the first
  item and learn transitions from then on. Keep
  programs defined over all nonempty prefixes on
  at least eight training streams, with a stable
  state type, varying outputs and no contradictions
  among the examples. Separate ignoring the new
  item or the old state. Report both distinct
  programs and distinct observed behaviors.
* Use 64 streams of length eight with items uniform
  from −6 to 6. Draw independent streams of the
  same length, then length 16 with items from −12
  to 12. Use the original solver to [learn from
  examples](traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
  under 25k per task. Try direct, count and count
  with calls. Present one representative per
  distinct training behavior. No names, code
  inspection or teacher action frequencies in the
  pupil. Check every learned update in a **free
  rollout**, feeding its own answer into the next
  step, on every complete stream, requiring at
  least eight usable streams per panel. Also look
  for a direct call from the original vocabulary,
  allowing arguments in either order or repeated.
  Include returning either argument without a call.
* I expect the output alone to fail on some common
  functions, and single calls to explain many
  successes. Look for at least 10% of distinct
  varying behaviors passing both new panels with
  updates depending on state and item, beyond any
  matching direct call. Check computational cost
  across prefixes if there are such successes.
  An empirical update need not agree everywhere.
* Separately screen potential use in **new** search
  by trying folds with different starting states.
  Include all basic binary calls even if no
  nontrivial update is found. Freeze that check
  separately before searching training tune. No
  dev or test. Prefix `ufx` under
  `checkpoints/learning-value-20261221/`.
