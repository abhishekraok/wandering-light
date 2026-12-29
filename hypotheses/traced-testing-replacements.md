# Can competing programs teach a learner how to test a replacement?

## Before asking for an example on which programs disagree

A program discovered by search becomes a teacher
when we try to replace it with a faster procedure.
It may be wrong on the original task. Here the goal
is to preserve what it actually computes, including
missing answers.

[Random tests](traced-learning-orders.md#random-validation-confuses-counting-with-presence)
missed some failures on rare symbols. A learner could
find a useful test by trying other ways to combine
the same evidence. This uses the idea of
[distinguishing inputs](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/10/program_synthesis_now.pdf#page=114).
Can it learn a wider set of replacements at the same
time? In particular let a procedure compete with
another even if the learner rarely uses the latter.

* Take the entire frozen population from
  [programs found in search](traced-learning-local-changes.md).
  Only answers to teacher queries are available.
  Try summarizing an input by combining responses
  to its individual items. Keep the first, keep
  the last, minimize or maximize the input or its
  response, add numbers or concatenate answers in
  either direction. Keep the earlier procedure for
  inferring a hidden priority if simple choices fail
  but an order is possible. Reject missing or
  inconsistent teachers. Include constants but no
  empty streams. Evaluate stack, Python numbers and
  text separately. No reference answers or dev.
* Query all individual symbols and the same initial
  random pairs and reversals as in the priority
  study. Drop contradicted models immediately. Order
  the priority rules before addition. For the
  surviving simple hypotheses, look for a pair
  generating the most disagreement, measured by the
  number of pairs of models that give different
  answers. Ask the teacher, reuse its response for
  all survivors and repeat. Break ties using a
  seeded permutation. Reserve up to eight pair
  queries, falling back to random ones if the
  survivors agree. Include a control with only
  random pairs and another repeating individual
  symbols in random order. All methods keep the
  same further checks on pairs and longer streams.
  Also measure choosing addition before priority.
* Freeze decisions on three shuffles, including the
  earlier seed, before auditing every ordered pair
  and fresh prefixes on ordinary, constant and
  alternating streams. Count any missing answer
  as a failure of an installed rule. Track questions,
  symbols, confirmed fraction of all procedures,
  correctness among replacements and disagreement
  with the original priority proposal. Retain
  unsuccessful teachers in every bill. Show results
  restricted to the old offers as well as all new
  ones. Only the tests on new procedures and fresh
  draws can inform generality. Pooled repetitions
  are sensitivity checks on the same population.
* I expect actively separating alternatives to beat
  random validation on correctness for text without
  losing confirmed coverage, and recovering the
  rejected counters by addition to improve coverage.
  For a live comparison require all installations
  to pass the audit on every draw and at least 10%
  confirmed coverage in a domain. If every method
  passes, prefer random validation. If only
  ordering the rules matters, try learning that
  ordering. If even active queries miss errors,
  investigate whether the class of alternative
  programs included the right behavior. Treat all
  finite checks as empirical. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28ed`. 2026-12-29 Pacific.
