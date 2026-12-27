# How much of a new solution is just one repair to an old one?

## Before measuring the distance to prior solutions

We can already [reuse an old implementation inside
a supplied program](traced-learning-from-callers.md#the-public-repair-solver-saves-both-time-and-errors).
In ordinary synthesis we have to find the surrounding
program. [Whole-answer replay and direct applications](traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
leave a measurable gain unexplained. Perhaps most of
the remaining programs are one change to a prior
answer. If so, cheaply testing a bank of recombinations
might substitute for more search.

Measure the structure of the actual correct answers
first. Executing an alternative program on fresh inputs
is a different question. A syntactically new answer
could still compute an old function. Do not use this
breakdown as a causal estimate of the need for a skill.

* Use the archived `arr` excluded training groups, 25k
  ungraded practice and 100k deployment, across orders.
  Compare learning functions and prices with learning
  prices only. For each order and fold compile the union
  of both students' earlier submissions from that fold.
  Include submissions regardless of whether they
  would generalize. Never consult hidden grades when building the
  bank. Verify the archive and the paired deployment.
* Expand functions through the definitions in force at
  the time. Canonicalize commutative children. First count
  intact old trees with input indices unchanged. Next
  allow any previously observed one- or two-argument
  pattern applied directly to input copies. This includes
  patterns the learned library did not retain.
* For each remaining tree, ask if a single change to a
  prior **complete** program can produce it. Allow
  replacing a proper subtree by another previously
  observed subtree, including copies. Also allow
  replacing a connected operation with one or two
  typed arguments by an old operation with the same
  interface. Use the library induction rules, retain
  the surrounding program and exact argument trees,
  and allow permuting the formal arguments of a binary
  function consistently. A marker can move to the
  other side of a commutative parent. The replacements
  and the original surrounding programs can come from
  different prior answers. Do not give the learner a
  privileged list of reusable parts or reject a pattern
  for being rare.
* Report the paired contribution of winners minus
  losses per category, keeping generating groups
  intact in the bootstrap. Report the decomposition
  on 4+ as well. Verify reconstruction on the positive
  matches and look for a short interpretable example.
  I expect at least half the remaining net gain after
  the first two categories to be explained by one
  replacement. If at least half of the **wins** remaining
  there come from one repair, screen the actual pool of
  recombinations on tune. Compare to the unmodified
  memory. Otherwise prioritize search over arbitrary
  recombinations. Either way keep the result distinct
  from [withdrawing one function](traced-need-for-an-invention.md).
  No dev or test.

Files under `checkpoints/learning-value-20261221/` in
the main checkout, prefix `rpa`. 2026-12-27 Pacific.
