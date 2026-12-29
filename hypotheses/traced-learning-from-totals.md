# Can a solver discover a rule for each item from totals?

## Before searching over a hidden computation

[Learning from aggregate observations](https://arxiv.org/abs/2004.06316)
asks how to learn a rule for individuals when
only groups are labeled. Here a group is a
sequence and its label is the requested result.
A function learned elsewhere might solve part
of the problem even if we can never tell the
learner what that function should return.

The [indexed solver](traced-solving-inferred-questions.md)
can assign a target to each item. For a total,
evaluate local expressions in the contexts of
the items and keep their **whole columns**.
A distinction between two columns with the
same total can matter to the next operation.
Check a candidate's totals only when testing
for a solution. The problem of evaluating
expressions with local bindings also arises
in [bottom-up synthesis](https://web.eecs.umich.edu/~xwangsd/pubs/popl24.pdf).

* Start with the one-pass policy after ordinary
  100k search on tune and on excluded training
  sources. On the latter also start from the
  10% indexed reserve. Only attempt blanks with
  an integer answer and a list argument. Group
  items by the example they belong to. Try each
  distinct pattern of argument lengths. Give
  the local rule the scalar parameters, position
  and items aligned by position. Do not supply
  the answer, original list or a prefix of the
  target as an argument. Assemble an ordinary
  map and reduction at the end.
* Try sum, minimum, maximum and product in a
  shared forward search. Include empty example
  constraints. If a computation does not fit in
  the native panel, search on complete groups
  within the panel, then require exact agreement
  on every shown example. Require variation and
  a read of a local item or position. Report
  separately where an item was used. Check
  synthetic examples with hidden contributions,
  including an empty group, repeats, different
  partitions, varying parameters and an aligned
  second input. Compare with a direct evaluation
  of totals on the returned paths.
* Use 10k and 100k forward attempts per
  alignment. Transfer the action prices for the
  original question into the body. Compare fixed
  prices with and without the learned functions.
  Freeze visible candidates before independent
  replay. Retain up to eight matches per search,
  ordered by expression price, then encounter,
  with sum before other reductions. Score the
  first complete visible fit as well as perfect
  choice. Keep errors, absences and unsupported
  cases in the denominator. Incomplete runs
  remain unscored.
* Expect gains from a different search space
  even at fixed prices. Seek 0.25 points more
  solved overall or 0.75 points on 4+ over
  the indexed reserve, with at most 0.50 points
  more wrong overall, before a live timing
  comparison. For a learning benefit require
  improvement over the fixed primitive menu.
  If perfect selection alone adds at least 0.50
  points, test which information helps choose.
  These are opportunity screens. No dev or
  test. Artifacts in the main checkout under
  `checkpoints/learning-value-20261221/`,
  prefix `d28fe`. 2026-12-29 Pacific.
