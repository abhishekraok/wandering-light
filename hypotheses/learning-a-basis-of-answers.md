# Can several old answers replace a computation?

## Before learning exact relations across programs

After storing solutions, learn which of them
can be recovered by combining other replies.
The [previous planner](traced-planning-shared-answers.md)
could transform one reply at a time. It needed
a vocabulary of operations. Here a procedure
can be anonymous and so can its answers. For
instance let A and B be sequences, C the one
selected by some unknown rule, and D the other.
Writing each distinct answer as a distinct unit
vector, D = A + B − C. This works even with
ties and even for answers never seen in practice.
It can recover a branch without learning the
original condition.

Like [Daikon](https://plse.cs.washington.edu/daikon/pubs/daikon-tool-scp2007-abstract.html)
we infer properties of observed executions.
Here we want to skip future executions. Unlike
the [shared states](traced-learning-predictive-state.md)
we need no update rule and we can test complete
sequences as well as numbers.

* Use the same anonymous procedures, practice
  queries and input representations as the
  earlier planner on each of the two inventories
  and three machines. Fit on the wider panel,
  check the shorter one separately. No names
  or code. As before only try replacing routines
  with varying, always defined practice replies.
  Preserve the declared output types, comparing
  sequences as tuples of typed elements.
* Compare copying a previous column, combining
  whole answers as above, and combining tokens
  with their positions and a separate symbol
  for length. Keep integers as single symbols.
  Give these methods the input itself for free.
  Also try treating integer replies as numbers
  with a constant intercept and input length
  available, comparing against an affine map
  of just one quantity. Check how much survives
  on top of the previous planner by considering
  its direct calls separately. Do not count
  algebraic substitutions on those calls as a
  working combined planner without replay.
* Process columns in inventory order, free
  columns first. Keep a column if it increases
  the rank. Otherwise express it as a rational
  linear combination of retained columns. Check
  exact reconstruction on practice and a small
  example requiring three donors. This minimizes
  original calls within the linear model on
  the practice table. It says nothing about
  runtime or correctness on new requests.
* On fresh inputs with similar and expanded
  alphabets use the previous planner's checks,
  excluding practice. Also check longer inputs.
  If a combination fails to decode to exactly
  one legal reply, call the original. Report
  silent errors separately. Count the fraction
  of the inventory replaced correctly on every
  challenge, including the share beyond copying
  or a single affine transformation. Use the same
  denominator even when a method only handles
  scalars. Freeze the relations before challenge.
* Predict that combining symbols gains at least
  five percentage points over copies on a machine
  in both inventories. Seek no silent errors
  before pursuing timing. A useful numeric effect
  alone would motivate learning when to expose
  arithmetic structure. These are operating costs
  of learned programs, separate from solve rate.
  No dev or test. Prefix `d28sj`, 2026-12-30 Pacific.
