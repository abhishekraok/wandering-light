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

## Position reveals a hidden branch but arithmetic transfers better

![Exact recovery across collections](../reports/learning-value-20261221/combining-library-answers.png)

Run `d28sj` at `039899cd`. Reduce the equations
from the demonstrated answers by exact integer
elimination and back substitution. Every
retained equation reproduced practice. The
first independent columns in inventory order
are the paid quantities, after offering the
inputs for free. In the numeric arms also offer
the input length and a constant. Count a procedure
only when it reproduces every original reply on
all three challenge panels without fallback.

* On earlier text procedures, using whole
  symbols recovered 13.17% and splitting answers
  by position reached **15.61%** versus 12.20%
  for copies. In `p120`, at each position add
  the symbols returned by upper and lower case
  and subtract the input symbol. This recovers
  swap case on the tested alphabet, including
  digits. Similarly `s258` on the stack recovered
  an increment by combining conditional maps.
  With the wider demonstrations, every symbolic
  combination that decoded agreed. Some required
  fallback. On the later libraries even a perfect
  choice among the learned symbolic relations
  offers **0.00%**. The hypothesized gain fails.
* Combining scalars beat rescaling and shifting
  just one by 6.43, 3.06 and 2.44 points across
  the earlier libraries, then 2.40, 3.33 and
  2.78 points later. The matrices include
  dependencies on input length. The richer
  model can replace a donor used in a simpler
  successful formula and lose that solution.
  The reported gains are net of those losses.
* On the earlier numerical library, 1.02%
  of procedures silently failed somewhere
  with the numeric basis after wide practice
  versus 5.61% after short practice. For
  input `[208]`, a rule using a clipped value
  for `p180` returned −8 instead of 208.
  Symbolic cancellation for `p181` detected
  the inconsistent symbols and fell back.
  The numeric rule for it returned 8 instead
  of −208. On stack the 0.71% with silent
  failures all had an unavailable teacher reply
  on their first such case. Predicting a number
  still changes observable behavior. On the
  later collections numeric silent failures
  fell to 0.00% after wide practice.
* Restrict the same question to direct calls
  left by the [unary planner](traced-planning-shared-answers.md).
  Extra exact recovery from combining scalars
  over the single scalar control falls to
  2.14, 1.53 and 0.98 points of the earlier
  libraries, then 0.80, 1.67 and 0.00 later.
  This checks potential only. No composed
  replay, timing or new solve claim.

The useful choice of representation differed
by operation. A symbol is useful where two
procedures select complementary branches and
is also a check on arithmetic. A number
supports extrapolation to previously unseen
answers but can hide a changed branch.

Evidence in `checkpoints/learning-value-20261221/`
includes `d28sj-frozen.json` with all equations,
`d28sj-results.json` with error witnesses and
per-panel scores, and under `launch/` the code
`d28sjcore.py`, `d28sjgrid.py`, `d28sjscore.py`
and the earlier `d28ptgrid.py`, `d28ptscore.py`.
Run the grid and then score with argument
`d28sj` under the [usual limits](../docs/GUIDE.md#long-runs).
2026-12-30 Pacific.
