# What can a solver learn to infer when it cannot undo an action?

## Before measuring the opportunity, 2026-12-25 Pacific

The [inverse learner](traced-learning-without-requests.md)
predicts an exact operand. Many operations lose information.
Try learning a key that narrows the search for an operand.
For an execution y = f(a,b), look for programs g and h such
that g(a) = h(y,b). Each result of h is a request for
**all** the available a with that key. Reject a proposal
unless f(a,b) really yields y on every example. Exact
inversion corresponds to an identity g. The same recipe
applies to a unary operation without b.

[Auto-Join](https://www.microsoft.com/en-us/research/publication/auto-join-joining-tables-leveraging-transformations/)
looks for transformations that enable equality joins.
[Forward and backward abstract interpretation](https://arxiv.org/abs/2304.10768)
can constrain a missing expression without identifying its
value. Here the representations are programs already in the
machine. Empirical agreement is fallible. A missed key can
lose a program. A constant key cannot save any work.

* First estimate potential from the earlier **mining** runs
  of the corrected teacher. Use the earliest verified solution
  in the existing harvest. Inline local definitions for the
  shared base operations. Inspect the last operation and
  each internal application, its arity and whether an exact
  inverse is available in either direction. Distinguish uses
  of diagonal rules with a repeated argument. Separately report
  the solutions found only after a training correction. This
  describes solved paths. It leaves the possible gain on
  unsolved tasks open.
* Discover pairs from task-free exploration as in the one-step
  learner. Start with a unary key g and a one-operation h, also
  allowing identity and projections. Use a second exploration
  seed to check transfer. Require both sides to vary, at least
  80% validation recovery, and a low collision rate on new
  arguments. Measure retained pair mass when crossing observed
  arguments with inferred requests, relative to testing all
  pairs. Exclude trivial restatements such as g = f for a
  unary operation. Test exact equality on separate draws too.
  Look at two-operation keys only when the first test finds
  useful variation and fails to cover common missing heads.
* Test coverage on the same training terms. How often can a
  missing last operation with no direct inverse be recovered
  on every shown input? Require evidence of at least 2% new
  overall coverage or 5% of the 4+ paths with a median 90%
  reduction in potential candidate pairs before investing in
  live indexing. Check that within-signature shuffling removes
  the gain. If promising, register a fixed-cost test against
  exact inversion, forward-only, shuffled keys and an unindexed
  retry. Charge key creation, indexing, verification and search.
  Never fit to tune or dev. Keep the locked test closed.

Private measurements in `checkpoints/learning-value-20261221/`
in the main checkout.

## Which steps lose information?

On the previously verified **mining** paths, 47.50% finish
with a word for which the self-generated menu includes a
compatible inverse direction. At 4+ this falls to 34.87%.
After a training counterexample the corresponding figure
is 37.25%. These are name and arity matches, with a diagonal
rule requiring identical bound subtrees. They can overstate
recovery on actual operands. Across all applications
including internal calls, 31.74% have a direction available.

A binary final application without a direction accounts for
24.32% of all verified paths, including 14.72% with a
nontrivial operand (a call with an input). At 4+ these are
20.04% and 16.76%. The most common missing **unary** heads at
4+ are sum (12.91%) and length (8.86%). Their outputs can
discard nearly all information about a required list. The
key experiment will exclude simply computing that same
function as its own key. A separate test will consider how
an agent can use these functions as goal predicates.

See `launch/keypaths.py`, `key-heads.json`,
`md-{first,second,third}.rows.jsonl` and `zdx.json`.
Use the earliest verified path. Expand each learned call
back to the operations known when it was learned. The
correction subset requires an actual earlier rejected fit.
