# Can the solver learn reusable edits from its own corrections?

## Before comparing repairs, 2026-12-25 Pacific

A wrong program can be a useful state for learning. When
a [training counterexample](traced-counterexample-teacher.md)
leads to a new verified solution, we observe an edit. The
solver has a program, a requested behavior and a change
that brought it closer. Can a new request borrow the **change**
even if the accepted answer has never been seen before?
[Getafix](https://software-lab.org/publications/oopsla2019_Getafix.pdf)
generalizes paired changes to trees and
[Synthesize, Execute and Debug](https://arxiv.org/abs/2007.08095)
learns to edit candidate programs. Here even the rejected
answer already fits all the visible pairs. The fresh solver
has to decide whether any change is warranted.

[Trying same-arity substitutions](traced-alternative-fragments.md)
had too low an upper bound. The [preference learner](traced-relative-feedback.md)
changed the initial action prices. Try representing an edit
directly as a reusable function of the first proposed program
and the existing inputs, so it can grow or shrink a solution.

* First characterize repairs already paid for in the mining
  pass of the corrected student. Use `ce-challenge` in
  `checkpoints/traced-open-20261220/` with the original
  vocabulary. Match the first and separately the last
  rejected answer to the verified one. Within a tree,
  factor out parents and siblings left unchanged. Record
  whether the replacement keeps the old expression as
  a subtree, adds or changes inputs, changes only one
  operation, or shares no computation. Measure how many
  repairs are needed relative to all mining requests.
* Test for recurrent changes. Replace exact copies of old
  subtrees in the new expression by references to their
  locations. First require the same old root, then drop
  this restriction. Treat new input reads as arguments of
  the edit. Include whole-program recall, input-renamed
  program recall and a control with unrelated before and
  after states. Count a pattern as reusable only if observed
  outside the generating source. This diagnostic uses all
  the mining data, with a shared upstream teacher. It is
  a measure of support for the recorded edit and can miss
  alternative correct solutions.
* Predict that adding a wrapper to an existing expression
  is common. Require repeatable changes for at least 20%
  of corrections and an advantage over the broken pairing
  or whole-program recall to implement a proposer. If that
  fails, measure what a learner could generate by applying
  simple edits to successful programs and observing which
  changes are invisible on a subset of examples. Require
  at least three points of verified headroom on tune and
  on excluded sources before fitting any chooser. Actual
  improvement requires a point overall at covered cost,
  positive on 4+ and at most half a point lost at the
  second cap (10k and 50k). Count fitting, proposing and
  replay. Use no extra pairs or grades at deployment.
  Train nothing on tune, dev or the locked test.

Logs and pilot code belong in
`checkpoints/learning-value-20261221/` of the main checkout.

## Repeated edits in the current solver, 2026-12-25 Pacific

**24.84% of the changes from the first rejected answer
to the eventual solution appear in another source.**
These edits can refer to the old expression and its inputs.
Replacing the old program by a wrong answer to a different
request reduces reuse to 4.07%. Recall of an entire accepted
program, even with input renaming, is 13.73%.

| Which rejected answer | Same accepted program | Allow input renaming | Same edit and old root | Same edit | Same edit with no renamed program |
|---|---:|---:|---:|---:|---:|
| First | 9.80% | 13.73% | 15.69% | 24.84% | 15.03% |
| Last | 9.80% | 13.73% | 14.38% | 24.18% | 13.07% |
| Unrelated first | 9.80% | 13.73% | 0.11% | 4.07% | 0.05% |
| Unrelated last | 9.80% | 13.73% | 0.05% | 3.77% | 0.04% |

Wrapping the old expression accounts for 29.41% of
first-answer edits, or 14.38% when requiring that expression
to do more than read an input. A new input is read in
37.25%. Changing a single operation or input accounts
for 15.69%. The two trees have no identical non-read
subtree in 75.82%. Matching a pattern tells us neither
where to apply it nor which new input to bind.

The earlier challenge focused on outstanding requests.
The verified corrections constitute 23.87% of that
pass and 7.45% of the full mining stream. The table
conditions on those corrections only. It does not count
them as new solves. The control permutes the rejected
answers across sources, pairing each result with an
unrelated guess. The first reader expected a newer
metadata flag. Reading the original teacher's challenge
mode from its recorded arguments fixed it before analysis.
See `launch/editstudy.py`, `es-summary.log`, `es-second.log`
and `es-summary.json`.

### Before testing on new requests

Attempt to capture an earlier edit at any node of a
newly submitted solution. Use the templates from both
the first and last rejected answers. Bind all required
old subtrees by position and try distinct available
reads for the new variables. Test matching the old
root, allowing any root, permuting parents and trying
the earlier solutions with input renaming. First use
the existing 50k [first fits](traced-behavioural-evidence.md)
on tune and on held-out mining groups. Build every edit
bank using only the corresponding challenge inside
the training fold. Confirm disjoint sources, common
operation bodies and parity on unmodified returns.
Check every candidate on shown pairs, then grade
survivors separately. Limit the offline screen to
8192 proposals per request and 64 alternatives per
method, reporting any truncation or failed replays.
Require the original three-point potential improvement
on both splits. A replacement when the existing solver
was correct measures risk.
