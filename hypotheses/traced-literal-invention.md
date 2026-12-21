# Can search teach the solver to invent values outside its vocabulary?

## 2026-12-20 Pacific, before fitting

The [learned functions](traced-open-search.md) compress expressions
already encountered during successful searches. They preserve
literal values. The chart discards nontrivial constant-valued
intermediates, so an unseen literal may require a long workaround.
Can the learner infer a *new* number from the examples by transferring
how it used familiar numbers?

Treat a constant as a hole in a small program. This follows
[Learning to Infer Program Sketches](https://people.csail.mit.edu/asolar/papers/NyeHTS19.pdf)
and [Synthesising Programs with Non-trivial Constants](https://link.springer.com/article/10.1007/s10817-023-09664-4).
The hypothesis is about transfer to new arguments of existing
functions. No special values chosen from the test or dev problems,
no task-specific macros. The proposals see only the shown stacks.

- Generate possible parameters from relations that hold across
  examples. Use arithmetic differences, ratios, affine maps,
  integer floor intervals and remainders. Compare integer arguments,
  scalar list summaries and output values or lengths. Include
  values at fixed positions of a list. Compile each selected
  number to ordinary mark-28 operations by repeated doubling.
  All proposals and checks run on the solve clock. Charge a
  logical probe per attempted relation over a column. Compare
  at equal time and CPU in addition to remaining attempts.
- Fit a pooled logistic score to predict which numeric literals
  occur in the original verified training searches. Share features
  across literal values, including evidence from the above relations.
  Compare a simple fixed order with the same proposals, and
  optionally a small task-independent vocabulary from mining
  evidence. Compare inserting new constants alone with also using
  the evidence to promote familiar candidates. Give new values
  cost 6 or 10 in the fixed control. Try up to 4 or 12 per problem.
  Test a simpler, fixed alternative adding just the next integers.
- A second option, if missing parameters look useful, is to learn
  from where the expanded search succeeds. Replay the solver on
  mining groups with an enlarged vocabulary. Learn which
  constants are worth keeping and how to price them or their
  parent contexts. Compare to the same search with fixed new
  literal costs. Check if extra solves transfer to new groups.

Start with the existing **delayed** search, extended functions
(`verified96.npz`), lifted operations and 10% joins. Use the
training tune groups at 10k, 50k and a separate 20 ms clock with
50k ceiling. Compare the additional work to a larger cap on the
original solver if needed. Predict at least +1.5 percentage points
on ordinary solve rate at one matched cost without losing at the
other deterministic cap. Inspect which gains truly require new
values and which fit the shown examples spuriously. Require ≥1
additional point or 10% extra savings without a loss to credit
the new learning over simpler proposals. Check the best method
on source groups excluded from fitting or a held-out source
before deciding on dev. Freeze the comparison before any dev
read. No locked test. All artifacts, including pilot code, under
`checkpoints/traced-open-20261220/` in the main checkout.
