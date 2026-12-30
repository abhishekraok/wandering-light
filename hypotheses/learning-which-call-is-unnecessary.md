# Can past calls reject a new program for free?

## Before trying a different example for each candidate

[Choosing one example per problem](traced-refining-examples.md#choosing-a-different-first-example-preserves-every-answer)
would save less than 10% even with an optimistic
selector. The useful example might be different
**for every attempted call**. The solver remembers
the answer on every previously observed argument
tuple. Suppose a candidate has unfamiliar arguments
on the first example, but on the third it invokes
a call that already returned a wrong value for
this goal. We already know the candidate cannot
finish the program. Can that observation eliminate
the need to execute it now?

* Replay the verified 100k practice job with
  learned types and early verification. Observe
  the [ordinary solver](../experiments/traced_fragments/search.cpp)
  without altering any decisions. Inspect the
  per-problem transition cache just before each
  forward screen. Record when some **other**
  example would establish failure to match. Check
  just the next example, all others and cached
  execution failures alone. The baseline
  already remembers every ordinary invocation
  up to the transition table limit.
  No searching for a new answer in this diagnostic.
* Count first-example cache misses and their
  interpreter fuel. A saved result must not be
  needed again. Count the initial opportunity,
  then debit misses whose result is used in
  other evaluations, including evidence used
  to avoid a second call. Debit forward consumers,
  known operands of backward steps and possibly
  matching complement queries as well. A known
  failure on another example can invalidate the
  entire expression. A wrong value alone can
  still be useful as an intermediate. Compare
  conservative debits with keeping the initial
  opportunity and ignoring all later queries.
  Log extra table probes.
* Require the ordinary programs, work and grades
  to reproduce exactly. Expect a cached witness
  to reach at least 10% of all executions and
  at least 5% after debits. If at least 5% of
  executions or fuel survives, check the learned
  solver on excluded training sources as well
  before investing in scheduling. Otherwise
  look for a way of saving many comparisons per
  lookup. Include the cost of learning, lookups
  and bookkeeping in any eventual speed claim.
  No dev or test. Prefix `d28sk`, 2026-12-30 Pacific.

## Cached counterexamples usually leave the call necessary

![Calls still avoidable after charging for later uses](../reports/learning-value-20261221/rejection-versus-reuse.png)

**Skip the per-candidate checks.** The
first comparison accounted for 26.05%
of all cache misses and 24.27% of interpreter
fuel. Trying the other examples in order
until the first cached mismatch initially
reached 5.57% of all misses. After the debits
it left **1.23%** and only **0.79%** of fuel.
Checking only the next example reached
0.59% and 0.36% respectively. Accepting only
cached execution failures left 0.27% and
0.40%. Even searching for a counterexample
would cost about 93 additional cache probes
per remaining execution avoided with the
full rule.

* Charge again whenever the ordinary solver
  looked up that same key, including repeated
  screens, or when it supplied the evidence
  for another skip. A surviving result of the
  right kind may still have a consumer. Charge
  when the layer and kind are promoted or
  used for known operands in backward search.
  Also charge on any complementary lookup
  compatible with the cached observation at
  its own position. Cached failures cannot
  supply a valid intermediate.
* These are conservative debits on the actual
  trace. They include consumers earlier in
  time or only potentially using a particular
  result. A real schedule could also change
  what enters the table. The original table
  never filled on a new first check. No
  estimated training speedup.
* Reproduced every ordinary decision, work
  counter and grade at 100k including an
  independent audit. Checked the nested
  debits per problem. The final opportunity
  misses the threshold for deployment. No
  dev or locked test. Registered at `85aada98`.
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28sk-results.json`, `d28sk-practice.json`,
`d28sk-practice.rows.jsonl`, `d28sk.log`,
`launch/d28skgrid.py`, `launch/d28skcreate.py`,
`launch/d28skwatch.hpp`, `launch/d28skentry.py`
and `launch/d28skcell.sh`.
