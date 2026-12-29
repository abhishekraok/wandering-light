# Can programs learned outside a loop solve problems inside one?

## Before testing a hidden sequence of intermediate results

**Can the learner reuse a function when the request gives no
examples of that function?** Suppose the desired result is the sum
of an unknown transformation on each item. Each practice program
can propose a different hidden sequence. The final sum tests these
proposals even though no label says which item was right. Allow
the operation combining the results to be learned too.

[Solving an inferred map](traced-solving-inferred-questions.md#can-we-teach-the-same-solver-to-work-inside-a-loop)
used the output list itself as training examples. [Substituting
functions](traced-reusing-operation-contexts.md) looked inside
recurring code, and [learning updates](traced-learning-updates.md)
transferred a state transition. Here compose two independently
learned pieces of code with an explicit map in between. Search
can do this without having observed a trace through the loop.
[LambdaBeam](https://arxiv.org/abs/2306.02049) and
[AbstractBeam](https://arxiv.org/abs/2405.17514) motivate the
combination of higher-order synthesis with learned functions.

* First bound the opportunity on **training tune** using only
  verified trajectories from the full 100k plain practice pass,
  `tlu0-split.rows.jsonl`. Recover unary and binary functions
  by abstracting arguments from all visited subtrees. Keep
  up to 256 extra unary and binary scalar bodies per signature
  and 96 extra unary list functions for the final operation.
  Rank by support, then smaller patterns. Include the ordinary
  operations separately. Do not condition on the reference
  program, grade, source or name of a new request.
* Enumerate pointwise applications to a list of integers,
  with an optional shared input integer, an aligned second
  list, or an index. Also allow making a list by one original
  unary operation on an integer. Require the mapped results
  to be integers. Compare returning this sequence directly
  with applying **any** of the selected unary list operations
  to it. Count the latter as the hidden case. Do not require
  a predetermined summary such as sum or max.
* Save the proposals **before** opening grades. Rank shorter
  expanded solutions first within each route and each origin
  of the two operations. Keep at most eight per such group
  and request to limit duplicate grading. Require observable
  agreement in the bounded VM on the whole program. Check
  ordinary grades independently. Compare alternatives on
  the same requests, with the previously audited 10k and
  100k `d28d` policy using original features. Distinguish
  learned body, learned readout, original operations alone,
  submissions that could displace a correct answer, and
  when the reference found no answer at all. Report length
  4+ separately.
* This measures potential with perfect selection inside
  the generated set. It is not a bound on every loop in
  the language. Expect 1 point of headroom beyond the
  100k policy, including 0.5 from the hidden case beyond
  direct maps and 0.5 from learning beyond primitives.
  Require those together plus at least 0.3 points on
  unanswered requests or a point on 4+ before paying for
  live selection. No test or dev. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28e`. 2026-12-28 Pacific.
