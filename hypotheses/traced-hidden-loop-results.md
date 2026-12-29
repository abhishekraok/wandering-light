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

## Potential is concentrated on apparent solutions

| Tune reference | Solved | Potential gain | Needs a readout | Needs learning | Gain on misses | Prefer shortest loop whenever it fits |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 71.82% | 4.47 | 3.78 | 3.09 | 1.03 | 66.32% |
| 10k, length 4+ | 61.06% | 4.42 | 3.54 | 2.65 | 1.77 | 57.52% |
| 100k | 74.91% | 3.78 | 3.44 | 3.09 | 0.34 | 68.04% |
| 100k, length 4+ | 67.26% | 2.65 | 2.65 | 2.65 | 0.00 | 61.06% |

Gains in **percentage points with perfect choice** in the retained
proposal set. The new programs matched visible examples on 56.36%
of requests and included a verified answer on 45.70%. At 100k
the additional answers included 1.03 points where all recoveries
used a learned body and 2.41 where all used a learned readout.
These can overlap. The only successful new routes on 4+ used
both a readout and some learning. On 27.49% overall a wrong
loop could replace a right 100k answer. Selecting the shortest
loop and using it only on misses gained 0.34 points.

This passes the opportunity threshold. It says nothing yet
about **needing a loop**. A learned function may work by itself
or ignore part of a computation. The diagnostic search was far
too expensive to deploy. Independently replayed the old answers
and all retained proposals. All reported matches fit the shown
examples. Expanded-code checks covered shared, indexed, aligned
and plain maps. See `d28e-offers.json`, `d28e-grade.json`,
`launch/{d28e,d28eval,lmpbatch}.py` and `launch/lmp-src/probe.cpp`.

## Before deleting the loop and trying a chooser

* Use the identical dictionary and visible inputs. Try the
  readout on the original sequence alone, including sequences
  computed by one original unary operation on a number. Also
  allow one ordinary primitive or learned function on compatible
  raw inputs, with or without one further unary operation.
  This stronger control already has the primitive maps. No
  extra mapping of learned functions. Check all new fits on
  visible examples before evaluating grades. Retain the shortest
  eight in each group of route and origin as before.
* Describe which gains remain outside this control, including
  on 4+, and separate the control's own contribution. Enough
  to design a specialized loop search would be at least half
  a point exclusive at 100k and a positive contribution at 4+.
  Otherwise pursue direct recombination if it has that much
  room of its own.
* Compare a simple chooser on the cached candidates, separately
  for each pool and their union. Take its shortest verified-visible
  program on a miss. Overrule an earlier answer only for a
  program **strictly shorter** in expanded length. Also try
  at most 75% or 50% as long, retaining the old program on ties,
  and only filling misses. Break candidate ties by their recorded
  path, direct pool first. Compare to allowing only the original
  primitives in each pool. Measure solves, length 4+, wrong and
  paired 95% intervals resampling sources on training tune only.
  This is an exploratory choice informed by the shorter programs
  at successful rescues. Require half a point on average at 10k
  and 100k, neither cap negative, a positive change on 4+ and
  no more than half a point more wrong at 100k before a live
  implementation. Check cost in the next step. Prefix `d28f`.
  2026-12-28 Pacific.
