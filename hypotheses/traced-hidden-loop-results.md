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

## The benefit of filling a miss comes from ordinary operations

![Two proposal sets and three selection rules](../reports/learning-value-20261221/hidden-sequences.png)

**Keep an answer once found.** With the combined set, changing
to a shorter program reduced solve by 2.75 points [−6.43, 0.74]
at 10k and 4.81 [−8.16, −1.66] at 100k. Even requiring 50% as
many instructions reduced solve by 0.34 [−2.88, 2.37] and 2.41
[−4.59, −0.34]. Filling only unanswered requests passed the
screen, adding 1.72 [0.35, 3.36] and 0.34 [0.00, 1.09].
Using only original operations for that second search tied
both improvements with 15.81% vs 16.49% wrong at 10k and
17.87% vs 18.21% at 100k. The original trained solver is
common to all. Intervals are paired by source at 95%.
These are replays with no time charge.

**Some alternatives really did require the loop in this search.**
At 100k, 1.03 points of potential (1.77 on 4+) remained after
allowing direct calls and their two-stage compositions. Requiring
a learned operation as well leaves 0.69 (1.77 on 4+). The control
without the loop had 2.41 points of its own beyond the loop pool.
The union has 6.19 points of potential, of which 3.78 depended
on learning. This includes incorrect original fits that could
be repaired. It does not prove any particular program needs a
loop in the full language. Independent regrades agreed on all
visible matches. See `d28f-offers.json`, `d28f-grade.json`,
`d28f-compare.json`, `launch/{d28f,d28eval,d28compare}.py`.

## Before testing the cost of switching search after a miss

2026-12-28 Pacific. Apply the smallest winning rule to visible
examples, keeping the same verified learner for the main search.
Only after an unanswered request, try the two shallow searches
above with the original operations. Implement a fast check of
all combinations with the same bounded interpreter. Select the
shortest expansion, direct before loop on a tie. Require replay
of the full answer. Compare the live outputs with the cached
choice. The new route cannot use any feedback from the grader.
Include separate direct and loop choices to measure cost.

* Start with the same 10k and 100k obligations on tune and
  three rotated runs. Include setup, selection, grading and any
  unsuccessful extra work. Measure the whole deployment, warm
  build, new process per timed job. Practice and fitting are
  identical. Give the original policy extra attempts at 110%,
  125%, 150%, 200%, doubling beyond that until median CPU and
  elapsed both cover the new route. Select that budget by time
  only. Rerun a divergent program before drawing conclusions.
* Expect the combined fallback to pay at 10k only. Require
  half a point more solved and no loss on 4+ at a covered
  limit, no more than half a point extra wrong. Prefer the
  combined route, then loops, then direct for a replication
  on excluded sources. This would measure a search improvement
  on top of learned behavior. Any claim about learning to route
  calls needs a separate comparison. No dev or locked test.
  Prefix `d28g`.

## The fallback spends more than the gain is worth

| First budget and fallback | Solve | CPU added | Elapsed added | Covered by | Ordinary solve | Paired change, points |
|---|---:|---:|---:|---:|---:|---:|
| 10k, both | 73.54% | 29.98% | 28.18% | 40k | 74.23% | −0.69 [−2.63, 1.24] |
| 10k, loops | 72.85% | 23.02% | 25.94% | 40k | 74.23% | −1.37 [−3.55, 0.71] |
| 10k, direct | 72.85% | 6.02% | 10.14% | 20k | 72.85% | 0.00 [−1.68, 1.72] |
| 100k, both | 75.26% | 9.22% | 11.61% | 150k | 75.60% | −0.34 [−1.52, 0.72] |
| 100k, loops | 75.26% | 6.09% | 7.39% | 125k | 75.60% | −0.34 [−1.52, 0.72] |
| 100k, direct | 74.91% | 3.93% | 6.71% | 125k | 75.60% | −0.69 [−1.75, 0.00] |

Extra time is relative to the first budget. The 10k combined
cost fell between the ordinary 20k and 40k jobs. The registered
grid is coarse. At 10k direct had a 1.77 point advantage on
4+ over 20k and wrong fell from 16.84% to 15.81%, yet the
overall solve tie missed the criterion. No extension of this
version. Every decision repeated, matches the saved choice
and passed independent regrading. An initial preflight stopped
on a ctypes output-array type error before matching. Declaring
the row stride fixed the call.

See `d28gpre.log`, `d28gpre2-parity.json`, `d28g-results.json`,
`launch/{d28gcc.cpp,d28gentry.py,d28ggrid.py,d28timed.py,d28build.py,d28gcheck.py}`.
2026-12-28 Pacific.

## Before learning which continuations can succeed

The expensive step need not compute a complete sequence
of intermediate results. On one example, once we apply every
possible readout to a value, we know *all* readouts that can
still work when another computation reaches the same value.
Remember the surviving continuations, even when none survive.
Drop a candidate as soon as the set empties. This summarizes
a search by what is still worth doing. It needs no grades
and all answers still require full replay.

* Compare the eager union at 10k to screening one example
  at a time without reuse, sharing the first example's
  surviving readouts, and sharing with the cheapest available
  operands first. For the latter rank by the total list
  size of the operands, retaining the original order for ties.
  Allow one cache per example when the first example varies.
  Always use the same original vocabulary. Preserve any
  success of the main search. Verify the programs against
  eager composition and the archived proposals. Record the
  share of calls avoided and the full cost. Repeated queries
  hitting the same intermediate are useful even when **no**
  readout matches it. Expect at least half the fallback's
  calls to disappear. Test the cost of making the choice.
* Use training tune only. Same rotation, audit, warm build
  and covering rung rule as above. Primary candidate is the
  cheaper operand order with memory, followed by first-example
  memory then screening alone. Require identical decisions,
  at least half a point more solves over the first covering
  ordinary policy, nonnegative on 4+ and at most half a point
  more wrong. Only a success advances to the excluded folds.
  Prefix `d28h`. 2026-12-28 Pacific.

## The set of surviving operations is worth remembering

| Fallback on tune | Fallback VM calls vs eager | Added deployment CPU | Added elapsed |
|---|---:|---:|---:|
| Eager | baseline | 30.23% | 30.02% |
| Screen in order | +11.40% | 26.12% | 26.13% |
| Remember surviving calls | −85.99% | 13.86% | 15.68% |
| Remember and take smaller operands first | −86.21% | 12.57% | 14.38% |

All decisions and independent regrades agreed. Screening alone
can test many more readouts of an intermediate before discovering
that another example rules out the intermediate itself. Remembering
the answers saved far more calls. These count one operation on
one example per interpreter call, excluding final answer replay.
All timings include replay. At the same 73.54% solves the fastest
variant took 5.47 CPU and 1.132 elapsed seconds. Ordinary 20k took
5.81 and 1.111, 40k took 7.01 and 1.327. The 20k control missed
elapsed coverage by 21 ms. None beat the first covering control
at 40k, 74.23%. No extension of this implementation to folds.
Evidence in `d28h-results.json` and
`launch/{d28hcc.cpp,d28hentry.py,d28hgrid.py}`.

## Before removing duplicate setup work

The candidate engine already links the ordinary bounded replay
interpreter. Yet a separate executable was started by the warm
build wrapper to load a second copy of it for every job.
Use that same interpreter through the candidate library's own
export. There is no such second copy in the ordinary solver.
The substantive question is whether remembering useful
continuations changes the comparison once startup work is equal.
Keep the ordinary build and both clocks, including loading.

* Repeat the 10k tune comparison with all fallback modes using
  a single binding. Give screening alone the same smaller-operand
  order as the primary, isolating reuse. Require exact agreement
  on programs and on execution counts with the earlier modes
  that retain their order. Use the same procedure with
  11k, 12.5k, 15k, 17.5k, 20k, 22.5k, 25k, 30k, 40k and
  further doublings, stopping by time alone. Primary is
  smaller operands with memory. Expect the first covering
  control at 20k or earlier. Keep the same half-point
  threshold, 4+ and wrong checks. An advance still needs
  confirmation on untouched source groups for the trained
  policy. No dev or test. Prefix `d28i`. 2026-12-28 Pacific.

## Removing the extra load clears the small screen

**Repeat on excluded sources.** With one shared binding the
primary 10k search including fallback cost 5.34 CPU and
1.059 elapsed seconds. Ordinary 15k cost 5.56 and 1.075,
the first covering control. Solve rose from 72.51% to 73.54%,
+1.03 points [−0.69, 2.87]. Length 4+ gained 3.54 points
and wrong fell from 16.84% to 15.81%. The same answer and
timing decision hold for reuse with the original order.
The paired intervals still include losses.

Remembering the surviving readouts saved 10.18% CPU and
6.97% elapsed compared with screening in that same cheaper
operand order, preserving all programs. Screening alone
was covered at 22.5k, +0.69 points [−1.13, 2.65]. Eager
was covered at 40k, −0.69 [−2.63, 1.24]. Replays and grades
agreed. With the order fixed the change of binding preserved
all execution counts. The small elapsed margin and the many
methods already tried on tune motivate the separate check.
See `d28i-results.json` and
`launch/{d28icc.cpp,d28ientry.py,d28igrid.py}`.

## Before measuring the gain on excluded sources

* Keep the original learned policy and 10k attempts. Evaluate
  each source fold with the corresponding frozen verified
  `tlv0` learner trained on its complement. This is the first
  evaluation of this fallback on those requests. The controls
  have the same practice, vocabulary, prices and scheduler.
  Compare ordinary search with the combined fallback, remembering
  surviving continuations and trying the cheaper operands first.
  Also run the identical fallback in that order without reuse,
  and with reuse in the original order. All must return identical
  programs at fixed attempts, preserve every answer previously
  returned, and agree with independent regrading. This is a
  deployment contrast with the same training bill.
* Use the same extra budgets as the last tune experiment until
  the ordinary learner covers each variant. Take medians of sums
  across folds in rotated order and pair the decisions by source
  solution. Primary contrast is the smaller-operand order with
  reuse against the first ordinary search covering both clocks.
  Report the 95% paired interval, 4+, wrong, the sources of
  additional solves and the cost of each fallback. Also compare
  solving longer without the additional grammar and how much
  work is shared. Check the margins for coverage across repeats.
* Expect a smaller gain than tune. Require at least 0.20 points,
  a positive paired lower bound, nonnegative 4+ change, and
  no more than 0.50 points extra wrong to consider a dev run.
  If the primary is inconclusive, characterize the cost of
  disagreement and transfer before changing the rule. A faster
  fallback is insufficient on its own. Prefix `d28j`.
  2026-12-28 Pacific.

## Ordinary search wins on excluded sources

![Solve rate against both clocks for the two ways of trying a continuation](../reports/learning-value-20261221/remember-continuations.png)

**Retire the fallback.** Remembering which operations can
still work cut 89.36% of the extra calls, 16.56% of total
CPU and 15.65% of elapsed relative to recomputing in the same
order. This held in every repeat. All variants returned the
same expanded programs, preserved every earlier answer and
passed independent grading. Yet ordinary search bought more
solves with less time even at 15k.

| Search after the same practice | Solved | Wrong | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|
| Ordinary 10k | 70.87% | 15.64% | 35.02 | 5.53 |
| Add fallback, recompute | 71.41% | 15.88% | 47.95 | 7.39 |
| Reuse, original order | 71.41% | 15.88% | 42.10 | 6.49 |
| Reuse, cheaper inputs first | 71.41% | 15.88% | 40.01 | 6.23 |
| Ordinary 15k | 72.19% | 16.22% | 39.19 | 6.06 |
| Ordinary 17.5k | 72.67% | 16.17% | 40.81 | 6.26 |

Compared to 10k the best implementation added 0.54 points
[+0.24, +0.87]. Of the increase, 0.44 points came from
loops and 0.10 from other expressions. Only 0.24 and 0.10
points respectively were still unique relative to 17.5k.
Against that first covering control the result reversed to
**−1.27 points [−1.93, −0.63]** overall and −1.83
[−3.31, −0.43] on 4+. Wrong fell by 0.29 points.
Elapsed coverage was close, ranging from 2.50% in favor of
reuse to 1.20% against. The loss to 15k survives this
ambiguity. The tune screen had been inconclusive. Do not
extrapolate its apparent gain to deployment.

The less specific lesson is to price an extra inference
operation against the marginal gain from the old ones. Its
own redundancy can be high even if its output contributes
little. No dev or locked test.

Evidence in `checkpoints/learning-value-20261221/` includes
`d28j-results.json` and `d28j-audit.json` from
`launch/d28jgrid.py`, `launch/d28timed.py` and
`launch/d28jread.py`. 2026-12-28 Pacific.
