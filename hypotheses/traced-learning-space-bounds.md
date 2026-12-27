# How much space should an intermediate value take?

## Before estimating the size of useful values

Can a learner infer the scale of a computation from
previous successful searches? Think of a list whose
answer is much shorter than the input. Some searches
will build very long lists along the way. Reusing
such a value can be expensive even if the instruction
that created it is cheap. The [time profile](traced-optimizing-inventions.md)
finds much of the cost after a first check. [Learning
which operations to skip](traced-stream-learning.md#can-the-solver-learn-what-to-skip-from-ungraded-work)
needs a table of pairs and a bill for collecting it.
Try learning **one number** instead.

* Use the previous ungraded first practice order
  (`cpr0-25000`). Recover each submitted path in
  the vocabulary available at that point. Replay
  its intermediate values on shown pairs. No grades,
  teacher, reference paths or hidden inputs. Verify
  against the expanded program. The learner can be
  wrong about the intended function and still provide
  evidence for how much space was needed to find it.
* Size counts nodes in a value, including the list
  root. A number counts as one. Take the maximum
  size of any value at an operation boundary, over
  all shown inputs to that task. Let the visible scale
  be the largest input item or answer, at least one.
  For each submission record the factor by which
  the larger of visible and peak exceeds visible,
  and the peak in absolute units.
* Try the 95th and 99th percentiles of this factor,
  rounding the resulting limit up. Compare to the
  same quantiles of the absolute peak and the simple
  rule of staying within the visible scale. Always
  admit inputs and targets. Keep the normal cost
  model and search order. Drop values over the
  limit at a word boundary, including in the first
  example before completing a column. Leave the
  interpreter and the treatment of calls inside
  a word alone. A solution may still use large
  internal lists. This does not guarantee an upper
  bound on the working memory of the solver.
* Use 10k and 100k on training tune only, with
  the unchanged ungraded model. Include stock and
  no limit on the same code. Verify programs and
  charges against the archives when unbounded.
  Independently grade all decisions. Compare solver
  CPU, whole-job CPU, elapsed, attempts and peak
  memory. Expect some correct solutions will need
  extra space. Predict 10% solver CPU savings at
  100k with at most half a point of solve loss at
  either limit. For a follow-up require both job
  clocks down at 100k and this CPU and solve screen,
  or a one point gain with no added cost and at most
  half a point lost elsewhere. Prefer simpler rules
  within the timing noise. If a fixed rule suffices,
  attribute no benefit to learning the limit. A
  deployment claim would need to include learning,
  give the faster arm more search and confirm on
  excluded generators.

Prefix `scp`. 2026-12-27 Pacific.

## Most submissions use values on the scale of the request

**A single number passes the screen.** Allow up to
the larger of the visible size and the 95th percentile
of peak intermediate sizes in prior submissions. Here
that percentile is nine nodes. At 100k, solver CPU
fell 16.95%, deployment CPU fell 12.17% and elapsed
fell 9.07%. Solve rates were 72.16% without the limit
and 72.51% with it. Try independent generators. The
simple rule of staying inside visible size lost
0.69 points at 10k, beyond tolerance.

![Practice and the timing screen](../reports/learning-value-20261221/measuring-intermediate-values.png)

| At 100k on tune | Wrong | Attempts | Peak resident memory |
|---|---:|---:|---:|
| Original | 20.96% | — | — |
| Same check without a limit | 20.96% | 0.00% | +9.71% |
| Visible size | 20.96% | −0.10% | −17.36% |
| Relative 99th percentile | 20.96% | −0.67% | −7.10% |
| Peak 99th percentile | 20.27% | −0.63% | −10.81% |
| Peak 95th percentile | 20.27% | −1.06% | −11.00% |

* For each practice submission, record the largest
  value returned by an operation, starting at size
  one. Copying inputs alone costs no extra space here.
  Relative growth uses at least the visible scale.
  The relative 95th percentile was exactly one.
  The 99th was 1.8333, allowing 99.22% of practice
  submissions. The two absolute allowances let
  99.05% and 99.55% through.
* Recovered every path and every result word by
  word. Whole-program native replay accepted 99.44%.
  The independent Python interpreter accepted 100.00%
  on the shown pairs. None of the native differences
  exceeded the program token limit. Kept the complete
  distribution of submissions, including any that
  would fail on hidden examples. The limit acts
  on forward values, leaving intermediate work inside
  a word and reverse probes unchanged.
* Median changes over rotated orders. Peak is
  maximum resident size from GNU time, sensitive to
  which process gets the biggest task. Without a
  limit all programs and charges matched the archived
  and live controls at both budgets. All independent
  grades agreed. The fit was offline and excluded
  from these deployment costs.

See `launch/scplearn.py`, `launch/scpwhy.py`,
`launch/scppatch.py`, `launch/scpentry.py`,
`launch/scpgrid.py`,
`launch/plot-measuring-intermediate-values.py`,
`scp-learn.json`, `scp-confirm.json`,
`relative-space.log` and `scp-tune.json`.
2026-12-27 Pacific.

### Before paying for the limit on excluded generators

Can we learn this rule without replay? Each successful
search already has its proposed solution in memory.
Read the largest intermediate size directly from that
derivation. Keep only a quantile for future service.

* Check the measurement against independent replay
  on the practice pilot above. Then repeat ungraded
  25k practice with and without measurement, using
  the same three training folds and shuffled orders
  as [earlier practice](traced-practice-horizon.md).
  Check proposals and fitted weights. Keep the
  search unbounded throughout practice and expose
  only visible questions. Each trained system serves
  the generators held out of its practice. No dev.
* Compare unrestricted search, staying at the visible
  size, the learned peak rule and a control that takes
  the same 95th percentile of the largest **visible**
  item in each practice request. The latter never
  needs a practice solution to estimate the allowance.
  Apply the same minimum of the current visible size.
  Include collecting either statistic in the practice
  bill and read the limit on the deployment clock.
  Compare to current production, so the unbounded and
  visible-only systems need no instrumentation during
  practice. Use the usual calls, cache and joins.
* Start at 100k deployment. For each rule that
  costs less on both clocks, try 110k, then 120k,
  135k and 150k. Stop at the first excess. Keep
  the largest consecutive covered rung for each,
  selected by cost alone. Include preparation,
  practice and service. Compare medians across
  orders of the sum over folds. Show sensitivity
  across orders. Use the usual paired 95% bootstrap
  by generating program, grouping all orders.
* Predict at least 5% CPU savings overall for peak
  with at most half a point lost at the same cap.
  Expect less than one point of solve gain from
  reinvestment. To continue with it require at
  least 5% CPU savings with both clocks down and
  no more than half a point lost, or a covered
  improvement of half a point with no decrease
  at 4+. Prefer the simpler rule if it performs
  as well. Keep separate any evidence for limiting
  size and for needing an actual solution to learn
  that limit. Check error rates too.

Prefix `scq`. 2026-12-27 Pacific.

### Before testing the rule on typed lists

Is this about one interpreter? Unlike stack words,
a primitive here can process an entire column of
Python values at once. Use the earlier
[fixed practice split](traced-learning-from-mistakes.md)
and its teacher trained on successful programs. Freeze
the usual relational pricing policy after practice.
At the existing deployment budget of 1,024 calls,
try these choices on all three orders.

* Unrestricted, with the production search.
* Stop expanding values bigger than every visible
  input or answer on the current request.
* The same rule with a floor of nine, transferred
  unchanged from stack practice.
* Relearn that floor from successful **typed**
  practice paths, using the same 95th percentile.
  Also fit on the largest visible item for each
  practice request, ignoring its solution.

Count a number as one and a sequence as one plus
the sizes of its contents. Use characters or bytes
as single items and count both keys and values of a
mapping. Check the size only on a new state that
would otherwise be scheduled, after checking for
completion. Replay submitted answers independently.
Include practice and checking in the cost. Compare
to unbounded paths from the earlier study. Here
all deployment examples are visible, so success
means matching the examples, with no claim about
new inputs to the same procedure.

The check itself may cost more than it saves in
Python. Expect at most half a point lost for the
local quantile but a time loss. For a follow-up
require either at least 5% savings on both clocks
with at most half a point lost, or a gain of at least
one point with both clocks down. Compare medians.
If a variant trades a clear accuracy improvement
for more time, compare to the first unrestricted
limit covering both clocks from 1,152, 1,280,
1,536 and 2,048. Prefix `sct`. 2026-12-27 Pacific.

### Before allowing simultaneous intermediates

A program can fit every intermediate within a size
limit but need to **keep both operands at once**.
Try estimating how much working space a hypothetical
evaluator would need to return the answer. Reuse
the observation as a bias on the next search.
[Appel and Supowit](https://www.cs.princeton.edu/~appel/papers/sun.pdf)
generalize Sethi–Ullman evaluation order to results
that occupy several registers. Here use a similar
quantity as evidence about a program being sought.
The interpreter, emitted order and the space actually
used by search are unchanged.

* For a leaf take its size. For a unary call take
  the largest of the child's requirement and the
  result size, assuming overwrite. For a binary call
  take the maximum of result size, left requirement,
  and left size plus right requirement. Also try
  starting on the right and keep the cheaper order.
  Use the largest size across examples as the cost
  of a value. Include input copies. Treat a learned
  call as a single operation and a repeated subtree
  as computed again. Compare counting nodes and
  treating every value as one register.
* Fit 95th percentile requirements on the same
  ungraded practice submissions, holding ordinary
  search prices fixed. Use at least the largest
  visible item on the current request. For comparison,
  include the earlier peak size per value. Test
  each quantity as a hard filter and as a delay.
  The latter charges six price units for retaining an
  expression above the limit, close to twice the
  negative log of 5%. Apply the charge at each
  oversized intermediate. Always allow an answer
  found directly and the original inputs. Leave
  reverse probes alone. In the hard versions skip
  a forward combination that already requires too
  much space before spending a proposal on it.
* Compare the original solver, the unbounded
  instrumentation and these choices at 10k and 100k
  on training tune. Check that the instrumentation
  preserves original results and that the simple
  peak filter preserves the earlier ones. Replay
  grading and compare medians in fresh processes.
  Predict the register limit will be too permissive
  and the space limit will remove some useful
  combinations. Expect the delay to recover some
  lost answers. Require at least one point over
  stock without time loss or 10% less deployment
  CPU and lower elapsed at 100k, with at most
  half a point lost at either cap. For complexity
  beyond the simple peak filter require at least
  a further half point or 5% lower CPU without
  loss on either budget. This is a screen. If the
  derived statistic ties a simple rule, prefer
  the simple rule.

Prefix `scw`. 2026-12-27 Pacific.
