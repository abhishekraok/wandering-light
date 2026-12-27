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
