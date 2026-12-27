# Can a compressor tell a search policy what to try?

## Before pricing operations from byte strings, 2026-12-26 Pacific

[Anonymous relations](traced-relational-transfer.md)
can teach a solver without identifying particular
values, but require a parser and many comparisons.
[Extra compressed length](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision)
was informative about whether to trust an answer.
Try a general interface to tasks. Given aligned
pairs of byte strings, use the difference in size
when coding them together to predict which operations
could relate them. Compare [clustering by compression](https://arxiv.org/abs/cs/0312044)
and [classification using a compressor](https://aclanthology.org/2023.findings-acl.426/).
Here the search policy learns from its own solutions
and keeps no reference requests for comparison.

### Method

* Use the [ungraded 25k stream](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  on traced mine, with discovered inverses, equal
  starting prices, growing functions, doubling and
  only first submissions. Change the features used
  throughout learning and deployment. Retain the
  estimator and smoothing for every observation,
  including functions. No extra learning tasks.
* Use exact byte strings from the machine interface.
  Sort the examples by input, breaking ties by output.
  **Size** sees lengths and distinctness only.
  **Separate** adds compressed lengths of the
  input and output columns. **Joint** adds the
  compressed lengths of concatenated columns, their
  reversal, interleaved pairs and pairs after rotating
  outputs, all using a fixed fast DEFLATE coder.
  Compare their normalized differences. As a
  sensitivity, add per-example compression features.
  No stack parsing or special character classes.
  Check order invariance. Only this feature computation
  ignores the language. The solver and emitted code
  are unchanged.
* Compare to global counts, the ordinary features
  and the existing anonymous relations. Start with
  the original order at 10k and 50k on train tune.
  Check that ordinary practice reproduces exactly.
  Measure memory used by the fit, practice, CPU
  and elapsed including loading, solving and grading.
  Recheck grades independently. Also check transfer
  to the [typed discovery split](traced-learning-from-mistakes.md#before-carrying-the-failure-rule-to-typed-lists)
  at 1024 calls using the frozen-success training
  recipe with the same primitive learner. Serialize
  each element by its ordinary representation.
  Include the same type bits in every typed fit,
  with type alone as reference. Use the original
  three seeds. The estimator sees only the
  demonstrated functions and the displayed entries.

### Decision

Predict joint compression recovers at least half of
the solve advantage from ordinary features over
unconditional counts. Require a point over counts on
average on stack tune, 4+ ahead, a gain over size of
at least half a point and a positive gain over size
on typed lists for evidence of general compression
benefit. Compare also to encoding the columns
separately. Recheck with two further practice orders
on stack before confirming.

Independently, advance any smaller representation
that retains ordinary solve within half a point at
both caps, improves on counts, halves numerical state
and does not cost more in aggregate. Confirm on
excluded groups at the first budget covering both
CPU and elapsed, counting practice. Do not select on
dev or use the locked test. Evidence under
`checkpoints/learning-value-20261221/`, prefix
`zcx`.

## Basic sizes predict actions, joint compression adds little

**The useful signal is cheap.** On typed lists the
size and repetition features alone improve on type
by 1.21 points [0.46, 1.99] and by 1.89 on 4+.
On the stack they improve on counts at both caps.
Coding inputs and outputs together fails to improve
on these cues. No compact representation passed
both stack accuracy checks.

| What the learner sees | Stack 10k | Stack 50k | Stack 50k 4+ | State vs ordinary | Typed 1024 | Typed 4+ |
|---|---:|---:|---:|---:|---:|---:|
| No context beyond type on typed lists | 63.92% | 68.73% | 51.33% | 1.00% | 46.67% | 14.52% |
| Lengths and distinctness | 65.98% | 70.45% | 56.64% | 6.18% | 47.87% | 16.41% |
| Plus separate compression | 66.32% | 70.79% | 56.64% | 8.04% | 47.98% | 16.58% |
| Plus joint compression | 65.29% | 70.45% | 56.64% | 10.27% | 47.84% | 16.35% |
| Plus compression per pair | 65.64% | 71.48% | 57.52% | 11.60% | 48.05% | 16.75% |
| Parsed anonymous relations | 67.70% | 70.79% | 58.41% | 55.15% | 48.19% | 16.87% |
| Ordinary stack features | 67.70% | 71.13% | 59.29% | 100.00% | — | — |

State is the numerical training state on the
stack including candidate sums. It excludes code,
keys and the worker processes. The tiny size fit
saved only 0.58% CPU and 2.06% elapsed on the
whole stack job at 50k. The per-pair fit cost
1.86% more CPU and 0.38% more elapsed. On typed
lists the joint fit changed solves vs size by
−0.04 points [−0.43, 0.35] and the per-pair fit
by +0.18 [−0.21, 0.60]. Do not pursue the
compressor on this evidence.

One practice order on stack tune, three on typed
discovery. Reconstructed all models and checked
example reversal, both original policies and
deployment grades. Typed timing initially gave
a control the same path as a completed stack job.
The configuration check stopped it before use.
Kept the completed type-only cell and used
distinct typed paths thereafter. See `launch/zcx.py`,
`launch/zcxlive.py`, `launch/zcxgrid.py`,
`launch/zcxtyped.py`, `launch/zcxtest.py`,
`launch/zctgrid.py`, `launch/zctverify.py`,
`compression-stack.log`, `compression-typed.log`,
`compressed-chains.log`, `zcx-stack.json`,
`zcx-typed.json`. 2026-12-26 Pacific.

## Before comparing shared symbols instead of compressed sizes

Try to keep the compact representation, learning
whether outputs repeat parts of the input. This
goes back to [anonymous relations](traced-relational-transfer.md),
using only a simple tokenizer that works on bytes
from either machine. Can we discard most of the
per-action state without consulting the parser?

* Keep the previous size statistics. Split each
  example into maximal alphanumeric or underscore
  runs. Treat each run as an opaque token. In each
  direction measure how many distinct tokens occur
  on both sides, how often overlap is absent or
  complete and how much the remaining tokens repeat
  across rows. Compare the overlap with the same
  outputs rotated by one row in sorted order. Use
  the primary version on token sets. Try adding
  adjacent token pairs. Compare to keeping all
  tokens but rotating the pairings before measuring
  overlap and to the original size map. Lengths
  and distinctness remain those of the real pairs
  even in the rotation control.
* Reuse the stack and typed settings, held-out
  problems, budgets, model checks and grading
  above. Rotate all stack references together on
  the original order. For typed lists use the
  earlier verified references and fresh observations
  over the three original orders.
* Predict that the aligned version improves on
  size and requires less than a quarter of the
  ordinary stack numerical state. Require a half
  point gain on stack tune on average over size,
  ahead of rotation and within half a point of
  ordinary at both limits, with no more than a
  point lost on 4+ on average. Advance the simpler
  passing variant if the whole job is within 5%
  on both clocks. Check performance on the remaining
  orders and then at matched cost on excluded
  generators before adoption. For typed transfer
  require the same half point gain and a positive
  paired lower bound over size, ahead of rotation.
  No further byte encodings if both tests fail.
  Prefix `zwd`. No dev or test. 2026-12-26 Pacific.

## Sharing symbols helps on typed lists

![Which features help on typed lists](../reports/learning-value-20261221/shared-symbols.png)

**The smaller learner passes the typed screen only.**
Comparing token sets adds 0.53 points [0.04, 1.10]
over size on typed lists and 0.57 [0.14, 1.03] over
rotating the outputs. The latter gains are +0.64,
+0.64 and +0.43 across orders. The representation
needs 20.59% of the numerical training state of the
parsed model. The difference from parsing is +0.21
[−0.57, 0.99]. This does not establish equivalence.

| Features | Stack 10k | Stack 50k | State vs ordinary stack | Typed 1024 | Typed 4+ |
|---|---:|---:|---:|---:|---:|
| Size | 65.98% | 70.45% | 6.18% | 47.87% | 16.41% |
| Shared tokens | 66.67% | 70.45% | 10.14% | 48.40% | 17.15% |
| Rotated | 67.35% | 71.13% | 10.14% | 47.84% | 16.41% |
| Also adjacent pairs | 65.98% | 71.13% | 13.76% | 48.72% | 17.72% |
| Rotated with pairs | 66.32% | 70.79% | 13.44% | 48.48% | 17.44% |
| Parsed relations | 67.70% | 70.79% | 55.15% | 48.19% | 16.87% |
| Ordinary stack | 67.70% | 71.13% | 100% | — | — |

* The adjacent version on typed lists improves on
  size by 0.85 [0.28, 1.49] but on its rotated
  control by just 0.25 [−0.21, 0.74]. Prefer
  the simpler token test for a replication. Both
  variants use the same search limits as their
  controls. The type, size and parsed references
  are the verified earlier jobs. Treat their
  similar timings as descriptive.
* Stack tune gains over size average only 0.34
  points for each variant. Neither beats rotation
  on average. Neither is within half a point of
  ordinary at 10k. Stop here on the stack. Rotating
  retains substantial information, including the
  sets of tokens in each column. The comparison
  tests alignment, not all symbolic information.

Rebuilt the fits, checked example reversal, replayed
the decisions and rechecked grading. One stack order,
three typed orders, the same discovery split and
paired intervals by root. See `launch/zw.py`,
`launch/zwlive.py`, `launch/zwgrid.py`,
`launch/zwtyped.py`, `launch/zwtest.py`,
`launch/zwtgrid.py`, `launch/zwtcheck.py`,
`zwd-stack.json`, `zwd-timing.json`, `zwd-typed.json`,
`zwd-audit.log` and `launch/plot-shared-symbols.py`.
2026-12-26 Pacific.
