# Can old programs teach the learner how to adapt another answer?

**Learn a rule for the fourth answer from the
other three.** For a known program F, vary its two
inputs independently.

| | y | y′ |
|---|---|---|
| x | a | b |
| x′ | c | ? |

The learner sees just a, b and c and has to predict
F(x′, y′). It can run an earlier submission to make
unlimited lessons. If it discovers a reusable rule
H, it could later turn one example of a **different**
task into a way of changing an older program G.
Use a = G(first input), b = demonstrated answer and
c = G(new input). For instance b + c − a would
adapt a sum to a sum plus any constant.

The form of the question comes from
[Prade and Richard on analogical proportions](https://ijcai.org/proceedings/2021/621).
The reason to try this here is that [all the extra
chunk rules that transferred](traced-learning-to-merge-answers.md#ways-of-joining-chunks-transfer-with-a-simple-explanation)
reduced to constant shifts. Compare to that small
explicit family throughout. A prior [parameter
learner](traced-learning-arguments.md) recovered
an input to a known function. Here only outputs
of two functions are visible.

## Before trying to complete a rectangle

* Use the ungraded first submissions from
  `cpr0-25000` in practice order, with incorrect
  answers included. Keep integer outputs. Use
  the first argument and the remaining arguments
  for multivariate programs. For a function of
  one list, join two lists. Group by observed
  behavior in practice within each input type.
  Require a change on each axis while holding
  the other fixed.
* Make four independent grids with six values per
  axis. Draw integers uniformly from −6 to 6 and
  nonempty lists of up to six such items. Require
  at least two completely evaluable grids. Take
  all rectangles in complete grids in both
  orientations including repeated indices. Reject
  contradictory triples. Use the equal price
  vocabulary and a cumulative 25k attempts per
  lesson, showing failed examples up to the
  [teaching limit](../experiments/traced_fragments/teach.py).
  Test with fresh grids at the same scale and
  with integers up to magnitude 50 and lengths
  up to 16. Again require two complete grids and
  agreement everywhere on the complete grids.
* Report recovery over all varying qualified
  functions including contradictory ones. Measure
  the share the explicit additive rule explains,
  plus exact multiplication and division where
  the denominator is always nonzero. Expect
  at least 10% overall and look for five points
  beyond addition. Freeze rules that pass both
  panels by frequency. Check sensitivity and
  show what rules are actually learned.
* If successful, try applying a rule learned
  on these stack rectangles to the separate
  Python chunk lessons. Check what it adds beyond
  a constant shift of an existing program. Then
  ask if the idea helps with new requests. These
  are induction diagnostics. No fitting on tune
  or dev. Files under
  `checkpoints/learning-value-20261221/`,
  prefix `anx`. 2026-12-27 Pacific.
