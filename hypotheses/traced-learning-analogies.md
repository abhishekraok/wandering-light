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

## All the confirmed rules are the same

**The learner discovered b + c − a.** This was its
only confirmed rule. It reads the third answer, then
the second and first, subtracts and adds. All three
inputs affect the answer. The explicit additive
rule confirmed exactly the same functions. The search started with a
single triple and added each first failed test. A
further 0.48% fit the simple ratio b × c / a on
nonzero anchors throughout, which search missed.

| Inputs | Contradiction in practice | Fits practice | Confirmed | Beyond addition |
|---|---:|---:|---:|---:|
| All | 63.96% | 33.41% | 32.46% | 0.00% |
| First argument vs remaining | 64.04% | 35.62% | 34.25% | 0.00% |
| Two parts of a list | 63.78% | 28.35% | 28.35% | 0.00% |

Contradiction means the **same three answers**
required different fourth answers. Even perfect
search with this information alone could not
have found five additional points beyond the sum.
See `launch/anx.py`, `anx-rectangles.log`,
`anx-results.json`. 2026-12-27 Pacific.

### Before shifting a primitive on Python procedures

Use the same discovery-only Python behaviors and
all splits in [the prior comparison](traced-learning-to-merge-answers.md#ways-of-joining-chunks-transfer-with-a-simple-explanation).
For each primitive or read G with integer outputs,
use its first result and the corresponding label
as anchors for the frozen fourth-answer program.
Keep a direct fit before any adjusted one. Among
ties in either group use the same order as the
direct baseline. Replay the **expanded** stack
solution with the anchors pushed as constants.
Require it to fit practice and then agree on both
fresh panels. Compare to the exact arithmetic
shift and to a direct primitive plus the original
frozen library. Measure gains due to offsets
outside what the frozen library covered. I expect
at least the earlier 32.11% recovery and no
advantage of the learned rule over explicitly
adding the difference. Prefix `any`.
2026-12-27 Pacific.

### One rule covers the old Python transfers and a few more

![Learning and using the fourth answer](../reports/learning-value-20261221/filling-the-fourth-answer.png)

**Adjusting a primitive from one example reached
33.68%.** The old library in combination with
primitives reached 32.11%. Every extra success
came from a text procedure. The adapted rule
recovered every previous success. Directly adding
the required difference and calling the learned
program agreed on every decision to accept on
both new panels.

| Procedures | Primitive | Also use frozen library | Also allow a shift of a primitive | Search on Python lessons |
|---|---:|---:|---:|---:|
| All | 21.58% | 32.11% | 33.68% | 34.74% |
| Lists and tuples | 19.84% | 30.95% | 30.95% | 33.33% |
| Strings and bytes | 25.00% | 34.38% | 39.06% | 37.50% |
| Different numeric | 16.67% | 25.00% | 25.00% | 27.78% |

For example, double the length of a byte string
after adding two. Adding the two partial answers
overshoots by four. The first example gives the
correction. For negative parity of length, the
two answers are either 0 or −1. Subtract one
from an indicator that they agree. This works
because the parity of a sum is odd just when the
two parities differ. No need to store either
specific adjustment in advance.

The anchor supplies a candidate, then we still
use **all** practice examples to choose the
operation. This does not imply the primitive
itself could be chosen from one example. The
earlier Python results motivated the study. The
mechanism offers a simpler explanation of the
observations, with no new population sampled.
See `launch/any.py`, `any-python.log`,
`any-results.json`. 2026-12-27 Pacific.

### Before trying the learned rule in search

When a proposed value varies exactly like the
requested output across examples, search could
turn it into a program by adding one constant.
Specialize H to the observed difference for
integer answers. This is equivalent to providing
the arithmetic rule directly, under exact
arithmetic. Compile a literal and ordinary addition,
then check the entire program under normal fuel.

* Replay the first ungraded practice model
  `cpr0-25000` at 10k and 100k attempts on the
  training tune requests. Compare ordinary search
  to using the first acceptable adjustment on
  **unanswered** requests. Also measure opportunities
  on wrong answers with an oracle as a diagnostic.
  Require the ordinary program and charges to
  match with and without the diagnostic. Cross-check
  100k against `cpr0b100000-25000`.
* On varying integer targets, consider the first
  representative per nonzero offset in the retained
  values, then unmatched offsets among pending
  proposals still waiting to be evaluated. Prefer
  retained values, lower original cost and
  earlier discovery. Give an upper bound over
  this pool, the actual first choice and the
  marginal gain from pending work. Freeze shown
  fits before separate grading. Report the share
  of wrong answers as well. No dev or locked data.
* [Guessing literals before search](traced-literal-invention.md)
  helped mainly on short tasks. Do not time a
  live implementation here unless first choice
  gains at least one point overall or two on
  4+ at either limit. If wrong answers rise
  more than solves, require a better acceptance
  test first. Prefix `anz`. 2026-12-27 Pacific.

### Adjustment missed every unanswered request

**Stop here for the solver.** Both budgets produced
0.00 points of extra coverage even with perfect
choice among the offered adjustments on unanswered
requests. Search often found an adjustment on a
request it already answered.

| Tune limit | Ordinary solves | Wrong | Adjustment available overall | New solves on unanswered | Possible fixes to wrong answers |
|---|---:|---:|---:|---:|---:|
| 10k | 67.70% | 19.24% | 15.46% | 0.00% | 0.34% |
| 100k | 72.16% | 20.96% | 17.18% | 0.00% | 0.34% |

On 4+ there were also no possible repairs in
the pool. Among unanswered requests, 47.37% and
40.00% respectively had varying integer targets.
Completing pending columns as needed in the
diagnostic cost 3.71% and 3.50% more executions
over ordinary search on all requests, before
timing overhead. No direct change to the solver.
The observer kept the programs and ordinary
charges identical, reported no truncation, and
the larger reference agreed with independent
regrading. The test only covers one representative
per offset present by the ordinary stopping point.

See `launch/analogy.py`,
`launch/analogy-src/experiments/traced_fragments/search.cpp`,
`launch/anz.py`, `launch/anzcheck.py`,
`anz-offers.json`, `anz-grade.json`,
`anz-screen.log` and `anz-replay.log`.
2026-12-27 Pacific.
