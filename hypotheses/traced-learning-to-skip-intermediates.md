# Can programs learn to skip intermediate data structures?

## Before measuring how much work could disappear

[An expensive answer](traced-pricing-whole-attempts.md#charging-for-the-rest-of-the-solution-recovers-long-answers)
built a list only to count it. This is
the problem of [deforestation](https://homepages.inf.ed.ac.uk/wadler/topics/deforestation.html).
Could the learner discover how to pass
a request for a summary back through
the producer? For example, summing a
reversed list can use the sum before
the reversal. This is a change of
wiring, going beyond [changing operations
on fixed wires](traced-optimizing-whole-programs.md).
Start by looking for the opportunity on
other programs.

* Take all correct answers from the
  ordinary 100k one-pass deployment on
  excluded training sources. For a second
  view use the measured-cost learner at
  200k with order zero, on those same
  sources. Keep the motivating length-cost
  run on training tune entirely separate.
  Do not fit or choose using tune, dev
  or the locked test.
* Unpack the calls while retaining exact
  input copies, nesting and shared uses.
  Identify base operations that make an
  integer from a list on the shown examples.
  Mark each such operation that takes a
  computed list and the computation that
  supplied it directly. Exclude plain
  reads. Focus on unary consumers. Compare
  with allowing other inputs. Count each
  operation only once. Measure the union
  of those charges in the original emitted
  program by replay with held-out training
  inputs. Check the original output, total
  fuel and code. The union is optimistic,
  since removing those operations might
  need other computation and some values
  may have additional uses.
* Report the share of solved programs
  reached, the fuel share, and the share of
  CPU spent in **whole programs** containing
  those calls. Time the regular interpreter
  separately. Expect at least 5% of all
  execution fuel in unary opportunities.
  Try learning summary rules if at least 3%
  of total fuel is reached on the ordinary
  solutions, or 10% of total CPU sits in the
  affected programs on both training runs.
  No timing of solver search here. Prefix
  `d28it` under `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## Lists used for one number account for substantial work

![Measuring the work of building and reading a list](../reports/learning-value-20261221/lists-for-one-number.png)

**18.70% of ordinary execution fuel** went into
list construction and the unary operation reading
the result. This is worth a test. A substantial
part may be essential. Taking the minimum of the
largest values alone cost 4.76% of total fuel.
Counting elements at even positions cost 2.22%.
The latter looks easier to eliminate.

| Correct programs | Contain pair | Fuel in pairs | Fuel in whole programs | CPU in whole programs |
|---|---:|---:|---:|---:|
| Ordinary 100k | 14.28% | 18.70% | 26.10% | 28.36% |
| Measured practice cost, 200k | 14.85% | 17.61% | 24.69% | 25.98% |
| Length cost on tune | 17.43% | 55.19% | 63.76% | 81.04% |

All original programs, outputs and fuel checked.
Counting consumers that also take other inputs
raised the first two fuel shares in pairs to
20.39% and 18.96%. The tune pilot is exceptional.
Making a range and taking its length accounted for
41.70% of its fuel. These are shares of execution
on withheld inputs after solving. Single concurrent
replay timings with the program cache cleared for
each problem. No estimate of end-to-end savings yet.

Registration `ff8a7922`. First launch stopped on a
wrong import. Corrected before replay. See
`d28it-results.json`, `d28it-ordinary.json`,
`d28it-alternative.json`, `d28it-tune.json`,
`launch/d28ittrace.py`, `launch/d28itgrid.py`
and `d28itb.log`. 2026-12-29 Pacific.

## Before learning how to ask for less

Can a learner discover how a summary of a result
depends on summaries of the inputs? A related
idea in [AutoLifter](https://arxiv.org/abs/2202.12193)
is separating the search for useful information
from the search for a way to combine it. Here
the learner has a collection of opaque operations,
examples of using them in successful searches
and an interpreter. Restrict the explanation to
an arithmetic formula on numbers already available
or read directly from an argument. It cannot build
another list. Use this to avoid generating every
candidate tree in the [earlier experiment](traced-learning-rewrites.md).

* Learn which operations make lists and which
  read numbers by tracing verified fixed-price
  practice outside each scoring fold. Cross these
  roles, including pairs never used together.
  Also test requiring a pair in the practice
  solutions. Discover formulas once on generated
  arguments, independently of any callers. Use
  the same operands across operations, including
  empty, sorted and repeated lists, values related
  to lengths and elements, and nested lists.
  Filter out targets with no variation or little
  coverage. Use only the machine's own answers.
* Allow input numbers, unary summaries, literals,
  direct observations of both arguments and
  short arithmetic combinations. Compare to
  direct observations alone. Keep a formula
  only with lower mean interpreter fuel and
  agreement on **all successful inputs** of
  the original in discovery. A formula may
  extend the domain on a refusal. Check this
  separately. Freeze before challenging with
  fresh arguments including longer lists.
  Agreement on tests cannot prove a rule.
* Replace directly adjacent producer and
  consumer calls in the original emitted
  code. Leave the rest intact. Apply once
  per pair. Choose with discovery evidence
  alone. Check the resulting programs on
  the ordinary and alternative populations
  above, including all shown and withheld
  examples. Count no saving for a changed
  answer or a refusal. Report actual savings
  over all original fuel on withheld inputs,
  agreement among changed programs, and gains
  requiring a pair unseen in practice. The
  populations are reused. No tune, dev or
  locked test.
* Predict at least 2% less ordinary fuel
  and 99% agreement among changed programs.
  Try timing repeated use if both hold and
  the second population agrees in direction
  without regressions. Check for a gain over
  direct observations. No claims about
  solving, correctness in general or
  amortization from this test. Prefix
  `d28iu`, 2026-12-29 Pacific.

## New pairings help but one rule accounts for the ordinary saving

![Learning to ask for less](../reports/learning-value-20261221/learning-to-skip-a-list.png)

**1.95% less ordinary fuel** with every changed
program still correct. This misses the 2% target,
even before paying for discovery. The learner
recovered the length of a list of even positions
as the original length divided by two, rounded
up. On discovery inputs the rule saved 95.63% of
local fuel in the first fold. On ordinary programs
it accounts for **all** of the gain.

| Allowed formulas | Ordinary changed | Fuel saved | Alternative changed | Fuel saved |
|---|---:|---:|---:|---:|
| Direct readings | 0.00% | 0.00% | 0.00% | 0.00% |
| Arithmetic on a pair seen in practice | 0.26% | 0.86% | 0.19% | 0.64% |
| Arithmetic on any pairing of observed roles | 0.58% | 1.95% | 0.70% | 2.00% |

* Under alternative search, reading the length
  of a range, the second absolute value, and
  a maximum after taking pairwise maxima also
  saved work. No fold recovered the combination
  of `range-between` and `len` that motivated
  this test.
* The learner discovered that taking the maximum
  after negation can use the negative minimum.
  It predicted the length after zipping from the
  smaller length. Every selected rule agreed
  on successful fresh inputs. **40.32%** of
  distinct rules in the final method answered
  some fresh inputs the old program refused.
  A search that relies on refusals can change.
* The native screen used an initial set of successful
  probes with a smaller fuel limit, so can miss
  valid formulas. Confirmed selected formulas
  with the ordinary interpreter on the full
  discovery panel before checking disjoint
  operands and replaying the solutions. Kept all
  code outside directly adjacent pairs unchanged.
  Rechecked full original fuel. No timing study
  or change to the solver.
* Registration `fd6aaa67`. See
  `d28iu-table.json`, `d28iu-challenge.json`,
  `d28iu-ordinary.json`, `d28iu-alternative.json`,
  `d28iu-results.json`, `launch/d28iuspec.py`,
  `launch/d28iufit.py`, `launch/d28iucheck.py`
  and `launch/d28amlearn.py`. 2026-12-29 Pacific.
