# Can an invention suggest a missing argument for itself?

## Before learning argument recovery

A learned function can be useful even when the
solver does not yet know how to produce one of its
inputs. Imagine learning a family of programs
`f(x, p)`. By executing these with different settings
of `p`, the learner can generate a new lesson. Given
an input `x` and a result `y`, recover a plausible
`p`. If this works, a **single** value consistent
with the whole request can specialize the function.
The learner can synthesize a literal and call the
function without waiting for search to encounter the
right value.

[Prior learned inverses](traced-inverting-learned-functions.md#a-reversible-function-rarely-changed-the-final-program)
looked for an operand already produced by the search.
[Fixed proposals](traced-literal-invention.md#held-out-groups-2026-12-21-pacific)
can suggest new numbers and list ends, with most
of the lift on short tasks. Related work on
[learning program sketches](https://proceedings.mlr.press/v97/nye19a.html)
combines partial programs with a search for the
rest. Test learning the completion procedure itself.

* From the first order of [25k ungraded practice](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search),
  expand each submitted solution with the definitions
  that were current when it was found. Use no solver
  grades. From all subexpressions, identify every
  pair of argument positions typed by the machine.
  Include repeated uses and fixed literals in patterns
  up to eight nodes. Rank by number of practice requests
  containing the pattern. Keep up to 128 different
  compounds and separately all binary primitives used.
  Consider both argument roles, counting exact
  symmetries only once.
* For each candidate, generate ordinary arguments and
  outputs with the same [exploration panels](traced-teaching-by-example.md)
  as before. Synthesize `(x,y) → p` using the usual
  uniform 25k solver. Give additional examples from
  the same synthetic pool when a proposed inverse
  fails. Check recovery on separate, disjoint pairs of
  arguments. Report exact and partial recovery. Require
  examples with varying answers on each side, at
  least 80% parameter recovery on fresh valid pairs,
  and fresh agreement on the demonstrations used to
  synthesize the program. A solver failure is not an
  inverse. If fewer than 5% of compound roles qualify,
  report this and check primitives separately.
* On **training tune only**, apply the learned
  procedures to raw input columns or to the result
  of one primitive on them. Evaluate a proposed
  parameter from any displayed example. Use it only
  if the whole specialized program agrees with every
  shown example. Encode finite integers and flat
  lists through the existing literal compiler.
  Freeze proposals before consulting any grade.
  Separate parameters covered by existing constants,
  those from the earlier fixed inference rules and
  the rest. Compare the union with ordinary 100k
  deployment from the same practice, by source and
  on programs of length 4+.
* This first diagnostic deliberately gives perfect
  selection and free execution. Require at least two
  points of additional solves among all requests, one
  point on 4+ and one overall beyond the fixed and
  existing-value controls to pursue a live comparison.
  A missing example, an execution error, a program
  failing replay and an uncompleted run are distinct.
  Never synthesize or tune with dev or locked test.
  Record command, seeds, versions and artifacts
  under `checkpoints/learning-value-20261221/`, prefix
  `hpx` for discovery and `hpy` for transfer.
  2026-12-27 Pacific.

## Recovery works but the values were already available

**Do not add the inverse proposals.** On tune, the
best possible choice between ordinary search and
these extra programs could improve **72.16% to
75.26%** (+3.09 points, before rounding). On 4+
the corresponding figure is **61.95% to 63.72%**.
Every rescue also had at least one correct proposal
with a parameter already in the language or available
from fixed literal inference. The upper bound beyond
such parameters is 0.00 points on both groups. This
does not imply that a bounded solver would actually
find those programs with the fixed proposals.

| Parameter role | Testable | All practice probes correct | At least 80% on new probes | Perfect on new probes |
|---|---:|---:|---:|---:|
| Primitive | 97.96% | 15.31% | 18.37% | 13.27% |
| Learned compound | 99.22% | 27.34% | 28.91% | 25.78% |

* For `y = max(xs) − p`, the learner synthesized
  `p = max(xs) − y`. For `y = x × (p − 1)`, it found
  `p = (y // x) + 1`, with 99.22% recovery on fresh
  synthetic inputs. For each role, choose the proposal
  with best recovery in practice among those passing
  their displayed examples, breaking ties toward
  the first. Retain by the criterion on new arguments.
* The procedures offered a program on 42.96% of
  tune requests. All offers survived shown-example
  replay. With only raw inputs, the maximum extra
  solve rate was 1.37 points and 0.00 on 4+. Adding
  one operation gave the upper bounds above. Using
  only primitive roles could give 2.41 points overall.
  The contribution unique to compounds was at most
  0.69. Some new arguments worked too, but none
  gave an exclusive rescue. Parameters from ordinary
  constants alone covered 2.41 points.
* The comparison uses the first order of
  `cpr0-25000.json` and `cpr0b100000-25000.json`.
  The generator froze its candidate set before
  independent grading. The control checks the
  **availability of a value**. Choosing it could
  still be expensive. See `launch/hpx.py`, `launch/hpy.py`,
  `launch/hpycheck.py`, `hpx-discovery.json`,
  `hpy-offers.json` and `hpy-grade.json`.
  2026-12-27 Pacific.
