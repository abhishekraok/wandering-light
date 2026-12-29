# Can a learner improve the implementation of a skill by imitating it?

## Before learning substitutions across programs

Once there is a working program the learner can make
its own examples without new labels. Can it find
a **different calculation** with the same behavior
that costs less? Earlier [scheduling](traced-optimizing-inventions.md)
kept every opaque operation. [Comparing whole inventions](traced-same-function.md)
found some duplicates. Here search for cheaper
implementations at any level of the tree, learn a
table of substitutions, and try it inside new solutions.
This takes inspiration from [Ruler](https://arxiv.org/abs/2108.10436)
and [superoptimization](https://doi.org/10.1145/36204.36194).
Tested agreement is conjectural. No rewriting of
actual submissions outside the experiment.

* On the first `d28z00` practice archive keep every
  expression with one or two typed holes in verified
  programs. A hole can stand for the result of an
  arbitrary subcomputation. Reuse the [invention
  mechanism](../experiments/traced_fragments/library.py)
  including tied holes. The original implementation
  is always available. Seek alternatives in the same
  collection plus any base operation on the arguments.
  Also try all trees with two base operations, using
  every hole and no additional leaves, including
  repeated arguments and constants from the vocabulary.
  Preserve argument order at call sites. Do not model
  the internals of an operation.
* Use [independent synthetic arguments](traced-same-function.md)
  with seed zero to discover matches. Require the
  same values and failures, at least eight successes
  and some variation. Permit screening on an initial
  subset before checking the whole discovery panel.
  Compare expanding the original expression and every
  candidate with the **same** symbolic movement
  optimizer. Rank by mean interpreter fuel on the
  successful discovery probes, preferring fewer uses
  of arguments when tied. Disallow extra uses of any
  hole and require strict savings. Freeze before
  testing on a second, disjoint panel. Independently
  check matched values and costs with the ordinary
  Python machine. Report disagreement and failures
  of coverage on the new panel. Do not filter the
  primary table with these checks.
* Apply once bottom up on the verified new programs
  in `d28z00b200000`, whose generating sources were
  excluded from practice. At competing matches prefer
  the largest predicted local fuel saving. Expand the
  student's calls into their definitions for **both**
  the movement-only control and the candidate. Compare
  also to leaving functions intact. Count any failure
  of the inlined baseline separately. Check every
  program on all its original examples, including the
  grading inputs. Grade only after choosing rewrites.
  Report changes to behavior, share of answers changed
  and actual fuel across the workload. On a mismatch
  give no saving. The learner can query its old
  implementations. It cannot ask the evaluator which
  change to make.
* Expect at least 10% of learned substitutions to
  occur in new solutions and at least a 5% reduction
  in total fuel relative to movement alone. Require
  that fuel gain with no observed regression to time
  the cost of learning, rewriting and repeated use.
  For a smaller gain check whether it concentrates
  on a recurring expensive calculation. If so, test
  that separately before any general claim. This
  concerns execution of learned answers. A benefit
  to **search** needs a separate comparison with
  training and deployment charged. No dev or locked
  test. Prefix `d28am` in
  `checkpoints/learning-value-20261221/`. 2026-12-29 Pacific.

### How much can argument order explain?

The first training matches include swapping the
arguments of an operation known to commute. For
example the machine evaluates `add(x,1)` more cheaply
than `add(1,x)` when x is on top. The archive
canonicalizes some commutative operations when it
builds trees. A gain could just be undoing this choice.

Before checking fresh inputs or new solutions, split
the richer table into substitutions that preserve the
entire tree up to declared commutativity, and all
other substitutions. Measure both separately using
the same canonical baseline. As a further control
enumerate argument orders using declared commutativity
alone on each inlined program. Choose the order with
shortest compiled code, keeping the original order
on ties. If more than 256 variants would be required,
keep the baseline. Also try that optimization after
rewriting. Report actual fuel. Require a gain beyond
that control before attributing a benefit to changing
the computation. This extra check is motivated by
inspection of the integer training substitutions.
Prefix `d28am`, 2026-12-29 Pacific.

## A fresh panel misses errors that new callers expose

![Checking a faster implementation](../reports/learning-value-20261221/learning-rewrites.png)

One learned substitution simplified
`8(x−y) + 9y` to `8x + y`. The simpler version used
**70.00% less fuel** on a new panel and returned
identical answers. The search saw the operations
as opaque. It had no rules for algebra. The law did
not occur on the new workload.

**Every substitution** from the richer table agreed
on the fresh panel, including failures. 98.98%
also had sufficient coverage and a fuel saving.
The bounded Python evaluator confirmed the panel
results. On new tasks the richer table was used on
29.66% of previously correct solutions. Of the
changed solutions, 4.49% no longer worked. Even
checking the shown inputs would have left 0.57%
of all the original solutions broken on grading
examples. Do not use this table in the solver.

| Implementation | Learned substitutions reused | Behavior preserved | Fuel saved |
|---|---:|---:|---:|
| Original submissions | — | 100.00% | −1.03% |
| Optimize moves, calls intact | — | 100.00% | 1.33% |
| Inline, optimize moves | — | 100.00% | Reference |
| Also choose commutative order | — | 100.00% | 0.32% |
| Substitute from archive and base operations | 25.93% | 100.00% | 0.13% |
| Include two-operation alternatives | 40.82% | 98.67% | 1.39% |
| Only learned argument swaps | 51.28% | 100.00% | 0.20% |
| Only other substitutions | 35.59% | 98.67% | 1.19% |
| Full table then choose commutative order | — | 98.67% | 1.52% |

Reused is the fraction of a table's rules applied at
least once. Fuel sums over all displayed and grading
examples of verified solutions, crediting no saving on
a regression. Callers touched by the full table used
21.98% of baseline fuel. The largest contribution,
taking a singleton via the head instead of a prefix,
accounted for 21.73% of the overall saving, about
0.30 points. Its reach was only 0.38%. This is a
share of a small reduction, with no evidence of
whole-job savings. Do not time or deploy these
rewrites.

One source split, with newly generated operands from
the same procedure as discovery. Fresh operands can
share a blind spot. Examples include missing a
boundary value and failing to pair a list with a number
that occurs repeatedly in it. See `d28am-rules.json`,
`d28am-results.json`, `launch/d28amlearn.py` and
`launch/d28amtest.py`. The logs are `d28amlearn.log`
and `d28amtest.log`. Low-priority untimed work overlapped
part of the repeated deployment study on separate
logical CPUs. 2026-12-29 Pacific.

## Before generating related inputs to challenge a learned rule

For a claimed equivalence, one counterexample is
decisive. Draw a list and an integer independently
and one might never test a repeated member of the
list. Instead choose an input together with a value
computed from it. Use the operations of the machine
itself, as in [feedback-directed test generation](https://homes.cs.washington.edu/~mernst/pubs/feedback-testgen-icse2007.pdf),
and start with cheap expressions as in [SmallCheck](https://doi.org/10.1145/1543134.1411292).
The idea is to generate *joint* inputs with short
programs. No knowledge of a list, an equality or an
arithmetic operation beyond the available signatures.

* Keep the richer `d28am` table frozen. Ask each
  substitution about up to 32 more argument tuples.
  Draw every nullary output, then close under a
  single application of each base operation on
  available values of the correct kinds. Sample
  without replacement up to 64 input tuples per
  operation per round. Allow three rounds and the
  previous small-value limits. Retain connections
  from each argument to the returned value and
  between a value and itself. For each signature
  choose distinct tuples from the earliest rounds,
  randomizing ties. A unary test uses a value on
  its own. For a pair use the two ends of a
  connection in either legal order. Include inputs
  even if sampled before. Reject a substitution on
  any mismatch, including a failure on just one side.
* Compare with independent `xfs` arguments, drawing
  from the new values without connections, and
  shuffling the second arguments of connected pairs
  to preserve both margins. Keep any resulting
  duplicates. At each setting also check the first
  eight probes. Repeat discovery seeds 1 through 5.
  Independently replay every flagged discrepancy.
  Check how much of the learner's table gets
  refuted and how much useful work remains, applying
  surviving rules to the same new callers. Check
  each changed answer again and include newly
  exposed regressions. Also count confirmed errors
  on unobserved combinations by pooling the
  counterexamples across methods. This last measure
  favors methods that contribute many new examples.
* Expect the short computations to catch at least
  half of the workload regressions. Expect connected
  tests to refute more binary rules than shuffling
  the same values on every seed. Require both effects
  and retention of at least half the original fuel
  saving to test on separately learned tables. These
  diagnoses were motivated by failures in the same
  data. Even a perfect result cannot establish an
  equivalence or a traced solve gain. No dev or test.
  Prefix `d28an`. 2026-12-29 Pacific.

## Cheap inputs expose the failures that random probes missed

![Related and independent inputs as tests of substitutions](../reports/learning-value-20261221/short-program-tests.png)

**The smallest computations found 85.71% of the
regressions.** Shuffling the second argument preserved
this entire benefit. The empty list alone challenged
several rules. For instance `len(x) − 1` gives
−1 but `len(tail(x))` fails on that input. A newly
sampled panel of the same kind as discovery did
little. Sampling uniformly from the new generator's
outputs missed every error.

| Extra probes | Rules refuted | Binary rules refuted | Original answers still correct | Fuel saved |
|---|---:|---:|---:|---:|
| Original generator | 0.41% | 0.77% | 98.67% | 1.39% |
| Independent from new generator | 0.00% | 0.00% | 98.67% | 1.39% |
| Early rounds, shuffled | 9.59% | 6.54% | 99.81% | 1.02% |
| Early rounds, connected | 10.82% | 8.85% | 99.81% | 1.01% |

The table averages the full allowance over generator
seeds. At a quarter of that allowance connected
probes already gave 99.81% and saved 1.02% of fuel.
There were no newly broken answers. At full allowance
the connected probes retained 72.82% of the initial
fuel saving. They caught 81.54% of all refuted rules
pooled across the experiment, against 72.31% with
shuffling. Every reported disagreement was also
found by the Python machine.

The pair `([4,4], 4)` disproves both treating
removal of one occurrence as removal of every
occurrence and dropping deduplication before
counting matches. Connected inputs exposed these
where the other generators missed them. But the
advantage over shuffling on binary rules tied on
one seed. That misses the consistency criterion.
No further tables. The data originally motivated
these controls, and a wrong answer remains.
Do not infer correct substitutes from agreement
on these examples. See `d28an-probes.json`,
`d28an-results.json`, `launch/d28angrid.py` and
`d28angrid.log`. 2026-12-29 Pacific.

## Before learning which constants have to change together

A **single equality** can hold for a family of
computations. From the earlier shortcut with 8
and 9, can the learner infer what should happen
to 9 when 8 changes? Varying just one would break
the equality. Try to synthesize how they covary
from calls alone. This is about the domain of a
discovered rule. No application to more answers.

* Keep all earlier two-operation table entries with
  an integer literal on the original side and at
  least two occurrences across the pair. Treat every
  distinct original integer as a possible parameter
  in turn, tying equal occurrences on both sides.
  Also separate mere permutations of declared
  commutative arguments. These dominate the archive.
  We have inspected the expressions, so this is a
  pilot with known positive examples.
* Replace the parameter with a new value. Try leaving
  the other literals alone, moving them all by the
  same amount, or learning a map independently for
  each other literal. The learner can leave a value
  alone or call any unary integer operation from
  the ordinary lifted vocabulary on the parameter.
  Require recovery of the observed value at the
  original setting. Prefer fewer changes and break
  ties by name. The shift control is supplied with
  subtraction and addition.
* Vary the parameter over −2, 0, 1, 2, 3 and 5.
  Reuse the old discovery inputs plus the short
  [related programs](#cheap-inputs-expose-the-failures-that-random-probes-missed)
  with seed 6. Require equality of outputs and
  failures at every setting including the anchor,
  a varying result over inputs for at least two
  new settings and a change on some common input
  across new settings. Freeze before testing on
  −31, −7, −1, 4, 9, 17 and 29, omitting the old
  setting. Use the second panel plus short probes
  at seed 7. Audit all predictions with the bounded
  Python machine. A mismatch or inadequate coverage
  loses the entire proposed rule.
* Predict recovery beyond tied values on the
  arithmetic shortcut and on the comparison of
  strict and inclusive filters. Expect a fixed
  shift to be enough there. For a broader test
  of the idea require at least one confirmed gain
  beyond tied values outside a declared permutation
  and no false extrapolation by the learned map.
  Then test on a family generated independently
  of this archive and include the shift control
  again. No dev, tune or test. Prefix `d28as`.
  2026-12-29 Pacific.

## Varying the numbers recovers a family of shortcuts

![From an instance to a rule](../reports/learning-value-20261221/parameter-families.png)

From a match at 8 and 9 the learner inferred
`a(x−y) + (a+1)y = ax + y`. Starting instead from
the other coefficient it found the predecessor.
It also changed a filter for integers ≥ a to one
for integers > a−1. All proposed changes agreed
on new inputs and new parameter values, including
failures. The learner only had opaque unary operations.

| Confirmed change per rule and choice of parameter | All | Excluding argument swaps |
|---|---:|---:|
| Tie equal values | 82.76% | 37.50% |
| Shift all by the same amount | 89.66% | 62.50% |
| Learn what else to change | 93.10% | 75.00% |
| Union of tying and shifting | 93.10% | 75.00% |

The gain over shifting alone came from leaving
the literal 1 fixed when varying the divisor in
`1 + div(x,2) = inc(div(x,2))`. Every gain over
tying came from a unit shift. The union is a
descriptive ceiling over the simple controls.
Counting both orientations of the first law and
having inspected these examples make the pilot
especially weak as evidence for a general method.
The check for a broader experiment passed.
See `launch/d28asgrid.py`, `d28as-fit.json`,
`d28as-results.json` and `d28as.log`. 2026-12-29 Pacific.

## Before asking which parameterized calls can collapse into one

Look for a law of the form
`A(B(x,a),b) = C(x,f(a,b))`. If it works for a
large input x, the learner can replace whole passes
over the input by combining the parameters. This
is related to [Hydra](https://2024.splashcon.org/details/splash-2024-oopsla/27/Hydra-Generalizing-Peephole-Optimizations-with-Program-Synthesis),
which synthesizes generalizations of compiler
optimizations and verifies them. Our procedure
can only run queries. It has no formal semantics
of the individual operations.

* Use all binary operations in the lifted base
  vocabulary taking an integer last and preserving
  the type of the first input, detected by execution.
  Separate scalar and list problems. At a=2, b=3
  find every triple agreeing for a literal c from
  the vocabulary, including failures, requiring
  variation over x. Keep each triple once with all
  of its matching literals. This gives a common
  denominator **before** any map is learned.
* Run interventions on the square −1 through 5.
  Use integers −12 through 12, the empty list,
  singleton and repeated-value lists, rising and
  falling sequences and random short lists over
  these integers, seed 0. Require agreement on
  every cell, variation with x, and changes with
  both parameters on common defined inputs. Use
  ordinary bounded calls with fresh fuel per
  operation. Try each binary integer operation
  in both orders as f. Require an integer on
  the whole square, with a matching literal at
  the anchor. Break ties by length, name, order.
  Also try projecting either parameter or keeping
  c fixed, all affine shifts from an anchor with
  coefficients −1, 0 or 1, and copying an operation
  from the triple where applicable. Report gains
  beyond their union. This includes shifting
  by either parameter as in the pilot.
* Freeze before challenges on a disjoint parameter
  grid (−7, −4, −2, 6, 7, 9, 11) with integers of
  magnitude 13 to 40 and fresh lists up to length
  40 drawn over −40 through 40. Include simple
  lists, seed 1. Require the same coverage and
  perfect agreement, including failures. Audit
  predicted laws with the ordinary bounded Python
  machine. Give no credit for a rule with a
  disagreement. Show failures and separate total
  laws on the tested domain from partial ones.
* Predict the learned map will add at least five
  percentage points in confirmed coverage beyond
  the simple controls on lists and achieve 90%
  or better precision on both domains. If so,
  study the benefit and cost when **repeated**
  calls need to be composed. First check reach
  on ordinary solutions. Keep an explicit
  synthetic test separate for infrequent laws.
  Otherwise inspect counterexamples before going
  further. No tune, dev or test. Evidence prefix
  `d28at`. 2026-12-29 Pacific.

## Learning how successive filters combine

![Combining the parameters of two operations](../reports/learning-value-20261221/combining-parameters.png)

The learner discovered that two lower-bound filters
can share one pass with the maximum of the bounds.
Taking a prefix twice needs the minimum. Multiplying
each element twice needs the product. Those are
consequences of running the operations. There was no
table of how to combine them. The list gain beyond
the controls was **4.80 points**, with **88.64%**
precision. Both fell just short. On scalar problems
the controls covered every success.

| Parameter choice | Confirmed, integers | Confirmed, lists | List precision | Confirmed and total on lists |
|---|---:|---:|---:|---:|
| Constant or projection | 0.00% | 0.00% | — | 0.00% |
| Affine shift | 15.19% | 9.59% | 65.00% | 5.54% |
| Copy a participating action | 6.96% | 0.00% | — | 0.00% |
| Search for an integer action | 13.92% | 14.39% | 88.64% | 9.96% |
| Union | 18.99% | 14.39% | 72.22% | 9.96% |

Coverage counts operation triples with a match at
the original settings. Precision divides confirmed
triples by proposed ones. The union credits any
surviving option. Total means neither calculation
failed on either panel. Among the learned rules
the projection and shift controls could not
reproduce, taking the greatest common divisor
combined successive tests for which numbers divide
a given parameter. This rule was partial.

**The first counterexamples were resource limits.**
Replayed the first mismatch of each failed prediction
just to diagnose the cause. For 80.00% of failed
learned rules a call collecting indices had run
out of fuel. Increasing the per-call limit restored
agreement on those examples. The rest involved an
intermediate power larger than a signed machine
integer. With ordinary Python values and fuel,
100.00% of those examples agreed. All the first
mismatches for the affine rules also disappeared.
The two machines agreed on every bounded check.
Replaying only the first mismatch cannot establish
the rules under different limits. Keep the original
scores and stop before testing speed on repeated calls.

The capped service completed despite a terminal
disconnect. See `d28at-fit.json`, `d28at-results.json`,
`d28at.log`, `study-d28at.log`, `launch/d28atgrid.py`,
`d28atdiag-results.json` and `launch/d28atdiag.py`.
2026-12-29 Pacific.
