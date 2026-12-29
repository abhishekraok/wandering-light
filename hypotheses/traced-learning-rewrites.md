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
