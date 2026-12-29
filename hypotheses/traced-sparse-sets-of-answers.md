# Can the learner find a small set of answers that predicts all the others?

## Before choosing the programs to run from a table of demonstrations

[GO-MTL](https://arxiv.org/abs/1206.6417) and
[ELLA](https://proceedings.mlr.press/v28/ruvolo13.html)
learn a sparse shared basis for related tasks.
Here the basis must consist of programs we can
actually run. We observe many black boxes on
common arguments. On the next input we want
**every** answer. Which calls are needed?
A relationship like `q(x) × k + r(x) = x`
lets us skip either a quotient or a remainder.
More interestingly, a recovered answer can
help to reconstruct others.

* Take every profitable function from each
  one-pass learner on excluded training sources,
  including the long tail beyond the usual menu.
  Check the ordinary prefix. Only the input
  coordinates are free. Even simple library
  operations must be called if needed. No
  inspection of the functions, use counts or
  execution times by the learner. Break ties
  in supplied order and also try a shuffled
  presentation. Each argument signature shares
  one panel from the [reconstruction experiment](traced-keeping-new-functions.md).
* Infer every exact match or affine relationship
  with at most two other columns on that panel.
  Predict lists only at matching lengths, allowing
  a scalar beside a list. Include all failures.
  Compare aliases, single features, a bank using
  only earlier direct calls, and allowing earlier
  reconstructed answers too. Also try closing
  all available rules before paying for the next
  column, then choosing the call whose inclusion
  unlocks the most answers. Always compute a
  complete plan before seeing fresh results.
* Test every answer on fresh generated arguments,
  wider integers and lists, and a panel emphasizing
  small integers, ties and empty lists. Run
  arithmetic exactly, abstaining and paying for an
  original call when the recipe cannot be evaluated.
  Count an inferred failure where a teacher supplies
  a value, or the reverse, as a disagreement.
  Require all answers of a predicted function to
  match for credit, and report whole-table
  reliability. Recheck disagreements with independent
  bounded execution. Report original calls spared,
  unconfirmed shortcuts, direct dependencies and
  depth. Original calls here are equally priced.
* Expect to reconstruct at least 25% of the
  functions at 98% precision or better and cover
  5 points beyond single features. Predict another
  2 points over the bank restricted to earlier
  direct calls. Require at least those coverage
  gains before trying to amortize learning,
  execution and composition costs. This diagnostic
  tests sharing opaque functions. It makes no
  claim about search time. Training only, no
  dev or locked test. Prefix `d28gu` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Two features save more calls than a better order

![Predicting the other results in a shared batch](../reports/learning-value-20261221/learning-a-shared-basis.png)

**Use the simpler plan for further diagnostics.**
The most selective plan predicted 39.55% of
functions, 11.84 points above the best one-feature
plan but only 1.01 above combining earlier
direct calls. That misses the two-point screen
for paying to learn and execute a new schedule.

* In supplied order, 23.17% of all functions
  needed two or more inference steps in that
  plan. Yet 38.54% were predictable just from
  earlier direct calls and raw inputs. Reuse of
  intermediate results inside a chosen plan is
  weak evidence for needing that reuse. Choosing
  the next call by how many answers it unlocked
  added nothing over simply applying all available
  rules first. After shuffling, the choice added
  just 0.25 points.
* All inferred results agreed on the fresh,
  wider and stress inputs. Every argument's
  complete output table passed. No arithmetic
  fallback or independent disagreement check was
  needed. This is finite evidence within the
  probe interpreter. Agreement on undefined
  calls includes its execution limits.
* By original library, coverage with the
  most selective method was 29.82%, 43.17%
  and 43.75%. In aggregate it avoided 35.56%
  of actual teacher calls when delivering every
  output, versus 34.60% for the simpler direct
  bank. Argument signatures differ in how many
  fresh questions were available. This result
  assumes equal call costs and omits the cost
  of arithmetic and learning. No speed claim.
* Verified each ordinary prefix against its
  recorded learner. Registration `04e9e3b6`,
  `d28gu-frozen.json`, `d28gu-grades.json`,
  `d28gu-results.json`, `launch/d28guverify.py`,
  `launch/d28gubank.py`, `launch/d28gurules.py`.
  Training only. 2026-12-29 Pacific.

## Before bounding what any schedule could save

A plan may fail to save more calls because it
chooses badly or because the observations did
not suggest useful rules. These can be separated
without searching every order.

* Represent each discovered equation
  `c y = a x + b z + d` as a row with
  coefficient c on y and negative coefficients
  on the dependencies. Ignore offsets and free
  inputs. Order columns by evaluation order.
  For every inferred function take the row
  that was used. Within the inferred columns
  this submatrix is triangular with nonzero
  diagonal. Thus each saved call requires an
  independent row. The rational rank of the
  complete set of candidate rows upper-bounds
  skips in any acyclic schedule using these
  rules. This argument uses the dependencies
  alone, including for list-valued functions.
* Rebuild the graph from the original first
  panels, check their digests, and compute rank
  exactly. Verify the bound against both frozen
  orders and a synthetic case where the bound
  is loose. Report the gap as a share of all
  programs and of potential savings. Predict
  at most one percentage point headroom above
  the greedy plan. A larger bound would warrant
  a direct check of the remaining freedom. This
  applies only to the frozen rule family. No
  probe of new programs or timed trial.
  Prefix `d28gw`. 2026-12-29 Pacific.

## Every library reaches the rank bound

![Proof example and the bound on learned functions](../reports/learning-value-20261221/how-many-calls-can-be-saved.png)

**The more selective plan attained 100% of the
possible savings within the learned rules.**
The bound was 39.55% of functions overall and
tight separately for each argument signature
in each library. Applying all available rules
before buying the next column reached that
bound in the supplied order. It stopped at
39.29% when shuffled. The plan choosing calls
by the most additional answers reached 39.55%
in both orders.

This certifies optimality for a fixed set of
equations and equal call costs. It cannot rule
out a new representation that discovers more
relations. The rank can overstate potential
savings when several independent equations can
only be used towards the same target. The
synthetic check includes that case. On the
actual libraries we have both an upper bound
and an executable witness reaching it.

Rebuilt the equations from the same inputs and
answers, verified all frozen schedules and
computed rank by exact rational elimination.
Registration `76f6bb5e`, `d28gw-results.json`,
`launch/d28gwbound.py`. No dev or locked test.
2026-12-29 Pacific.

## Before pricing each skipped call by the work it avoids

Equal call costs gave a tight bound. If a
long loop and a short expression imply one
another, knowing which answer to ask for could
matter much more than the number of calls.
Use the frozen tables and rules above.

* For each task measure the mean VM fuel of
  direct calls on the original training panel.
  Give each column in the equation matrix that
  weight. The set of skipped columns must be
  independent, by the same triangular argument.
  Order columns by descending weight before
  elimination. The pivot columns maximize the
  weight of an independent set because each
  prefix contains as many pivots as its rank.
  This upper-bounds the fuel that any schedule
  can avoid. It gives no credit for the cost of
  learning or doing arithmetic.
* Pay for the complementary set. Apply known
  rules to exhaustion. If there is no way to
  orient all the equations, pay for the cheapest
  remaining column and continue. Also try simply
  buying the cheapest missing answer after
  applying the rules, starting with all answers
  that have no rule. Compare to the previous
  most-answers plan and the bank using only
  earlier calls. Keep the supplied order for
  ties. Freeze before measuring any costs on
  fresh, wide and stress panels.
* Evaluate exact agreement including failures
  and how much of the fresh direct fuel would
  have been avoided, charging fallback calls.
  Recompute the bound using evaluation costs for
  diagnosis only. Require 100% agreement and
  3 points more fuel saved than the previous
  plan for transfer. Expect at least one point
  over cheapest first to justify using rank
  for selection. This is a test of how much
  original work one could avoid, with arithmetic,
  compilation and learning excluded. No timing,
  dev or test claim. Prefix `d28gx`.
  2026-12-29 Pacific.

## Most of the skipped calls were cheap

![Calls avoided and the fuel they would have consumed](../reports/learning-value-20261221/cost-of-the-skipped-calls.png)

**Stop optimizing this order.** Choosing the
most expensive independent columns to predict
skipped 35.56% of the calls while avoiding
only 10.50% of total direct fuel. Either
of the simpler schedules came close. Choosing
by the number of new answers saved 10.46%
and asking for the cheapest remaining answer
first saved 10.48%. Even the direct bank
saved 10.04%. The gains miss both targets.

The weighted choice reached the 10.57% fuel
bound in training and the 10.50% bound with
fresh costs. Both were tight in every argument
signature. Training costs alone determined
the schedule. Every inferred output matched
including failures, without fallback. This
guarantee concerns a fixed order per signature
for the observed equations. It gives an upper
bound on direct fuel avoided before paying
for recombination and discovery. No end-to-end
timing or transfer claim follows.

The build cache rejected the instrumented
filename before executing it. A normal build
then measured fuel with the VM's existing
counter. It reproduced all direct outputs of
the ordinary evaluator. Registration
`c15cb821`, `d28gx.log`, `d28gxplain.log`,
`d28gx-frozen.json`, `d28gx-results.json`,
`launch/d28gx.cpp`, `launch/d28gxrank.py`,
`launch/d28gxcheck.py`. No dev or locked test.
2026-12-29 Pacific.
