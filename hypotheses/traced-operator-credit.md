# Can search learn which operations to stop spending time on as it runs?

## Registered 2026-12-20 Pacific

[Costly compositions](traced-expression-grammar.md) are predictable
from other searches. Try an even smaller solution. Keep a local
account for each operation and learn from what it costs and what
it contributes **on this problem**. There is no persistent state
across tasks. The original learned word prices and functions stay
frozen. The test of the new rule uses the same model and solver
with the rule disabled.

The motivation comes from [adaptive operator selection](https://www.cs.ubc.ca/~hutter/EARG.shtml/earg/papers08/pap333s1-dacosta.pdf)
and [novelty search](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/lehman_ecj11.pdf).
The question is whether rate of discovery is a useful signal of
progress when problem difficulty and the cost of running code
are both unknown. Use the smallest interesting statistic,
a new observable result on the frontier. The earlier
[curriculum experiment](traced-learning-progress.md) only used
which problems got cheaper between training rounds.

1. **Cost only.** Measure actual VM work at the time it occurs.
   For each proposed operation, compare the accumulated fuel to
   a small initial allowance plus a rate per proposal. If it is
   in debt, skip the proposal but replenish its allowance. A
   blocked word can become viable again. Check cost per attempted
   and per executed operation, total vs first-example fuel, and
   a static absolute limit on total work per word as controls.
   Try allowances 256, 1024, 4096 in units of mark-28 fuel,
   and refill rates 4, 16, 64 per candidate.
2. **Discovery credit.** Instead of or in addition to a flat refill,
   pay for a new full column of intermediate values that gets
   retained. Start small to account for delayed evaluation.
   Test a reward for each retained result of 32, 128 or 512 fuel.
   As a control, reward all proposals at similar average spend.
   Also try replenishing the allowance when a word becomes useful
   as an operand on another retained path. This can steer budget
   away from expensive operations with redundant output.
3. **Simple prior.** If useful, try giving likely words a larger
   initial allowance based on their existing learned cost. Compare
   uniform, frequency and conditional prices for the allocation,
   keeping proposal order fixed. Never alter the true fuel limit
   of a word, the eventual grader or its whole-program budget.

Use the same delayed search, 96 learned functions, lifts and 10%
joins. Keep the join phase unmodified, and account for delayed
execution, clock checks, skipped enumerator work and return.
Compare on tune at 10k and 20 ms with 50k ceiling, and 50k on
finalists. Match CPU and summed wall by allowing the cheaper
control 15k, 20k or more as necessary. Reinvest the savings in
more attempts and recheck with clocks in both orders. Compare
to the simpler of the two effective cost masks from the
[earlier screen](traced-expression-grammar.md#repeated-tuning-controls-and-plan-for-held-out-groups).
Predict that novelty credit buys more accuracy than cost alone,
with less offline training than a fitted mask. Require 1.5 points
improvement with no 4+ step regression at matched cost, or 20%
savings without accuracy loss vs delayed learned search.
Credit novelty only for a further 1 point or 10% savings over a
flat refill. Prefer a flat rule if similar and simpler.
Use grouped confirmation before dev. No locked test. New pilot
code and artifacts in `checkpoints/traced-open-20261220/`.

## First cost vs discovery comparison, 2026-12-21 Pacific

**Spending less on expensive words helps. Paying specifically
for a new result is still in doubt.** In the table each word
starts with 1,024 fuel. Refill is per proposed application,
including a skipped proposal. The proportional variant scales
the initial amount by 12 divided by learned word cost, clipped
to [0.5, 4]. Reward pays 512 fuel when a result with a new
column of values is retained. Operand reward pays the operation
at the root of each argument instead.

| Budget rule on tune | 20 ms | 4+ steps at 20 ms | 10k | 20k | 50k | 50k CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Disabled | 64.95% | 51.33% | 70.79% | 71.48% | 72.51% | 13.42 |
| 64 refill | 67.70% | 55.75% | 70.10% | 70.45% | 70.79% | 6.81 |
| 64 proportional | 68.73% | 57.52% | 70.45% | 70.79% | 71.13% | 6.38 |
| 64 and reward | 68.38% | 58.41% | 70.45% | 71.13% | 71.82% | 6.69 |
| 16 and operand reward | 68.04% | 56.64% | 70.45% | 70.79% | 71.48% | 6.24 |

A hard cap without replenishment at 256 or 1,024 gives only
57.73% or 65.29% at 10k. A first prototype wasted time scanning
all operand pairs even when a word could no longer run. Jumping
over the disabled word keeps the programs and attempts unchanged
in these checks. Paying smaller bonuses or debiting only the
first pair gave no consistent improvement. There was CPU contention
during these measurements, with 4.83% late returns in the clocked
calls, all counted as misses. All returned programs agree with
independent grading. See `launch/{credit-control.sh,credit-check.sh,ce-folds-b.sh,discovery-and-cheap.sh,credit2.py,credit2-src/}`,
`op-*.json`, `opfix-*.json`, `opms-*.json` and
`audit-{op10,opms}.json`.

### Recheck cost against discovery

The best refill and reward were on the high end. Test twice
and four times the flat refill, double and quadruple the
discovery bonus, and the strongest proportional rule. Use
1,024 initial fuel and uniform 64 as anchors. Compare to a flat
refill at similar compute. Repeat paired clocks in reverse order.
Check 20k vs 10k and 75–100k vs 50k. On the same host compare
the original and the protected offline mask in fresh processes.
Favor the simpler rule when they tie. Do not credit a novelty
bonus without the original threshold on the repeated comparison.
On held-out groups require a positive gain on 4+ steps and
overall at the same deadline or after reinvesting demonstrated
savings. Keep only methods that generalize with minimal setup.
