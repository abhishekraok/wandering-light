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
