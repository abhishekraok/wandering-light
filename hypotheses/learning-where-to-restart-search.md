# Can a learner recognize when to search from an intermediate result?

## Before sharing work between starting points

**A useful intermediate result can be expensive to
reach.** Must every extension of it still compete as
if it had to pay for the entire past again? Giving
unlimited priority to predicted intermediates crowded
out other solutions [on the stack](traced-predicting-intermediates.md#the-new-inputs-displace-more-solutions-than-they-add).
Try allocating a share of search to a value only
when the solver itself finds it. Give it a weight
learned from the many earlier values that never led
to the submitted solution, as well as those that did.

[Orseau, Hutter and Lelis](https://arxiv.org/abs/2612.27053)
use many possible roots in Levin tree search. Their
Equation 5 compares the price of a suffix relative
to the weight of each possible starting point. To
test the idea cheaply, first use the [typed
chain solver](../experiments/typed_prices.py).
It can change the priority of a new state without
moving already scheduled work. Keep the type bound,
integer action prices and first visit per state.
Omit the extra suffix depth factor. This is a
heuristic for a graph with merged states, with
no tree search guarantee.

* Use the [earlier stream](learning-when-a-call-cannot-finish.md)
  of typed requests, equal prices in the first
  12.5%, then the same relational price learner
  updated from submitted paths as the prefix doubles.
  Use 256 primitive calls including failures. Start
  with forward search. Record a training example for
  each new nonterminal state reached during the first
  stage. Mark it positive only if its path is a proper
  prefix of the submitted answer. Include failed
  searches as negatives. No known solutions, new
  probes or grading labels. Freeze this predictor
  after the first stage. Each method still learns
  action prices from its own subsequent solutions.
* Estimate the probability v that a state will be
  useful by pooling earlier visits. Start with the
  global rate. Refine by current and goal types,
  then by the last action and goal type. For a
  value-specific forecast also split by agreement
  with the goal on any aligned item and repetition
  of a value that would have to map to different
  answers. Limit exact comparisons to simple scalar
  types as in the earlier work. Use 16 observations
  of the previous mean as smoothing in each group.
  Also try the average estimate from individual
  aligned item pairs conditional on their types,
  shrinking toward the type rate. These are
  predictions of utility, never grounds for pruning.
* At the original input start with paid price 0
  and total weight 1. At each new intermediate
  use w = v divided by the new total including v.
  Replace its cumulative price by the minimum of
  that price and rounded −2 log w before scheduling
  extensions. Thus the total discount available from
  confident predictions diminishes as more compete.
  Keep ordinary ties within a popped priority group.
  Compare each level of pooling, a global rate
  with no features, and shuffling target positions
  for item predictions. Also try quarter and
  fourfold weights for the value-specific rules,
  clipping the rate at one before normalization.
* Verify original decisions, witness replay, call
  charges, positive labels and the minimum over
  suffixes independently. Score the whole stream,
  later requests and longer paths in the earlier
  split. Pair by source. Predict that values improve
  on a constant rate. Advance any rule gaining at
  least a point overall with positive paired 95%
  lower bound and improved long solves, favoring
  unit scale and the simplest qualifying estimator.
  Require improvement over shuffling to credit
  item alignment. Compare against the existing
  learned delays and inverses, repeat on a second
  order and pay for learning and scheduling before
  recommending a change. Look for a transferable
  mechanism on the stack. No traced dev or locked
  test. Prefix `d28re` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## The unrestricted priority update exhausted memory

The initial stage matched the existing solver, the
positives were verified by replay, and the ordinary
condition reproduced its archived decisions. In the
first restart condition, using a constant learned
rate, workers repeatedly hit the memory limit and
were replaced. Stopped the scope. This condition
and the study are incomplete. No score. The timer
reported success even though the scope journal
recorded out-of-memory kills. The journal identifies
the scope, not which generated expression caused it.
Registered in `ad30d377`. See `d28re.log`,
`study-d28re.log`, `d28re.time`, `d28re-base.json`,
`launch/d28regrid.py`, `launch/d28recore.py` and
the user journal for `run-u55886.scope`.
2026-12-30 Pacific.

## Before limiting the amount of earlier work a chain can forget

A new state can claim a similar restart price to
its parent. Repeating this can keep a deep chain
near the front of the queue. Call budgets alone
do not bound the work of constructing large values.

* Use the same stream, learning rules, controls and
  outcome criteria as above. Limit the complete
  chain to depth eight including in the control.
  Ordinary submitted paths previously ended by
  depth five. Check both paths and work against
  the unrestricted **ordinary** archive. Record
  when the new depth limit actually prevents
  scheduling a nonterminal state.
* Primary restart toll is the larger of the earlier
  toll and the undiscounted path price minus six.
  A chain may claim at most six price units of
  total discount. Verify against enumerating each
  starting point with its adjusted toll. Include
  the original constant-rate and value-specific
  priorities under the same depth limit as
  diagnostics, and compare dividing the original
  rate by squared chain depth. These diagnostics
  use unit scale. Charge all failed calls.
* Keep the memory scope. Let a worker death fail
  its whole run, and persist each completed condition
  before starting the next. No dev or test.
  Prefix `d28rf`. 2026-12-30 Pacific.

## Restarting helps on long paths but falls short overall

**Keep ordinary priorities.** The best bounded rule
found more long solutions inside the call budget,
but the overall gain fell short of a point and its
source-paired 95% interval includes zero. No timing
or deployment claim.

![Solve and calls per solve for learned priorities](../reports/learning-value-20261221/restarting-from-values.png)

| Price of restarting | Overall | Long | Later | Calls per solve vs ordinary |
|---|---:|---:|---:|---:|
| Ordinary | 36.01% | 4.79% | 36.78% | 100.00% |
| Constant rate | 35.74% | 6.05% | 36.47% | 100.55% |
| Types | 35.80% | 6.21% | 36.53% | 100.54% |
| Previous action | 35.16% | 5.96% | 35.81% | 102.42% |
| Value | 36.17% | 6.47% | 36.96% | 98.46% |
| Aligned pairs | 36.12% | 6.72% | 36.90% | 98.91% |
| Value at quarter weight | 36.81% | 7.05% | 37.69% | 96.74% |
| Quarter weight, shuffled | 35.96% | 6.05% | 36.72% | 99.98% |

Long means a reference path of at least four steps.
Later excludes the initial 12.5% used to learn restart
weights. At quarter weight the value rule gained 0.80
points [−0.11, +1.70] over ordinary and 0.85
[+0.16, +1.54] over shuffling. The +2.27
[+1.18, +3.36] long gain over ordinary includes
a benefit already available from a constant rate.
These are pointwise comparisons after looking at
several variants in one order.

The bounded value rule at unit scale spent 50.80%
of calls extending discounted states. At the same
scale, removing the bound dropped solve to 32.13%
and the depth limit blocked a state on 43.83% of
requests, compared with 0.37% for the bounded rule
and 0.32% for ordinary. Dividing weights by depth
squared recovered 36.76%. A priority that often
lets a descendant restart as cheaply as its parent
can consume the call budget on just one branch.

All ordinary programs and call charges matched the
unrestricted ordinary archive. Verified the prefix
targets against executed states, compared each updated
price to the minimum over all candidate starting
points, counted calls at execution and replayed
submitted paths. Scored after freezing. See
`d28rf-results.json`, `d28rf-frozen.json`, the
condition files listed there, `launch/d28rfcore.py`,
`launch/d28rfgrid.py` and `launch/d28rfscore.py`.
Registered in `10a649ce`. 2026-12-30 Pacific.
