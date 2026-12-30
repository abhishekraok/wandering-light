# Can earlier searches rule out a final step on a new task?

## Before postponing calls using a single example

A searcher knows a list of numbers must go through
at least one more operation to become a list of
strings. Can it learn similar bounds on **values**
without knowing the machine? [Pattern databases](https://onlinelibrary.wiley.com/doi/10.1111/0824-7935.00065)
use distances in a simpler space. Here take the
smallest useful step. If a call has already mapped
one item to the wrong value elsewhere, it cannot
finish this request at the matching item. The
earlier [coarse forecast](traced-learning-abstract-executions.md)
used the endpoints to price calls for the entire
search. Here apply a learned fact at each state.

* Use the typed discovery stream with the same
  initial equal prices, relational learner and
  type bound as the [inverse study](learning-to-undo-search.md).
  Start with forward search, then include learned
  inverses if it helps. Freeze the observations
  after the first 12.5% of requests. Never use
  function definitions, expected solutions or
  distances to decide. The execution interface
  applies the same deterministic function to each
  item. Learn facts only from completed calls.
  Store exact input and response by operation
  on aligned items of simple built-in types
  (integers, booleans, strings and bytes).
  Check repeat consistency. Do not assume a
  failed list call identifies a failing item.
* Use the first coordinate only for the main
  measurement. Check all supported positions too.
  Before executing an operation of the desired
  result type, look up an item. If a response is
  known to differ, the program would need at
  least one more step. Increase the priority
  cost by the cheapest **nonempty** type path
  from the target type back to itself. Use no
  increase when there is no such path. Charge
  the usual operation price on execution.
  Keep the operation eligible. Reopen a state
  reached at lower path cost. Compare the old
  order and delaying the same number of final
  operations selected without the learned
  correspondence. Independently check proposed
  paths and audit known responses against live
  executions, including delayed calls.
* First screen on the original stream in order
  zero at a limit of 256 calls, including the
  initial learning batch. Predict fewer executions
  per solve and more solutions. Require +0.50
  solve points overall, a positive change on
  longer tasks and a lead over the matched
  delay to pursue full timing. Require improvement
  after adding learned inverses for a claim
  about the stronger solver. Try the first
  position before all, keep both in the record.
  No stack, dev or test tasks. Evidence in
  `checkpoints/learning-value-20261221/`,
  prefix `d28qk`. 2026-12-30 Pacific.

## A single item can rule out a final call

![Observed mismatches let other calls go first](../reports/learning-value-20261221/ruling-out-the-last-step.png)

**Time the rule using all available items.**
A prior mismatch means an operation cannot finish
a search from this state. There is no need to know
whether its output is a useful intermediate. The
original learner saw the same initial requests.
The new one also remembered item responses from
successful executions in that prefix.

| Search at 256 calls | Delay using | Solve | 4+ | Calls per solve vs same search |
|---|---|---:|---:|---:|
| Forward | None | 36.01% | 4.79% | 100.00% |
| Forward | First item | 38.46% | 7.47% | 89.66% |
| Forward | Matched random | 35.74% | 5.63% | 101.03% |
| Forward | All | **39.36%** | **7.98%** | **86.28%** |
| Forward | Matched random | 35.48% | 5.63% | 102.18% |
| Learned inverses | None | 39.89% | 11.25% | 100.00% |
| Learned inverses | First item | 41.01% | 11.92% | 96.56% |
| Learned inverses | Matched random | 40.05% | 11.75% | 99.67% |
| Learned inverses | All | **41.54%** | **12.26%** | **94.71%** |
| Learned inverses | Matched random | 39.95% | 11.50% | 99.99% |

* Using all items gained 3.35 points [2.55, 4.20]
  forward and 1.65 [0.80, 2.50] with learned inverses.
  Gains over the matched random rule were 3.88 [3.03,
  4.79] and 1.60 [0.85, 2.34]. Each random control
  delays as many compatible final calls at a given
  state as the rule immediately above it. The
  subsequent states visited differ. Where delay
  makes a cheaper path arrive later, reopen that
  state. This happened on 0.32% and 0.16% of
  forward attempts respectively.
* These are descriptive 95% intervals resampling
  input roots from one stream ordering. Earlier
  successes can affect later searches. Actual calls
  include the initial 12.5% of requests and any
  backwards search and final suffix replay. Timing,
  collecting the table and independent checking
  remain to be priced.
* The original queue agreed exactly on programs and
  calls. All submitted paths replayed. Repeated
  observations and every observed response checked
  during search agreed. No delayed call under the
  learned rule was a direct solution. Registered
  in `6b788e49`. See `d28qk-frozen.json`,
  `d28qk-results.json`, `d28qk-undofrozen.json`,
  `d28qk-undocheck.json`, `launch/d28qkcore.py`,
  `launch/d28qkgrid.py`, `launch/d28qkscore.py` and
  `launch/plot-ruling-out-the-last-step.py`.
  2026-12-30 Pacific.

## Before pricing the memory and each lookup

* Time the rule using all supported items. Keep the
  original prefix and updates, type bounds, and
  any inverse calls. Run the public solver as control.
  Group calls with the same priority for speed.
  Check solutions and attempt counts against the
  original screen in order zero. Record a separate
  bill for collecting responses, using them and
  independently replaying submissions as part of
  each run. The primary bill is total CPU and elapsed
  for a fresh process including loading, learning,
  execution and verification. Keep measurement-only
  audits outside these times. No probes besides
  calls the search already made.
* First use 256 calls in order zero on the original
  typed discovery stream. Run ordinary and delayed
  search forward, then with inverses. Give the
  cheaper ordinary method 12.5%, 25%, 50% and
  100% extra calls as needed to cover both costs
  of the delayed method. Double after that if
  necessary. If ordinary search already costs at
  least as much on both clocks keep its original
  limit. Select on costs alone.
* For each setting ahead by at least 0.50 solve
  points with no 4+ loss at the covering cap,
  repeat using orders 0, 1, 2 in rotation on both
  streams, starting empty even on changed targets.
  Compare median bills for each stream. Use
  task-weighted means over orders, resample input
  roots together, and report variability across
  orders. Recompute the crossing. Require a positive
  lower 95% bound overall at covered costs and a
  positive 4+ change on both streams to use this
  elsewhere. Otherwise inspect the cost of the
  lookup and test a cheaper way to realize the
  same priority decisions before broadening.
  These are discovery streams with shared roots
  across destinations. No stack or test tasks.
  Prefix `d28ql`. 2026-12-30 Pacific.
