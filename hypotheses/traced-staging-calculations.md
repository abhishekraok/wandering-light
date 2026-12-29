# How much computation depends on just one argument?

## Before tracing ordinary search

**Can a learner split a program into stages
by watching its execution?** A program of x
and y might do substantial work on x alone.
If x recurs with different partners, that
work can be done once. [Selective memoization](https://arxiv.org/abs/1106.0447)
motivates tracking finer dependencies than
the arguments of an entire call. Here the
interpreter supplies the evidence during
ordinary problem solving. A previous study
[remembered constants](traced-optimizing-inventions.md#remembering-constant-computations-preserves-the-solutions).
[Predicting one answer from other answers](traced-sparse-sets-of-answers.md)
left most work in the more expensive programs.

* Use 100k one-pass verified practice,
  PCG and 96 inventions. Observe deployment
  on training tune with delayed evaluation,
  caching, 10% joins and type delays at 100k
  and 25k. Separate calls avoided by the
  ordinary transition table. On misses, first
  give away the entire fuel charge for a binary
  call if either argument has already occurred
  in the same position of that function. This
  is an optimistic ceiling for staging individual
  arguments within a request. Include failures.
* Then mark which inputs contributed to each
  value at the outer level of the interpreter.
  Count the charges to successful steps seeing
  the same one argument a second time at that
  instruction, separating constants, operations
  on both inputs and unsupported effects.
  Treat calls with their own stack, such as
  mapping over a list, as one instruction.
  Stop inference at arbitrary changes of stack
  effect. Separate learned functions from the
  original ones. This is a diagnostic of fuel,
  including the original charges on inner cache
  hits. It ignores the cost of analysis, lookup
  and storing results, and is no timing claim.
* Predict repeated single-argument work above
  10% of total fuel at 100k. Require that and
  5% at 25k before implementing a live shortcut.
  Require identical attempts, executions, paths
  and grades versus ordinary search and independent
  replay. If only constants recur, keep the
  earlier conclusion. No dev or locked test.
  Prefix `d28gz` in the main checkout under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A repeated argument is rarely enough

![Fuel used by work on single arguments](../reports/learning-value-20261221/when-one-argument-recurs.png)

**Stop before implementing this shortcut.**
At 100k, 33.79% of execution fuel went to
binary calls where one argument had occurred
before in the same position. The trace identified
only **3.54%** in steps reading that argument
alone, including 2.70% inside isolated loops.
At 25k the corresponding shares were 29.88%,
3.47% and 2.73%. Invented functions accounted
for 0.68% of the repeated work on the scale of
the full 100k fuel bill.

* A step here is an outer instruction, including
  all the work inside a map, filter or fold.
  Each stack slot carries a mask of the arguments
  supplying its value. A repeated step requires
  a previous successful visit to the instruction
  with the same contributing argument. At 100k
  the trace missed 15.03% of total fuel after
  failures or leaving the supported operations.
  This limits what we can conclude about other
  ways to share work.
* The ordinary transition table already handled
  71.22% of calls at 100k and 66.45% at 25k.
  Fuel refers to the remaining calls, including
  charges on inner hits. A repeated pair on
  a transition miss contributed 0.00% in both
  cases. All programs, counters and independent
  grades matched at 74.91% solved at 100k and
  73.54% at 25k. No index or final output fit
  in these profiles.
* Registration `1cbe2562`. See `d28gz-results.json`,
  `launch/d28gzgrid.py`, `launch/d28gzcreate.py`,
  `launch/d28gzstage.hpp`, `launch/d28gzentry.py`
  and `launch/d28gzcell.sh`. 2026-12-29 Pacific.

## Before testing whether trajectories meet

The trace lost track of 15.03% of fuel. Look
for a different kind of reuse that covers those
paths too. Two calls can arrive at **the same
remaining calculation** even if both inputs
changed. If the machine's entire state and
remaining instructions agree at an outer step,
a previously successful answer can replace
the rest of the execution. Check fuel suffices
and compare both answer and remaining charge
by replaying the original operation.

* Reuse the previous reference runs and model.
  At each cache miss, record all visited outer
  states. Match exact remaining code including
  captures and fuel prices. Try sharing within
  a function and across functions. Count the
  earliest hit per invocation with a successful
  continuation, with and without a minimum
  saving of 16 units. Compare the fuel reached
  by a single entry point just before a loop.
  Charge nothing for lookup or storage in
  this first diagnostic.
* As a second comparison, remember any successful
  outer step costing at least eight units with
  exactly the same instruction and state it
  can read. A loop reads only its arguments.
  When applying a quotation below a protected
  value exclude that value. Keep full state
  otherwise. Count the step once per invocation
  of that instruction. Report how much falls
  outside the previous trace and overlap with
  entire continuations separately. The two
  savings need not add.
* Require matching all stock decisions, counters,
  gross fuel, regrading and all successful hits.
  Expect little reuse of an entire state. Consider
  a live version for at least 15% of total fuel
  repeated in continuations at 100k and 10% at
  25k. For individual steps require at least
  10% of total fuel outside ordinary whole-loop
  caching at 100k to motivate new work. No dev
  or locked test. Prefix `d28ha`. 2026-12-29 Pacific.

## Full states meet too late to save much work

![Fuel reached by matching continuations and large steps](../reports/learning-value-20261221/when-calculations-meet.png)

**Skip the live cache.** At 100k, matching
the remaining calculation across functions
reached 2.39% of execution fuel. Matching
within each function reached 0.93%. For
a minimum saving of 16 units these fell to
1.63% and 0.47%. Checking only at the
first loop reached 0.68%, checking at every
loop 1.28%.

* Individual steps reached 29.54%, with
  1.43% of total fuel also covered by a
  continuation. Of total fuel, 6.71% lay in
  repeated steps outside the previous trace
  of binary calls. Whole loops accounted
  for 20.29% of total fuel. [Caching these
  loops](traced-selective-reuse.md#whole-loops-transfer-across-actions-more-easily-than-time)
  already showed how little time this saves.
  The remaining 9.26% includes 2.86% pushing
  quotations already prepared at setup and
  6.40% executing a quotation below a
  protected value. Neither screen passed.
* At 25k, all continuations reached 2.26%
  and within-function ones 0.81%. For the
  larger charges these were 1.53% and 0.40%.
  Repeated steps reached 29.91%, with 8.53%
  outside loops and 1.36% overlapping
  continuations. All shares here use the full
  outer fuel bill after transition hits. These
  include charges already avoided in the VM.
* In a private copy, reconstructed immutable
  states from their contents on every outer
  instruction. Exact instruction identity includes
  its precomputed value and cost. Every hit
  agreed on remaining fuel cost and output.
  Full charges and the earlier unclassified
  shares matched request by request, along
  with every program, work counter and grade.
  Training tune remained at 74.91% at 100k
  and 73.54% at 25k.
* Registration `b9f34dc5`. See `d28ha-results.json`,
  `launch/d28hagrid.py`, `launch/d28hacreate.py`,
  `launch/d28hastage.hpp`, `launch/d28haentry.py`
  and `launch/d28hacell.sh`. 2026-12-29 Pacific.
