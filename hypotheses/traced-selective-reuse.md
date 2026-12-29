# Can search learn which inner computations to remember?

## Before the pilot, 2026-12-21 Pacific

The [solver](../experiments/traced_fragments/search.cpp) already
remembers the result of an entire operation on a particular
argument tuple. An operation such as a map can spend most of
its time applying the **same inner function** to inputs shared
by many apparently different calls. The [typed chain
experiment](search-learning-across-machines.md#sharing-repeated-work-recovers-part-of-the-loss)
found repeated work, but looking up every result cost too much.
Use a small, exact cache with a decision about when to use
it. Related principle in [Selective Memoization](https://arxiv.org/abs/1106.0447).

Test the hypothesis that measured cost and reuse within
search can pick useful subcomputations at low overhead.
Keep the scope of a table to one request. Target isolated
calls with one result on fresh arguments (map, filter and
fold) in the native exploratory solver. These have explicit
input dependencies. The learned policy and action order
remain fixed. Key by function body, depth, arity and all
argument IDs. Store only successful single-value answers.
Reproduce the fuel charge on hits. Preserve time checks and
the original limits. Record memory cost. No change to the
grader or the execution contract.

* Compare the original implementation, unconditional
  direct-mapped caching, storing expensive results and an
  adaptive version that predicts whether to try a cache
  from earlier costs or reuse. Include a disabled build.
  Start with 4096 and 16384 entries. No corpus-dependent
  whitelist. Check equivalence of first answers, work,
  charged fuel where available and independent grades.
  A disagreement at a deterministic cap needs investigation
  before claiming any saving.
* Use tune, the [corrected model](traced-counterexample-teacher.md),
  delayed execution, lifted words and 10% joins at 50k.
  Rerun promising comparisons in alternating order and try
  10k and 20 ms if CPU falls at least 10% on the first
  screen. Require median solver CPU and summed wall savings
  of 15% at 50k with identical answers, or at least a point
  higher at 20 ms with no loss on 4+ steps, before held-out
  confirmation. To credit selective learning require 5%
  lower solver time at equal accuracy than simply caching
  all results. If the pilot misses, stop there. No dev
  tuning and no locked test.

Evidence, including the experimental engine under
`launch/`, stays under
`checkpoints/learning-value-20261221/` in the main checkout.

## Cache hits pay for the lookup

![Inner computation reused on tune](../reports/learning-value-20261221/memo-pilot.png)

All arms give 73.88%. Every program, proposal count, execution
count and recorded grade agrees with the original and grades
were independently replayed. A table holding 16,384 entries
costs 320 KiB per active request, plus 2 KiB of statistics
in the adaptive version. Using the whole table unconditionally
costs 31.25% less solver CPU and 32.39% less summed wall time
than the original. These are single measurements. Repeating
the original moved CPU by +4.57%. With 4096 slots, caching all
saves 29.58% CPU, caching successful calls costing at least
eight fuel saves 25.57%, and predicting whether to cache from
past cost or reuse saves 26.41%. With 16,384 slots the last
two save 26.47% and 29.04%. No evidence that learning where
to look adds value. This is an execution improvement, which
can be combined with the learned policy.

The key is an immutable quotation (including captured values),
call depth, arity and input value IDs. Scratch stacks are never
reused as values. Synthetic checks included collisions, captured
operands and fuel exhaustion. Each successful hit debits the
same fuel as a miss, falling back to execution if the allowance
is smaller. An exact match is required after hashing. See
`launch/{memo-src/,memo.py,memo-mc.sh,memocheck.py,plot-memo-pilot.py}`,
`mc-*.json`, `mc-proof.json` and `audit-mc.json`.

### Timing confirmation, before running

Rotate the unmodified solver, both sizes of cache-all and
adaptive at 16,384 entries on tune. Repeat at 50k, 10k and
20 ms with 50k ceiling using the same timed joins as the
[corrected student](traced-counterexample-teacher.md).
Use the registered criteria and compare solve and 4+ at
the deadline. Prefer the smaller table within 3% of the
best solver CPU at 50k if it preserves accuracy. Also
check first-answer identity on the training folds that
were excluded when fitting their policies. Validate
the native call on v4 witnesses before integration.
Stop the adaptive branch unless it beats unconditional
as registered. Test whether the saving can be spent on
additional search at a fixed cost with a frozen dev
contrast only after this confirmation.

### V4 check

Replaying the mark-28 training witnesses twice within each
batch, including hidden training inputs, gave 100% coverage
and 100% agreement on outputs with the corpus. This includes
built quotations. The original engine, both sizes of cache-all
and adaptive agreed on the values, execution counts and total
logical fuel per batch. No v4 data enters a fit. A first build
failed to locate a copied header when hashing the inputs to
the compiler. The corrected cache tracks every header for
each build. See `launch/{v4-parity.sh,witness-parity.sh,witness_cache.py,check-witness.py}`,
`v4mc.log` and `witnessmc.json`.

## Repeated costs on tune

Both sizes of unconditional caching pass both screens.
Use **4096 entries** for the held-out check. Its median
solver CPU was 2.9992% above the larger table at 50k,
just inside the registered 3% range. This cutoff selects
a memory footprint, with no evidence of a sharp threshold in
performance. The 10k and 50k comparisons have identical
programs, attempts and grades, at 71.48% and 73.88%.
At 20 ms no late answers counted. Independent grading agreed
on 100% of returns.

| Method | Solver CPU at 10k | Solver CPU at 50k | Summed wall at 50k | Solve at 20 ms | 4+ at 20 ms |
|---|---:|---:|---:|---:|---:|
| Unmodified | — | — | — | 68.90% | 56.19% |
| Cache all, 80 KiB | −30.79% | −30.16% | −30.27% | 70.27% | 58.41% |
| Cache all, 320 KiB | −34.39% | −32.19% | −32.17% | 70.70% | 58.85% |
| Adaptive, 322 KiB | −31.54% | −30.12% | −30.15% | 70.45% | 58.41% |

For the selected size the gain at the deadline is +1.37 points
[0.00, 2.80] over the original. Job CPU and elapsed fall 20.71%
and 17.19% at 50k and 3.37% and 1.33% at 20 ms. The adaptive
version never beats caching all at its size. Drop it. See
`launch/{memo-repeats.sh,memo-repeats.py}`, `mr-proof.json`,
`mr-*.rows.jsonl` and `audit-mr.json`. Time differences use
medians in rotated orders, solve rates use means and intervals
cluster by parent across repeats.

## Generalization to excluded training groups

![Paired solve rates at the deadline](../reports/learning-value-20261221/memo-held.png)

The small unconditional table passes the transfer check. Each
student held out its evaluation groups and ran in both orders.
At 50k, 66.88% of lookups hit. Answers, proposal counts and
executions agree exactly with the original on 100% of requests.
Solver CPU falls 30.30%, summed search time 30.10%, job CPU
19.67% and job elapsed 18.93%.

At the 20 ms deadline, solve improves **70.75% → 72.16%**,
+1.41 points [0.92, 1.94]. On 4+ steps the improvement is
52.81% → 55.27%, +2.46 [1.48, 3.50]. No late answer counted.
Attempts used rise 43.07%. Solver CPU falls 7.97%, but whole-job
CPU rises 1.00% and elapsed 1.15%. Faster search also changes
how many programs go to the grader. Keep the deadline and
job-cost claims separate. These are paired 95% intervals with
identical source code and both orders grouped together. Audits
reproduced 100% of grades.

See `launch/{memo-held-small.sh,pool-mh.py,plot-memo-held.py}`,
`mh{0,1,2}-proof.json`, `mh-pooled.json` and
`audit-mh{0,1,2}.json`.

### Frozen dev comparisons, before integration

Implement the 80 KiB table as an opt-in switch, check v4
again and reproduce the deterministic training paths with
the integrated code. Use the [corrected student](traced-counterexample-teacher.md#training-and-one-dev-pass)
with delayed execution, lifts and 10% joins. No dev fitting
or change in search parameters from its original evaluation.
Leave the locked test alone.

* Compare with and without reuse at 50k, 20 ms with timed joins
  and a 50k ceiling, and 1M with indexed list search. Repeat
  in alternating order with a warm binary. At deterministic
  caps require identical programs, charges and grades. Expect
  at least 15% less solver CPU. At 20 ms expect at least a
  one-point improvement and positive change on 4+ tasks.
  If job cost increases, give the original engine 22, 25 and
  30 ms as needed for both medians to cover. Check outcomes
  on the common subset with no solution by direct replay of
  the corrected training archive. Independently regrade all
  submissions and exclude late answers.
* Can the 1M saving buy more verified solutions? Increase only
  the cached solver to 1.25M and 1.5M attempts, keeping the
  1M original as control. Take the largest allowance that fits
  both CPU and elapsed, independent of accuracy. Expect less
  than a point of improvement in this regime. A positive
  paired interval overall with no loss at 4+ would be useful.
* Keep execution speed separate from learning. Rerun mining
  with reuse, charge the training costs in full to one dev
  pass, and give the earlier price learner, the function
  learner and fixed prices the same cache. Compare at 1M and
  give the cheaper control 1.25M, 1.5M, 2M, 2.5M, 3M or 4M
  as needed to cover both clocks. Also compare against fixed
  at 20 ms as a deployment-only readout. Primary learning
  contrast is the corrected student at 1M vs the earlier
  price learner at its first covering cap. Expect a positive
  paired interval and a positive 4+ change. Report at equal
  attempts as well. Use medians of interleaved jobs if
  coverage is marginal. Charge mining and fitting, startup,
  grading and the full search. Exclude only the common
  one-time build and independent audits. Resample source
  groups and keep all orders of a task together.

## Integrated verification

`--cache-calls` landed in `30be846`. The v4 witness check
agrees on 100% of values and fuel. At 50k on excluded
traced training groups, the prior engine, integrated
default and integrated opt-in agree on 100% of answers,
grades, costs and work, including deferred completions.
Against the new default the switch saves 28.66% of
solver CPU, 17.34% of job CPU and 16.59% of elapsed.
See `launch/{cache-integrated.sh,mi-check.py}`,
`v4integ.json`, `audit-mi{0,1,2}.json` and `mi-proof.json`.

The cached training replay reproduces the paths, charges,
correctness, earliest verified archive, learned vocabulary
and price matrices. An initial consistency script
incorrectly required each mining pass to visit every
task, even those explicitly skipped after verification.
The corrected test checks that the omitted set exactly
equals the cumulative prior successes, and verifies
independent regrading of each attempted task. No solver
or data change. See `launch/{rebuild-md.sh,md-check.py,md-check2.py,check-md-again.sh}`,
`md-training.log`, `md-training-recheck.log`, `md-training.json`
and `audit-md-mine.json`.

### Before increasing fixed-price deployment time

The 20 ms timing block has finished searching. The
corrected learner with reuse has higher median job CPU
and elapsed than both controls. Besides the registered
higher deadlines for the same learner without reuse,
also give the fixed-price solver with reuse 25, 30 and
40 ms as needed to cover both cost medians. Retain the
same 50k ceiling, timing rules and grading. Predict at
least a two-point advantage for learning at the first
covering cap. This is a deployment comparison, conditional
on access to a trained student. The indexed test remains
the primary comparison including the cost of learning.

## Deployment on traced dev

![Deployment against longer controls](../reports/learning-value-20261221/short-dev.png)

At **50k attempts**, cached and original execution agree
on 100% of answers, grades, attempts, join work and
execution counts. Both reach 65.00% overall and 39.33%
on tasks with four or more reference steps. Reuse saves
29.84% solver CPU, **23.19% job CPU and 22.20% elapsed**.
This is an execution saving with a frozen corrected
student. Learning what to store was unnecessary.

At **20 ms** the first block moved from 60.00% to 61.00%
with 4.55% more job CPU and 4.92% more elapsed. Uncached
at 22 ms got 59.75%, fixed with reuse at 25 ms got 52.75%.
Both covered but the margin against fixed on CPU was
under 1%. Timing changed during the experiment. We
therefore rotated solver order and included larger
controls in the same blocks. Compare to the cached
learner at 20 ms. Each row uses the whole block, with
50k attempt ceilings. Costs are changes in job medians.

| Block and control | Control | Cached learner | CPU | Elapsed |
|---|---:|---:|---:|---:|
| Interleaved, uncached 20 ms | 59.06% | 60.44% | +3.28% | +3.97% |
| Interleaved, uncached 22 ms | 59.47% | 60.44% | −0.37% | +0.16% |
| Interleaved, uncached 25 ms | 60.39% | 60.44% | −5.73% | −4.07% |
| Interleaved, fixed 25 ms | 52.86% | 60.44% | +8.28% | +9.23% |
| Interleaved, fixed 30 ms | 53.28% | 60.44% | −1.81% | +1.91% |
| Final, uncached 20 ms | 59.33% | 60.69% | +6.02% | +1.87% |
| Final, uncached 22 ms | 59.89% | 60.69% | −0.16% | −1.11% |
| Final, uncached 25 ms | 60.44% | 60.69% | −4.16% | −4.41% |
| Final, fixed 30 ms | 53.33% | 60.69% | −1.37% | +0.29% |
| Final, fixed 40 ms | 55.39% | 60.69% | −12.57% | −10.01% |

In the last block the **learning** advantage over fixed
prices is +5.31 points [2.69, 8.03] at covered cost. The
comparison changes both prices and the learned library.
For 4+ it is +6.22 [2.50, 10.36]. Where no training
program directly solves the problem it is +4.23 [1.28,
7.34]. The latter is a retrospective subgroup, never a
filter for solving. All three use the same cache. These
numbers price deployment only. The isolated **cache**
advantage is +0.81 [0.30, 1.40] vs 22 ms with marginal
coverage, +0.25 [−0.15, 0.70] vs 25 ms. The 25 ms result
in the previous block was +0.06 [−0.30, 0.44]. So the
equal deadline gain repeats, and at an unambiguously
covered job cost the score difference is inconclusive.

All answers regraded independently, with zero late hits.
The final block had 0.69% late misses. The initial joint
audit and subsequent archive checks were interrupted by
termination signals, without evidence of memory exhaustion.
We split answer checking from archive replay, saved each
completed replay separately and finished under the same cap.
Direct replay of the earliest verified program per training
request solves 25.83%, agreeing on 100% of classifications
with the prior larger archive. Nothing missing was scored.

See `launch/{cache-dev-short,cache-22,fixed-deadline-25,cache-interleaved,cache-coverage,dev-replay-resume-0,dev-replay-resume-1,dev-replay-resume-2}.sh`,
`launch/{mt-replay,aggregate,plot-short-dev}.py`,
`interrupted-audit-mt/`, `mt-replay-{0,1,2}.log`,
`audit-mt-answers.json`, `audit-{mt,mt22,mf25,mtmix,mtpay}.json`
and `{mt,mt22,mf25,mtmix,mtpay}-summary.json`.

## Reinvesting savings on traced dev

With indexed list subproblems and 1M attempts the
corrected student with reuse agrees on every returned
program, grade, attempted operation and execution count
with the original. The rate is **69.50%**, 46.33% at
4+. Job CPU falls 18.10% and elapsed 17.71%. Raising
the cached allowance to 1.25M still fits both budgets,
using 5.75% less CPU and 6.56% less elapsed than the
1M original. At 1.5M it goes over on both. Neither
increase changes a single grade. The share of tasks
with submitted programs increases from 91.33% to
92.00%. For this system additional search alone is
poor at correcting false fits.

The simpler library learner again scores 69.00% and
prices alone 66.50%. Their difference is +2.50 points
[0.78, 4.37]. For the subset where the corrected training
archive has no direct solution the difference is +2.70
[0.48, 5.03]. In this new timing block, unlike the earlier
noncached comparison, the library learner uses 2.78% more
deployment CPU and 3.69% more elapsed at equal attempts.
Learning costs and larger controls matter.

The price-only learner at 1.5M covers the corrected
student's job CPU including all training, but falls short
on elapsed. At 2.5M the fixed solver shows the same
pattern. Continue up the registered ladder. Given the
mixed coverage and changes in machine load, measure
the close comparisons again with fresh mining, fitting
and alternating orders. Use the median of complete
training-plus-deployment jobs in each condition.
Independently regrade all programs.

See `launch/{dev-indexed-mb.sh,dev-indexed-mbx.sh,mb-pay.py}`,
`audit-{mb,mbx}.json`, `{mb,mbx}-summary.json`, `mb-pay.json`,
the per-job monotonic logs and raw rows beside them.

## Learning with a common cache, training included

![Cold cost comparison](../reports/learning-value-20261221/full-cost.png)

**Promote the simpler learned library.** Both systems receive
the same training problems, learned prices, delayed execution,
inner cache and indexed fallback. They differ in whether
training also learns executable functions and refits the
prices to the compressed solutions. The library gets 1M
attempts. Give the price learner 1.25M. The median cost
of learning and solving once falls from 622.20 to 566.19 CPU
seconds (−9.00%), 93.57 to 89.78 elapsed (−4.04%). In every
block this control covers both costs. Solve rate goes from
66.50% to **69.00%**, +2.50 points [0.78, 4.37]. On 4+
it goes from 41.67% to 46.00%, +4.33 [1.38, 7.66]. Excluding
goals directly solvable by the verified training archive
gives 56.40% to 59.10%, +2.70 [0.48, 5.03].

At 1M the price learner still solves 66.50% but is cheaper.
The 1M library costs 7.66% more CPU and 4.57% more elapsed
than price learning with the same cap in this experiment.
This differs from [the earlier uncached comparison](traced-counterexample-teacher.md#training-and-one-dev-pass).
A cap that covers costs on one implementation may be too
low after a change to execution.

The corrected student scores **69.50%**. Adding corrections
costs another 21.73% CPU and 26.78% elapsed over learning
functions at the same cap. Its +0.50 points [−0.67, 1.69]
remains uncertain. At the first larger caps covering its
total costs, the benefits over prices and fixed search
remain clear.

| Alternative | Cap | Dev | 4+ | Gain of corrected student | Change in CPU | Change in elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Price learner | 2M | 66.50% | 41.67% | +3.00 [0.81, 5.31] | −30.04% | −23.47% |
| Price and functions | 2M | 69.00% | 46.00% | +0.50 [−0.67, 1.69] | −28.43% | −25.23% |
| Fixed | 3M | 66.00% | 42.33% | +3.50 [1.19, 5.90] | −21.56% | −3.53% |

The table compares to budgets on a discrete grid.
At 1.5M the price learner takes 104.08 s elapsed, the
library 102.63 s, and at 2.5M the fixed solver takes
102.57 s. All fall below 113.83 s for the corrected
student. All reach the same scores as at the next larger
cap. Timing varied across repeats. The 3M fixed control
covers the medians, missing elapsed in a repeat. Both
2M controls cover in every block. The gain over the 2M
price learner outside whole-program replay is +3.60
points [0.86, 6.55].

Use the median of complete costs for each condition.
Training covers collection and fits. Evaluation includes
loading the model, solving and grading. Use identical
warm builds in fresh processes. Separate audits and
retrospective analysis are excluded. All fresh mining
reproduced the trajectories, charges, fits and library.
All repeated answers, attempts and grades matched their
earlier versions, with independent regrading. Intervals
are 95% paired bootstraps over source programs. The
repeats address timing. No new test data.

See `launch/{dev-indexed-mby.sh,full-repeat-mbt2.sh,full-repeat-mbt3.sh,md-check2.py,watchfit.py,mb-pay.py,plot-full-cost.py}`,
`md{,2,3}-training.json`, `audit-{mby,mbt2,mbt3}.json`,
`{mby,mbt2,mbt3}-summary.json`, `mb-simple.json` and
`mb-final.json` under the same checkpoint directory.

## Can one computation answer a whole suffix? 2026-12-25 Pacific

Inner memoization removes identical applications of a function,
but the solver still visits the entire list and builds a result.
Immutable lists can have a shared tail. The result of a map or
filter over that tail is reusable when the operation, environment
(including captures) and recursion depth match. Try reusing this
larger computation within a request. Store success and its fuel cost
and check bounds. Keep all candidate charges and the control's
existing memoization, with no cross-request state.

* Start on traced tune with the corrected student, 10k and 50k,
  delayed evaluation, 10% handwritten joins and inner caching.
  Compare a small direct-mapped table to disabled in the same
  engine. Measure eligible visits, work avoided, hits, memory,
  search CPU, whole-job CPU and monotonic elapsed time. Try less
  frequent probes or a smaller table if overhead dominates.
* Require identical programs, grades, attempts, executions and
  fuel, and no change for v4 closure witnesses. Check fuel boundaries
  explicitly. Report incomplete runs separately. Expect shared
  tails to cut solver CPU by at least 5%. Stop for less than 3%
  savings on both caps after rotation. Require lower elapsed and CPU
  in repeated excluded-group searches to recommend a change.
  Never choose a variant on dev. Additional speed is worth measuring
  against a stronger search with enough extra time to cover both costs.

Raw pilots here and in the related discovery study use
`checkpoints/learning-value-20261221/` in the main checkout.

## Exact shared tails save little end-to-end time, 2026-12-25 Pacific

The cache with 4096 slots and minimum length two reused a
completed list computation when operation, quotation, depth
and list suffix agreed. Reuse charged the saved fuel. At 50k
the hit rate was 12.24%. Of those hits, 33.89% came from
a different list root. Reuse skipped 51.22% of list cells
and 57.17% of prepend operations in the instrumented loops.
That is a narrow part of execution.

| Tune, reversed order | Solver CPU | Job CPU | Elapsed |
|---|---:|---:|---:|
| 10k | −3.75% | −2.21% | −2.10% |
| 50k | −2.54% | −1.36% | −0.65% |

The first ordering saved 4.66% and 2.49% solver CPU. Short
elapsed time rose 2.57% there. Smaller tables saved less solver CPU.
A higher minimum length helped only at 50k. The 10k change survives the
3% screen for further study, but misses the 5% prediction.
Keep this as a private option. Confirmation on excluded groups
and comparison against the uninstrumented solver remain open.

Programs, grades, executions and attempts matched. Recomputing
hits checked outputs and fuel. v4 witnesses including closures
had 100% agreement. The artificial boundary checks also cover
low fuel, size limits, depth and collisions. See
`launch/{suffix.py,suffix-src/,suffix-saq.sh,suffix-sar.sh,suffixstat.py}`,
`v4tail.json`, `saq{10,50}-proof.json` and
`sar{10,50}-proof.json`.

## Repeating a call on a later request, 2026-12-25 Pacific

Does common work span different questions? The existing
outer cache lasts only for a single search. Before committing
to persistent state, measure savings possible from an exact
table of earlier executions. Keep a fixed vocabulary and
model. Key by executable body and **values**, never by
temporary IDs. First look at small integers, including
failures and successful scalar results separately. Also
measure inner calls that escape the current per-search cache.
No cross-worker sharing, grades, goal keys or test queries.

* Compare disabled and instrumented calls on tune from a fresh
  process. Use 10k and 50k, the corrected student, 10% joins,
  lifted words, delayed evaluation and normal call caching.
  Include only observed work still charged by the current
  engine. Separate whole actions and nested calls. Inclusive
  profiles overlap, so never sum their savings. Check outputs
  and work at deterministic caps. Timing inside a probe is a
  diagnostic. Do not count profiler time as baseline time.
* Predict that the popular calls are cheap. A table is worth
  testing if repeats could explain at least 15% of solver CPU
  at a budget or show comparable fuel savings. If so, try a
  bounded table, compare against equivalent warmup with the
  lookup disabled and require 10% lower solver CPU with
  reduced whole-job CPU and elapsed. Recheck in rotated order
  and on held-out groups before adoption. Grade every result
  independently and preserve deterministic work and fuel.

## How much work actually repeats across requests?

At 10k, **including short lists nearly reaches the screen**.
The broad table admits scalar values and flat lists of at
most four items. It attributes 16.59% of timed calls to repeats
by duration. Those calls are only part of a solve. Relative
to the uninstrumented solver, the observed time on reusable
calls is about 14.9% of solver CPU. At 50k it falls to 8.8%.
Clock and lookup overheads make this an optimistic estimate.

| Attempts | Values admitted | Outer fuel | Nested fuel | Combined fuel | Combined share of call time |
|---|---|---:|---:|---:|---:|
| 10k | Scalars | 8.83% | 8.06% | 10.83% | 14.87% |
| 10k | Also lists | 11.70% | 9.71% | 14.25% | 16.59% |
| 50k | Scalars | 4.33% | 5.64% | 6.09% | 8.55% |
| 50k | Also lists | 5.63% | 6.64% | 7.81% | 9.42% |

Each level uses its own denominator. Combined counts only
the outermost eligible occurrence to avoid double counting.
Each worker keeps separate tables by level. The observer
executes each call normally and checks the allowance against
recorded fuel. The program, attempts, joins and grade match
the original in every arm. The cost of the observer is
substantial. With short lists, solver CPU goes from 1.91 to
3.47 seconds at 10k and from 6.03 to 10.69 seconds at 50k.
Do not interpret that difference as the cost of an actual
cache. See `launch/crossmemo-src/README.md`,
`launch/{crossmemo.py,cross-reuse-xm.sh}`,
`xm{10,50}-{off,base,scalar,lists}.json` and
`audit-xm{10,50}.json`.

### Borderline case

Recheck the 10k estimate on tune with the list table. Give it
four times as much space to distinguish limited reuse from
collisions. Repeat with a cold worker pool. If either the
combined fuel or the estimated share of total CPU consistently
clears 15%, test an actual cache. Otherwise stop here.

### The wider table crosses the screen

At 10k with four times the original space (131072 slots
per level), the combined reusable fuel is **19.67% and
18.77%** in fresh workers. The corresponding measured
time on calls divided by ordinary solver CPU is 20.04%
and 19.66%. The smaller table gives 15.11% and 14.50%
by fuel, 14.61% and 15.50% by time. The conclusion about
reuse depends on table capacity.

Test the actual cache as registered with short lists, a
scalar-only control and disabled lookup. Try the levels
separately if available. Count construction and translation.
Favor safety over matching the observer's hit rate. Treat
any change to answers, logical search or fuel charges as
a failure to preserve search. No result from the shadow
alone can establish a speed improvement.

Programs, work and grades agree across both repetitions.
See `launch/cross-reuse-{xn,xo}.sh`,
`{xn,xo}10-{base,off,lists,wide}.json` and
`audit-{xn,xo}10.json`.

## Executing fewer instructions costs more CPU, 2026-12-25 Pacific

**Do not keep the cross-request cache.** The larger table
avoids work as predicted, but computing keys, checking them
and translating values between requests more than erase
the savings on this machine. The closest variant reuses
whole actions only. It still increases solver CPU.

| Cache | Attempts | Fuel bypassed | Solver CPU | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Both levels | 10k | 17.97% | +22.19% | +8.78% | +7.97% |
| Both levels | 50k | 10.59% | +34.49% | +22.91% | +20.07% |
| Whole actions | 10k | 13.98% | +3.97% | +3.12% | +0.45% |
| Whole actions | 50k | 8.11% | +10.30% | +8.09% | +8.10% |
| Nested calls | 10k | 5.08% | +24.58% | +9.90% | +7.84% |
| Nested calls | 50k | 3.75% | +27.40% | +18.00% | +16.51% |
| Scalars only, both | 10k | 11.80% | +19.57% | +8.77% | +6.65% |
| Scalars only, both | 50k | 7.30% | +31.00% | +22.56% | +20.14% |

Relative to the original solver. Costs are medians over
rotated jobs with cold worker caches. Bypassed fuel is
averaged across the same jobs. Against the new build with
reuse disabled, enabling both levels adds 21.63% and 29.28%
solver CPU. Exact successful hits still debit the original
fuel. Failures replay. Short lists are limited to four
small scalars. A hit can bypass a nested cache update or an
allocation. For these searches, aggregate fuel charges match
the observer, and every program, work counter checked and
grade reproduces. The unmodified within-search cache remains
enabled throughout.

See `launch/{crossuse.py,crossuse-src/,live-cache-xp.sh,live-cache-xq.sh,xstats.py}`,
`xp-timing.json`, `x{p,q}{10,50}-proof.json` and
`audit-x{p,q}{10,50}.json`.

## Can an invented function reuse work from its parts?

Registered 2026-12-26 Pacific. Search already remembers
the result of applying an operation to a tuple of values
during one request. A [new function](traced-inventing-small-functions.md#repeated-arguments-and-constants-account-for-most-of-the-gain)
might call that operation on the very same tuple. For
example, searching both `inc(x)` and `square(inc(x))` as
single actions may pay twice for the increment. The
previous within-request cache handles complete operations
and quotation bodies. Here try looking inside learned
operations as well. This is distinct from sharing results
between requests.

* Use the frozen learner trained on visible requests
  with order zero, 25k practice. On tune compare the
  stock solver with computing learned functions through
  their constituent operations, sharing calls by operation
  and arguments within a request. Leave the existing
  caches on. Include any planning or construction cost.
  Allow falling back on ordinary execution when necessary.
  Keep the original whole-action fuel and validity
  rules. Count new VM entries as work and report actual
  runtime. A hit alone need not be valuable.
* Use the usual 10% join reserve, fixed discovered
  rules, 100k and 1M. Compare submitted programs,
  actions, grades, attempts, retained fragments and
  joins, and independently replay submissions. A
  discrepancy in search outcomes rules out adopting
  this implementation. Check accounting on synthetic
  examples including repeated arguments and bad calls.
  Measure cache activity separately if profiling
  changes the cost.
* Expect significant reuse but little gain on short
  searches because interpreting a primitive can be
  cheaper than looking it up. First compare a pair at
  each limit. If either saves 5% solver CPU and job CPU
  without higher elapsed, rotate through two further
  timings at both limits. Require median deployment
  CPU and elapsed savings of at least 10% at one limit
  to justify larger transfer tests. In that case repeat
  on the excluded training sources and include training
  cost before claiming a gain. No dev or test here.
  Prefix `memo` in `checkpoints/learning-value-20261221/`.

## Reusing more calls slows search

**Leave the existing cache alone.** Even though most
primitive calls inside learned functions hit cached
values, the solver spends more time searching on tune.
Programs, grades, search decisions, joins and attempt
counts agree exactly. The cost of this implementation
exceeds what it saves in primitive execution.

| Cap | Solve, both | Calls already available | Hits with sharing | Primitive VM starts | VM work | Solver CPU | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100k | 72.16% | 71.51% | 82.41% | −46.64% | −14.63% | +7.08% | +7.26% | +7.58% |
| 1M | 73.20% | 69.15% | 77.62% | −40.11% | −10.77% | +3.48% | +3.26% | +0.80% |

Availability counts primitive segments for which an
ordinary forward probe already stored a safe result
in the control. Sharing also permits hits from a
previous segment. The separately instrumented controls
divide functions into segments to count primitive
entries consistently. VM work measures dispatches
and pushes of captured values. Logical fuel avoided
on hits overlaps savings already made by the quotation
cache. Counting the outer executions alone suggests
only 3.33% and 0.83% less work. Include invocations,
lookup and accounting in a real timing.

Single paired deployments, fresh processes with no
diagnostic counters. Neither triggers repeats. Checked
diagnostic parity and synthetic cases and replayed the
grades independently. See `launch/constituents-src/`,
`launch/memotest.py`, `shared-calls.log`,
`memo-results.json`, `memoprofileb*.json` and
`audit-memo*.json` under `checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.

## Before keeping one identity for a value across successive requests

The [earlier cross-request cache](#executing-fewer-instructions-costs-more-cpu-2026-12-25-pacific)
paid to translate values in and out of each search.
The [queue](traced-unfinished-requests.md#public-retry-reproduces-the-decisions-and-pays-its-way)
now lets us keep a single dictionary of values and
evaluations. Can even **unrelated** calls benefit from
earlier searches if they share this representation?

* As a pilot on training tune, use the ungraded 25k
  solver with its own inverse rules, lazy evaluation,
  the usual inner cache and 10% joins. Keep the
  policy frozen. For each worker, carry across requests
  only the interned values and results of pure functions
  of those values keyed by operation and operands.
  Discard the chart, nested cache, pending expressions,
  inverse calls and costs after each question. No
  access to previous answers or grades.
* Start a new dictionary after 4 MiB or 16 MiB
  of retained state between questions. This is a
  soft cap and can be exceeded within a question.
  Keep the existing entry limit. Compare with fresh
  memory every time, freeing or clearing all tables,
  and with production search. Measure reuse, peak
  memory per worker, CPU and elapsed at 10k and 100k.
  Verify every attempted solution and exact equality
  of answers, paths, attempts, charges for proposals
  and grades. Execution counts can change.
* Expect cheaper queries without key translation
  to help at 10k. Interleave three rotations at each
  budget, new processes, no change to task dispatch.
  Require 5% lower median CPU and elapsed than ordinary
  search at a budget and no slowdown above 3% on
  either clock at the other budget to proceed to
  independent groups. Prefer smaller memory if both
  qualify. If the dictionary turns over too quickly
  to see repeated work, look at sharing between
  questions predicted to have similar solutions.
  Prefix `chs` in `checkpoints/learning-value-20261221/`.
  2026-12-26 Pacific.

## Shared value identities recover calls more easily than time

Keeping the same representation **does** remove the
large penalty for translating values. It still misses
the 5% end-to-end screen. Leave separate searches
independent. The larger dictionary is already warm
at 96.56% of requests at 10k and 90.38% at 100k,
so rapid clearing does not explain the result.

| Cap | Clear at | Executions | Search CPU | Job CPU | Elapsed | Peak retained MiB |
|---|---|---:|---:|---:|---:|---:|
| 10k | Every request | 0.00% | +0.08% | −0.93% | −2.19% | 5.56 |
| 10k | 4 MiB | −16.26% | −6.33% | −2.88% | −0.03% | 9.12 |
| 10k | 16 MiB | −28.46% | −7.92% | −3.55% | −6.05% | 18.50 |
| 100k | Every request | 0.00% | +0.20% | +0.33% | +1.03% | 44.12 |
| 100k | 4 MiB | −3.99% | −2.66% | −1.68% | −0.22% | 44.12 |
| 100k | 16 MiB | −10.80% | −3.45% | −2.19% | +0.46% | 44.50 |

Training tune. Changes against production, separate
medians of three deployments per setting. Capacity
is the maximum retained by any worker at a question
boundary, before clearing. A long search can exceed
the threshold on its own. Worker assignment can
vary. Verified handoff within each process. All
programs, attempts, other discrete decisions and
grades matched production. Solve rates **67.70%**
and **72.16%**. Independent grading agreed.

See `launch/chs-src/`, `launch/chsentry.py`,
`launch/chsgrid.py`, `stable-value-ids.log`,
`chs-tune.json` and `audit-chs*.json`. 2026-12-26 Pacific.

## Before remembering a complete iteration

Suppose two programs compute different summaries
of the same sorted sequence. Sorting it can be
shared if the computation has an identifiable
boundary, even if the surrounding code is novel.
The [suffix test](#exact-shared-tails-save-little-end-to-end-time-2026-12-25-pacific)
looked inside list maps and filters. The
[constant test](traced-optimizing-inventions.md#remembering-constant-computations-preserves-the-solutions)
looked for parts independent of all inputs.
Here use the boundary of a **whole loop**. In
particular a fold may compute an expensive value
from only some arguments to the outer function.
Its internal steps might each be cheap.

* Track the quotation (the function and everything
  captured), operation, list, initial accumulator
  if any, and call depth. Remember successful
  outputs and the actual fuel consumed. Skip only
  if the full key matches and sufficient fuel is
  available. Use one direct table per request,
  2048 slots. No training grades. No searching for
  suffixes. Keep the existing inner cache. Compare
  folds, maps and filters together, all three
  together, disabled and the stock code.
* Verify the shortcut by recomputing hits, including
  exact fuel and depth. Count bypassed fuel once at
  the outermost hit and measure how much came from
  a different enclosing action. Validate on varying
  arguments and synthetic low fuel, errors and
  collisions. Keep the observer out of timing.
  Reuse the protocol of the constant test on train
  tune with the verified PCG policy at 10k and
  100k. Independent replay and exact paths, grades
  and logical work required. Three rotated timings.
* Predict that whole folds transfer between actions.
  Require at least 25% of saved fuel from different
  actions for that interpretation, and at least
  5% less deployment CPU and elapsed vs stock at
  100k to try excluded sources, gaining over disabled
  with no more than 3% lost at 10k. Prefer all,
  then folds, then maps and filters if more than
  one qualifies. A timing gain would motivate
  learning where to keep results, which requires
  beating unconditional reuse with its cost paid.
  Prefix `d28cv`, training only, 2026-12-29 Pacific.

## Whole loops transfer across actions more easily than time

[Deployment timings](../reports/learning-value-20261221/reusing-whole-loops.png).
**Reuse is real. Keep the current solver.** A fold
aggregates a list by repeatedly updating an initial
value. On tune at 100k, 49.16% of fold lookups hit.
They accounted for 20.05% of all outer fuel charges,
of which **65.48%** came from a different enclosing
action. At 10k the corresponding figures are 56.37%,
23.76% and 72.94%. With all loops eligible, 22.21%
of outer fuel at 100k was served by hits. Much of
that work could already use the cache of individual
steps. Bypassed fuel remains charged.

| Change vs stock | 10k CPU | 10k elapsed | 100k solver CPU | 100k CPU | 100k elapsed |
|---|---:|---:|---:|---:|---:|
| Same build, disabled | −0.70% | +0.19% | −4.73% | −3.52% | −2.73% |
| Folds only | −2.76% | −1.99% | −7.12% | −5.85% | −4.12% |
| Maps and filters | −2.54% | +1.05% | −9.30% | −6.87% | −4.65% |
| All loops | −1.71% | +0.55% | −5.93% | −2.75% | −1.67% |

None cleared 5% on both clocks at 100k. Comparing
to the disabled switch leaves only 3.47% CPU and
1.98% elapsed savings even for maps and filters.
Code layout and timing variation can be large
compared with the effects here. Medians, deployment
including setup and grading, shared practice and
fit excluded. Exact agreement on search paths, work
and grades. Tune solve rates 71.82% and 74.91%.

Recomputed every hit in separate builds with all
loops and with folds alone. Checked outcomes,
remaining stack and fuel, including a synthetic
test for insufficient fuel and collisions. Independent
regrading agreed. See `d28cv-results.json`,
`d28cv.log`, `launch/d28cvgrid.py`,
`launch/d28cvcreate.py`, `launch/d28cvloop.hpp`,
`launch/d28cvcheck.cpp`, `launch/d28cv-src/`
and `launch/d28cva-src/` under
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before combining two scopes of reuse on longer searches

The [constant shortcut](traced-optimizing-inventions.md#remembering-constant-computations-preserves-the-solutions)
removes some sequences including a mixture of
ordinary and nested operations. The [loop shortcut](#whole-loops-transfer-across-actions-more-easily-than-time)
can reuse a result even when it **does** depend
on one of the inputs. Are they complementary at
the longer 400k deployment limit, where execution
occupies more of the job?

* Test first-call specialization and whole maps
  and filters separately and together. Keep the
  earlier inner cache in every condition. Include
  a disabled switch for both, stock and combining
  with all loops to test overlap with folds.
  Same frozen 100k practice policy and training
  tune as before. Repeat each in a fresh process
  with every condition in each timing position.
  Use warm builds. Check programs, search counts,
  independent replay, corner cases and recompute
  hits in the combined version. No change to the
  decisions or charges permitted.
* Predict that at 400k on tune the combination
  without folds saves at least 5% CPU and elapsed
  over stock and 3% on both over disabled. Require
  at least 1% more saving on both clocks against
  both constituents before attributing a gain to
  their combination. Compare medians and report
  variation between paired jobs. If this fails
  but a constituent alone or all loops with
  specialization clears both the 5% and 3% tests,
  prefer the simplest qualifying method, shortcut
  on constants before loops. An improvement at
  400k would justify retesting at that limit
  on excluded sources, including practice and
  fitting in the budget. The 100k findings stand.
  No dev or locked test. Prefix `d28cw`.
  2026-12-29 Pacific.

## The two shortcuts add up to a small saving

[Comparison on longer searches](../reports/learning-value-20261221/combining-shortcuts.png).
**Combining the shortcuts helped in every rotation,
but neither combination saved 5%.** Keep the stock
implementation. At 400k on tune every condition
reproduced the same choices, work counts and 76.63%
solve rate. No transfer or whole-job claim.

| Change in deployment medians | CPU vs stock | Elapsed vs stock | CPU vs disabled | Elapsed vs disabled |
|---|---:|---:|---:|---:|
| Disabled | −0.12% | +0.60% | — | — |
| Constants | −1.20% | −1.44% | −1.08% | −2.02% |
| Maps and filters | −2.50% | −2.28% | −2.38% | −2.86% |
| Both | −4.01% | −3.75% | −3.89% | −4.32% |
| Constants and all loops | −4.37% | −4.20% | −4.25% | −4.77% |

* The primary combination saved 2.84% CPU and
  2.34% elapsed over specializing constants alone,
  and 1.55% and 1.50% over whole maps and filters
  alone. Each arm occupied every position once.
  Savings vs stock within a rotation ranged from
  2.93% to 12.23% CPU and 2.74% to 11.36% elapsed.
  The high end reflects a slow stock run that
  also made disabled look 9.41% cheaper on CPU.
* The first preparation used an absolute file name
  where a path relative to the new private build
  was needed. It stopped before timing. Fixed and
  ran from the start. Checked synthetic limits and
  varying arguments, replayed both combined variants'
  hits and independently graded submissions.
  See `d28cw-results.json`, `d28cw.log`,
  `d28cwfix.log`, `launch/d28cwcreate.py`,
  `launch/d28cwgrid.py`, `launch/d28cwcheck.cpp`
  and the two previous studies. 2026-12-29 Pacific.
