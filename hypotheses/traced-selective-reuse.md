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
