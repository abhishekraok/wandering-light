# Can a search improve its own vocabulary at fixed compute?

## First comparison, 2026-12-20 Pacific

Beat the [learned word policy](traced-fragment-search.md#reproducing-the-documented-commands)
on `stack_pbe_traced_v1`. The previous advance made a fixed library
task-dependent. Reusing adjacent word pairs did little. Neither the
quantity of solved programs nor a shorter description on the same
data establishes that an invention saves work on the next problem.

Use three training-only screens, in order of implementation cost.

- **Fewer functions.** Keep only the operations predicted useful from
  the shown I/O by the verified-solution policy. Set prices outside the
  top 32, 64 or 96 to the chart limit. Also try a soft cutoff adding
  six cost units below the top 64. Compare to a global ordering from
  the same training data. Preserve the original order inside ties.
  I expect pruning to buy speed at the risk of losing rare operations.
- **New functions.** Generalize repeated expression trees including
  repeated arguments, constants and nonadjacent operations into typed
  functions of up to two variables. Learn from verified training paths,
  rank by saved expression nodes across different problems and charge
  the library definition once. Test the leading 32 and 96 positive
  savings at a constituent-price discount of one half and with a
  conditional refit on the compressed programs. No training identifiers
  in the solver. Compare to the unmodified policy and check transfer
  beyond complete-program replay. I predict a larger effect on long
  problems than the [pair experiment](traced-fragment-search.md#do-pairs-of-operations-transfer-as-reusable-words).
- **Backward search.** Use an inverse of a short suffix to infer an
  intermediate goal, then look it up among the forward results. Keep
  the final 10% reservation. Compare current terminal joins, fixed and
  learned ordering of depth-two inversions in that same reservation.
  Charge probes and validation. Expect the learned ordering to beat
  both controls on longer tasks. Credit only its increment over the
  same structure with fixed ordering to learning.

The library trials adapt [DreamCoder](https://arxiv.org/abs/2006.08381),
[Stitch](https://arxiv.org/abs/2211.16605) and
[AbstractBeam](https://arxiv.org/abs/2405.17514). The inverse trial
uses [FlashMeta's witness-function idea](https://www.microsoft.com/en-us/research/publication/flashmeta-a-framework-for-inductive-program-synthesis/).
Use [compression progress](https://arxiv.org/abs/0812.4360) as a
hypothesis about what to keep learning. A function earns its place
only by improving *new* searches. A follow-up can allocate mining
compute to tasks where the cost to solve is falling.

### Measurement and decision

Reuse the train-only mine/tune split by source solution. Original
artifacts under `checkpoints/traced-replay-20261220/` are the
`clean-mine{1,2}.rows.jsonl` harvests and `clean-p2.npz` model.
New evidence below is relative to `checkpoints/traced-open-20261220/`
in the main checkout. No locked test, no world-v3 evaluation tasks.
No reference program, source, step band or grading feedback at
inference. The only example information is the shown pairs.

Compare on tune at 20 ms and 50k maximum attempts per problem, with
`--lift --joins .1 --timed-joins`. The outer deadline includes feature
extraction, proposals, native execution, cleanup and returning a
mark-28 program. Separate processes in series. Check deterministic
10k and 50k caps without a clock, including summed solve wall time and
CPU. For the inverse comparison add 100 ms. Baseline replicates set
the timing noise floor before selection. Mark incomplete grades
unscored. Check selected results by fresh Python grading.

For selection weight the step bands 0–1, 2, 3, 4–5 and 6–8 equally.
Training has little support for 9+, so show that band separately
where relevant. Screen for a ≥2 percentage point gain at 20 ms over
the current learned solver, above its same-policy replication range,
with nonnegative mean change across 4–5 and 6–8. Repeat finalists in
alternating order and require the median gain to clear the gate. For
inverse ordering require at least +1.5 points overall and +3 on 4+
over both controls at either deadline, above replicate variation.
Alternatively a cheaper method can pass by saving ≥25% in both
solver wall time and CPU at the same attempt cap with no drop in
balanced accuracy or on the longer bands. Match against extra
baseline work covering both measures before claiming efficiency.

Freeze any candidate and its comparisons in this record before dev.
Use separate training-group confirmation or disjoint-source refits
before attributing transfer to learning. On dev use ordinary solve
rate over all bands and paired resampling by source solution.
Report offline learning costs separately and also charge them to
a single dev pass. A negative trial stops on train.
