# Can progress during search teach a better priority function?

## 2026-12-20 Pacific, before fitting

**Prediction.** A solution that recently became much cheaper to find
is a more useful training example than one solved instantly by both
policies. Weighting those examples more should improve the cost of
new searches over [learning from all word occurrences equally](traced-fragment-search.md).
This is distinct from [adding functions to the language](traced-open-search.md).
Keep the executable vocabulary fixed. Test on the training-only tune
groups of `stack_pbe_traced_v1`. Do not train on tune, use the locked
test or use world-v3 evaluation tasks.

Use [Schmidhuber's compression progress](https://arxiv.org/abs/0812.4360)
as the motivation and [teacher-student curriculum learning](https://arxiv.org/abs/1707.00183)
for the comparison between improvement and absolute change. Here
compression means a decrease in the log number of trials needed for a
verified answer. The signal is an empirical change across two searches.
There is no guarantee it measures progress on a new problem.

### Weighting solved examples

Use the existing paired `clean-mine1` and `clean-mine2` searches in
`checkpoints/traced-replay-20261220/`, before and after fitting the
first policy. Truncate the progress measurement to a common 50k
attempt cap. Use the cap for an incorrect answer or a miss. Keep
the original union of verified labels, earliest success first,
including the second pass's higher-budget discoveries. No hidden
or reference information at inference.

On the exact same word targets compare uniform weights, extra
weight up to 4× by the positive decrease in log trials, negative
change, absolute change and the original log difficulty. Include a
permuted-progress control and a separate window around the current
10k frontier. Rescale weights so the total target word mass and
regularization are matched, with the original marginal prior, input
normalization, optimizer and iteration cap. Deterministic convex
fits. No additional work at inference.

### Learn to outrank actual competing proposals

[Levin tree search with context models](https://arxiv.org/abs/2305.16945)
optimizes a bound on search effort. This chart merges equal effects
and tries compositions, so that bound does not apply directly. Learn
a small correction to the current prices using the *actual* proposals
the policy spent its budget on. Compare each verified solution with
sampled competing expression trees from a fresh 10k mining search.
Adjust the cost of the constituent operations so that the solution
comes before the expensive competitors. Compare uniform and
work-weighted competitor samples, with a regularized linear residual,
and contrast to a task-independent correction. This differs from
[contrasting wrong fits](traced-fragment-search.md#can-wrong-fits-improve-the-search-policy-itself)
by including work that never produced even a shown fit.

### Decision

Use `--lift --joins .1` and `clean-p2.npz` as control. At 10k and
50k attempts on tune predict improved coverage at 4+ steps. Test
a 20 ms outer deadline with 50k ceiling and timed joins too. As
in [the earlier plan](traced-open-search.md#measurement-and-decision),
balance the five supported bands equally and inspect 4–8 separately.
For the original inference budget require a gain of at least 2 points
over the control at 10k or 20 ms, no loss on 4–8 there, and at most
1 point loss at 50k. Or require a 25% decrease in solve CPU and
wall time at a fixed cap with no balanced or long loss.
Repeat timed finalists against interleaved controls and compare
to any cheaper simple control with more work to cover both solve
time measures. Require a positive gain over the matched control.
Attribute a gain to progress only if it beats difficulty and
permuted weights. Freeze before grouped confirmation or dev.
All new output in `checkpoints/traced-open-20261220/` in the main
checkout, including provenance and pilot sources.

## Results on tune

**Stop both objectives.** Reweighting by improvement performs close
to the original policy, with the point estimate below the shuffled
control at 10k. Pricing against actual competitors makes individual
attempts cheaper but hurts solve rate at fixed work. The deadline
scores do not beat the original policy.

| Weighting of verified paths | 10k balanced | 20 ms balanced | 50k balanced |
|---|---:|---:|---:|
| Original | 65.79% | 62.32% | 71.65% |
| Improvement | 66.32% | 60.46% | 71.66% |
| Regression | 66.03% | 61.16% | 71.30% |
| Absolute change | 66.08% | 62.04% | 71.66% |
| Difficulty | 66.03% | 60.55% | 71.06% |
| Permuted improvement | 66.52% | 60.57% | 70.96% |
| Near 10k | 65.34% | 59.47% | 69.79% |

Before normalization, the weight is one plus three times the
progress signal. Clip log changes at two orders of magnitude,
normalize difficulty by log(50,001) and use an exponential window
of width 1.5 in log attempts. The uniform fit reproduces the
original weights exactly. On these training paths improvement and
absolute change carry nearly identical information. The first fit
saw the earlier harvest, so this experiment measures in-sample
progress. Evidence at 649e8c2 with the subset patch disabled,
`launch/{progfit.py,select-dev.sh}`, `progfit.log`,
`progress-*.npz` and `prog-*.json`.

| Competitor sampling and correction | 10k balanced | 10k CPU s | 20 ms balanced | 50k balanced |
|---|---:|---:|---:|---:|
| Original | 65.79% | 5.22 | 62.32% | 71.65% |
| Uniform, bias | 61.67% | 4.44 | 58.98% | 63.87% |
| Uniform, penalty 16 | 63.33% | 3.87 | 60.88% | 66.25% |
| Uniform, penalty 64 | 64.50% | 3.74 | 61.80% | 68.52% |
| Work, bias | 59.35% | 1.98 | 58.76% | 63.17% |
| Work, penalty 16 | 62.48% | 2.36 | 61.63% | 65.56% |
| Work, penalty 64 | 63.58% | 2.74 | 61.21% | 68.78% |

Work samples with probability proportional to one plus VM fuel
divided by 16. The correction minimizes pairwise logistic loss
against the sampled expressions with one cost unit of margin,
temperature two, and initial gaps clipped to ±16. Training objective
reductions of 36–72% did not translate into better search. Most
competing proposals are already cheaper than the selected solution.
Repricing can move the training margin by making long paths less
expensive, increasing the number of other long paths to search.
The bias-only model uses penalty 4 on a constant input of five.
At 649e8c2, unmodified solver at inference except for the learned
prices. See `launch/{race.py,racing.sh,race-vm/}`, `race{collect,fit}.log`,
`race.json`, `race-*.npz` and `race-*.json`. No further evaluation.
