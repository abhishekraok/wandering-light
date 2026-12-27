# Can a failed search teach the solver new problems?

## Before collecting intermediate programs, 2026-12-21 Pacific

A search may not answer the assigned question, yet solve
many other questions on the same inputs. Retain some
of these questions as examples for the next policy. The
interesting test is transfer back to problems someone
else posed. Does the learner benefit from the work that
would have been thrown away?

Earlier [hindsight and composition tests](traced-fragment-search.md#can-the-search-make-more-varied-training-goals-from-its-solutions)
reused successful programs and their parts. They missed
their promotion criteria. This experiment samples across
the retained chart, including dead ends and searches
that found no program. The actual program is known, so
the new learning problems need no outside labels. This
combines the relabeling idea in [hindsight experience
replay](https://arxiv.org/abs/1707.01495), the program
setting of [CodeIt](https://proceedings.mlr.press/v235/butt24a.html)
and execution during [bottom-up search](https://arxiv.org/abs/2203.10452).
One risk is teaching the model its own habits. Keep
a control that preserves the distribution of words while
removing the link to what they computed.

* Use the corrected student's vocabulary, 10% reverse
  reserve and delayed search. Start at 10k attempts
  on mining tasks only. Collect a deterministic reservoir
  sample of distinct, nonconstant, computed columns before
  reverse search. Use only values already evaluated on
  every shown input. No extra VM calls for generation.
  Up to 64 per request, with smaller subsamples of 4
  and 16 as cost controls. Log omissions, verify replay
  on a deterministic sample and compare original answers,
  attempts and execution counts. Reuse an existing mining
  pass if the student and vocabulary match. For a separate
  pass charge it in full.
* Compare verified demonstrations only to adding the
  intermediate examples. Keep the original feature encoder,
  prior and vocabulary. Try a log-linear model with real
  examples defining normalization and initial prices.
  Normalize auxiliary word mass to 25% or 100% of the
  original. Match total word mass, regularization and
  optimizer. Include examples from only failed requests
  or only successful ones. Compare equal weights with
  priority for examples where the original model has high
  word loss, capped at the top decile. Also compare to
  adding the same programs with targets permuted across
  synthetic examples. Here targets for training are word
  counts, separate from the example outputs.
* To test whether capacity limits the benefit of the
  extra data, allow a small nonlinear network with one or
  two hidden layers, width 128 or 256, predicting a
  correction to the marginal prices. Keep a matched
  real-only control with the same steps, supervised word
  budget per update, learning rate schedule and architecture.
  Try initialization on synthetic examples then adaptation
  to the real archive, or mixing during training. Avoid
  validation stopping. Use training seed zero first. For
  a result that depends on seed noise, repeat promising
  comparisons with independent seeds and check a same-seed
  repeat. Preserve weights, features and provenance.
* On tune measure per-word loss on correct paths found
  by the original model, but decide by actual solve rate
  at 10k and 50k, including 4+ steps. Run deployment with
  fresh processes and warm binaries. Include the
  unchanged student, matched architecture and shuffled
  associations. Give cheaper baselines 25%, 50% or 100%
  more work as needed for job CPU and elapsed coverage.
  Recheck close comparisons in rotated order. Advance for
  at least one point gained at a covered cap with a
  positive 4+ change and at most half a point lost at the
  other cap, or 15% savings on both clocks at equal or
  better scores. Require a gain over shuffling to credit
  relabeling. Compare the full learning cost separately.
* For a promoted method, regenerate and retrain on folds
  excluding each scoring group. Require positive paired
  intervals on those groups before registering any dev
  comparison. Use original source groups throughout.
  Keep tune, dev and test out of all training. No locked
  test. Evidence under `checkpoints/learning-value-20261221/`
  in the main checkout.

## How much is left behind?

On the mining groups, the instrumented search at 10k
attempts reproduces the original programs, actions,
charges and grades on 100% of requests. It reaches
78.62% in sample. Distinct, varying, fully executed
intermediate results are available for 72.38% of
requests. There were no serialization omissions or
truncations. Even after sampling at most 64 examples per
request, the candidate programs contain 36.55 times the
word mass of the real archive. Of the alternatives,
38.08% come from unsuccessful searches and 22.12% from
searches that returned no answer. Independent stack
replay on a 2% random sample reproduces 100% of the
sampled outputs. The feature preparation also reproduced
the real policy's normalization and vocabulary. It ran
on separate cores while a dev archive audit ran and is
not a timing comparison.

See `launch/{harvest-src/,harvest.py,relabeled.py,learn-discarded.sh,hvprep.py,harvest-training.sh}`,
`hv-{base,collect}.json`, `audit-hv.json`, `hv-prep.npz`
and `hv-prep.log`.

## Linear diagnostics

Compare rounded prices converted back to probabilities,
on correct 50k tune solutions with at least one action
other than an input copy. The real-only refit on CUDA
agrees on loss to two decimal places with the original.
With auxiliary mass a quarter of real mass before common
rescaling, word loss changes by −0.56%, −0.81% and −0.85%
in order of increasing reservoir size. At full reservoir
size, examples solely from unsuccessful searches give
−0.44%, successes only −0.97% and permuted associations
+4.56%. Prioritizing high loss gives −0.42% overall,
−0.71% on longer programs. Equal mass from the two sources
hurts on longer programs by 1.17%. The model appears to
learn something from the discarded examples. The relevant
test is still how many new problems it can solve.

See `launch/{hvlib,hvlinear,hvdiag}.py`, `launch/learn-hl.sh`,
`hl-fit.json`, `hl-*.npz` and `hl-proxy.json`.

### Holding optimization fixed in the nonlinear comparison

Use the exact same real archive, operation prior and feature
scales in every fit. Train on batches of 128 word occurrences
sampled with replacement for 400 updates. Use AdamW, peak
learning rate 0.003, 10% warmup, cosine decay to one tenth,
weight decay 0.1 and dropout 0.2 after each SiLU activation.
Compare one hidden layer of width 128 to two of width 256.
Mix 25% or 50% auxiliary occurrences per batch, or spend
the first half of the steps on auxiliary examples and
the rest on real ones. Match the entire training schedule
including optimizer state through the transition. Compare
with a real-only schedule and permuted auxiliary associations.
Use the same precomputed reservoir. Start at seed zero and
repeat the real and mixed fits for a reproducibility check.

Also try halfway interpolation of the resulting logits with
the original linear predictions. Use the loss on frozen
ordinary tune paths to choose which nonlinear models to run
first. At minimum take the best per-word model, the best
on longer paths and their matched controls. Run a mixed
and a sequential fit even if there is no loss gain. Use
the solve-rate decision above. For the linear family,
test the smaller auxiliary weight across the reservoir
sizes and origins, plus uncertainty weighting, shuffled
controls, one full-weight mixture and the real-only refit.

## The effect of failure on tune

| Auxiliary data | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| None, original or refit | 71.48% | 59.29% | 73.88% | 64.60% |
| Cap 4 | 71.13% | 57.52% | 74.57% | 65.49% |
| Cap 16 | 72.51% | 60.18% | 75.26% | 66.37% |
| Cap 64 | 71.82% | 59.29% | 74.57% | 66.37% |
| Cap 64, failed requests | 72.51% | 61.06% | 74.91% | 66.37% |
| Cap 64, no answer | 71.82% | 59.29% | 74.91% | 66.37% |
| Cap 64, successful requests | 70.79% | 57.52% | 73.88% | 65.49% |
| Cap 64, priority by loss | 71.82% | 59.29% | 74.91% | 66.37% |
| Cap 64, permuted | 70.79% | 58.41% | 74.23% | 66.37% |
| Cap 64, equal mass | 72.85% | 60.18% | 74.91% | 66.37% |
| Cap 64, equal mass, permuted | 70.10% | 55.75% | 74.57% | 66.37% |

The validation loss preference for examples from successes
doesn't carry to solving. The last two rows give the
synthetic goals half the training mass. Elsewhere their
share is 20%. The auxiliary cap limits examples per
training request. These are deterministic attempt limits.
Concurrent archive checks make the clocks unsuitable for
comparison. Independent grading agrees throughout. See
`launch/{hindsight-linear.sh,hveval.py}`,
`audit-ha{10,50}.json` and `ha{10,50}-proof.json`.

For the larger nonlinear policy, blending the 50% mixture
with the original model reduces word loss by 4.44% and
program loss by 6.02%. The 25% mixture is better at 4+
steps, reducing word loss by 2.73% vs 2.36%. Training
sequentially reduces overall word loss by 3.47%. The
same network on just real tasks reduces it 1.64% with
blending and raises it 4.09% alone. Permuting the extra
labels erases the wins. Same-seed repetitions of the
smaller real-only and mixed fits agreed exactly. See
`launch/{hvnet.py,nonlinear-hn.sh}`, `hn-fit.json`,
`hn-*.npz` and `hn-proxy.json`.

### Picking controls before rotating the timings

Repeat the linear fits that met the point estimate rule
at equal attempts. For the small reservoir and the failure-only
and no-answer variants fit new controls permuting labels within exactly
the same selection. Include the equal-mass result, its
permutation and the refit. Use rotated orders with the
same frozen original student, and include the predeclared
larger budgets for the original student on the same
machine. Use the first CPU and elapsed coverage by median.
For the nonlinear family repeat the fits meeting the same
point estimate rule or the best mixed fit if none passes.
For an advance compare with the corresponding real-only and
permuted treatments. If more than one passes, prioritize
the cheapest fit, then the higher average gain at both
caps. Fold-specific training reconstructs the label set
from the mining transcripts that created each student.
Verify feature statistics, word mass and excluded sources.

## Nonlinear policies on tune

Compare to 71.48% at 10k and 73.88% at 50k. All models
below have two hidden layers of width 256 except the last
group. The mixture rows use real and auxiliary word
occurrences sampled in each batch. Sequential training
spends the first half of training on auxiliary goals.
"Alone" uses the logits directly. The rest average logits
with the original student. All the models saw the same
number of word occurrences.

| Training | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Real only | 72.85% | 62.83% | 73.88% | 63.72% |
| 25% mixture | 72.85% | 61.95% | 75.26% | 67.26% |
| 25% permuted | 71.82% | 60.18% | 74.57% | 65.49% |
| 50% mixture | 73.20% | 61.06% | 75.26% | 66.37% |
| 50% permuted | 70.45% | 57.52% | 73.88% | 64.60% |
| Sequential | 72.85% | 61.95% | 74.57% | 66.37% |
| Sequential permuted | 71.48% | 60.18% | 73.88% | 64.60% |
| Real only, alone | 72.16% | 61.95% | 73.88% | 63.72% |
| 50%, alone | 72.51% | 60.18% | 74.91% | 65.49% |
| 50% permuted, alone | 70.10% | 56.64% | 73.88% | 64.60% |
| Real only, width 128 | 72.16% | 61.06% | 73.88% | 63.72% |
| 50% mixture, width 128 | 71.82% | 59.29% | 74.91% | 67.26% |
| 50% permuted, width 128 | 70.10% | 56.64% | 73.88% | 65.49% |

On this order the 50% blend improves most at 10k,
but real-only has a bigger gain on longer chains.
The gap over real-only across mixtures looks more
promising at 50k. Independent regrading agrees with
every result. See `launch/{mlp.py,hindsight-neural.sh}`,
`hb{10,50}-proof.json` and `audit-hb{10,50}.json`.
The matched controls for the upcoming linear comparisons
are in `launch/{permuted-hc.sh,hvlib2.py,hvlinear2.py}`,
`hx-fit.json` and `hx-*.npz`. These initial results are
used for screening only.

## Can an example teach a policy before pooling?

[Deep Sets](https://arxiv.org/abs/1703.06114) and
[DeepCoder](https://arxiv.org/abs/1611.01989) suggest
learning a function on individual examples before
pooling. The current nonlinear learner receives only
averages and standard deviations of
[properties](https://arxiv.org/abs/2002.09030). It
cannot tell whether two strong signals happen together
on a particular input. Will enough discarded executions
make the extra structure useful?

* Keep exactly the training label arrays, task choices,
  sampling scheme, features before aggregation,
  vocabulary and original prices. Verify reconstruction
  of the pooled features. Fit a shared SiLU layer per
  example, pool means and standard deviations of those
  hidden responses, and use a second hidden layer to
  predict prices. Compare to pooling raw features before
  either layer. Use width 128 for the per-example
  layer and 256 for the pooled one. Include a 256-wide
  early-pooling comparison. Match word occurrences,
  updates, optimizer, LR, data order and dropout across
  arms. The arithmetic cost differs, so measure it.
  Keep the earlier schedule and 50% auxiliary mixture.
  Also try dropping half the examples while learning
  with the full set retained at deployment.
* Train real only, the mixture and the identical mixture
  with shuffled auxiliary labels. A further control
  independently shuffles each property across the shown
  examples of a problem during training. This preserves
  all marginal means and dispersions. Compare the raw
  predictions and a halfway blend with the original
  logits. Include [anonymous properties](traced-relational-transfer.md)
  without arithmetic or ordered comparisons on values
  as a generality check. Don't mix ordinary numeric
  features into a strictly anonymous comparison.
* Screen by word loss on verified tune paths and then
  solve rate at 10k and 50k. Compare the best overall
  and best on longer programs with their controls.
  Retain the decisions in this record for actual
  solving, including first covering budgets, seed
  repetitions, shuffling and excluded source groups.
  To credit pooling order require improvement over
  early pooling at covered cost. To credit the added
  labels require improvement over real only and
  shuffling on the selected architecture. Predict that
  late pooling helps on 4+ and depends more on the
  auxiliary examples. Do not use held-out groups or
  dev for selecting any model.

## Pooling after a learned transform does not predict words better

On the verified tune paths from the original 50k search,
the most accurate word predictions still use **early**
pooling. Each numeric row uses a halfway logit blend with
the original linear model. Change is in word loss relative
to that model, with rounding to the actual search costs.

| Training data | Pooling | All | 4+ |
|---|---|---:|---:|
| Verified only | Early | −1.64% | +0.82% |
| Plus intermediate problems | Early | **−4.44%** | **−2.36%** |
| Shuffled labels | Early | +3.69% | +3.14% |
| Verified only | Late | −0.72% | +0.95% |
| Plus intermediate problems | Late | −2.69% | −2.10% |
| Shuffled labels | Late | +4.86% | +3.72% |
| Shuffled property columns | Late | −1.32% | +0.04% |
| Dropped examples in training | Late | −1.99% | −1.56% |

Within late pooling, scrambling the association between
attributes of an individual example costs predictive
accuracy. The simpler model with access only to the
aggregates still wins this comparison. With anonymous
leaves and no blend the best overall change is +12.03%
with early pooling. Late pooling with dropped examples
gives the best anonymous change at 4+, +10.47%. These
are diagnostics conditional on success. Compare the
actual solvers on all tune requests.

See `launch/{compile-qq.sh,setdata.py,deepset-qn.sh,setnet.py,qdiag.py,qrun.py}`,
`qq-set.npz`, `qn-fit.json` and `qn-proxy.json`.

## Changing the starting point as well as the goal

**Before constructing new examples, 2026-12-21 Pacific.**
The experiments so far ask the learner about results that
can be obtained from the original inputs. Given a program
such as `sum(sort(x)[:k])`, the same execution explains
how to compute the result given the sorted list and k,
or the prefix alone. The start state can change too.
This generalizes [goal-conditioned supervised learning](https://arxiv.org/abs/1912.06088)
from parts of a trajectory to parts of a tree. A corpus
of search programs can encode many different problems,
and expensive failed searches should be rich in training
data of this kind. There is a risk of oversampling small
and highly regular tasks.

* Begin with verified programs from the corrected student.
  Record the values produced at each node on the original
  shown inputs. Regard any intermediate result as a target
  and replace a set of its descendants by fresh variables,
  one per distinct bound expression. Keep up to three
  arguments, nonconstant targets, at least one priced action
  and no exact input copies. Emit the corresponding word
  counts from the program above this cut. Check replay after
  substitution. Use no held-out outputs to generate examples.
* Compare intermediate goals from the original inputs,
  changed inputs for original goals, and allowing both
  sides to move. Include a control that just removes
  irrelevant inputs. Then try the same transformation
  on a sample from the discarded work, including failures.
  Try a maximum of 16 new questions per search with
  deterministic sampling. Keep comparable frequency of
  supervision across generating problems. Test a subset
  restricted to compositions if the typical path is short.
* Predict that seeing the state *between* operations
  will improve solve rates on novel compositions.
  Keep the same word vocabulary and matched target mass,
  compare linear prices and the nonlinear teacher mix
  at 25% or 50% auxiliary labels, identical steps, loss
  weights and training schedule, with shuffled labels and
  real-only controls. Screen by word loss on solutions
  found in the original tune search, then evaluate
  actual requests at 10k and 50k. Use the same checks
  and decision thresholds for promotion, repeated
  costs and independent source transfer as above.
  Compare to the earlier unchanged-input examples to
  identify the contribution of changing inputs. Count
  the full cost of replay and generating examples.

## Matching deployment time in rotated orders

Repetition preserves every decision and grade. Use median
CPU and elapsed for the entire deployment, with the
original solver's first cap covering both. Cells include
prediction, loading, search and grading. Changes in points
are relative to that covering solver. The first column of
each pair is the candidate rate, followed by the change.
All nonlinear results use seed zero and a halfway blend
with the original logits.

| Policy | 10k | Change | 50k | Change | 4+ change at 50k |
|---|---:|---:|---:|---:|---:|
| Linear, all searches, small reservoir | 72.51% | +0.34 | 75.26% | +0.69 | 0.00 |
| Linear, all failures | 72.51% | +0.69 | 74.91% | +0.34 | 0.00 |
| Linear, no program returned | 71.82% | 0.00 | 74.91% | +1.03 | +1.77 |
| Same, shuffled | 70.79% | −1.37 | 74.23% | −0.34 | 0.00 |
| Nonlinear, real only | 72.85% | +1.03 | 73.88% | 0.00 | −0.88 |
| Nonlinear, 25% | 72.85% | +1.03 | 75.26% | +1.37 | +2.65 |
| Nonlinear, 50% | 73.20% | +1.37 | 75.26% | +1.37 | +1.77 |
| Nonlinear, sequential | 72.85% | +1.03 | 74.57% | +0.69 | +1.77 |

The most interesting linear result uses only searches with
no submitted answer for auxiliary data. It passes the screen
at 50k by a narrow margin. It costs 3.93% less CPU and 0.41%
less elapsed than ordinary search at 50k. At 10k even the
model trained only on verified programs benefits from the
change of architecture. Its 4+ rate of 62.83% exceeds the
61.06% with a 50% mixture. The change from discarded work
is more promising at 50k. Test the simultaneous mixtures,
real only and permutations on fresh seeds. Rebuild the
no-answer comparison within the excluded source groups.

Evidence in `launch/{rotation-hc.sh,hctab.py}`, `hc-paid.json`,
`hc?b{10,50}-proof.json` and `audit-hc?b{10,50}.json`.
Training and harvesting costs still need charging for a
deployment claim.

## Which effects survive training randomness?

Repeating with the same seed reproduces every learned
array, program, grade and attempt charge. The table
averages rates over training seeds. No ensembling at
deployment.

| Data for nonlinear model | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---:|---:|---:|---:|
| Verified only | 72.16% | 61.65% | 73.77% | 64.31% |
| 25% discarded | 72.28% | 61.06% | 74.68% | 66.67% |
| 25% shuffled | 71.82% | 59.88% | 74.34% | 64.60% |
| 50% discarded | **72.97%** | **61.65%** | 74.57% | 65.78% |
| 50% shuffled | 71.13% | 58.70% | 73.54% | 63.72% |

For the 50% blend the first covering original controls
give 71.82% at 12.5k and 73.88% at 50k. The gain is
+1.15 points at the cheaper cap, positive at 4+. This
variant beats the same network learning only from
verified answers by 0.80 points on average at each
budget. On 4+ at 10k those two tie. At 50k the
winner varies by seed. The 25% blend misses the gate.
Keep the 50% blend, matched nonlinear controls and
the earlier linear result using only no-answer requests.
Freeze the selection now. Test both on the original
held-out source groups rebuilding all the auxiliary
data within each fold. Include the ordinary student
at 25%, 50% and 100% extra attempts to cover compute
and replay independently. For the nonlinear result
pair by generating program, keeping training seeds
together. Check training cost separately from deployment.

See `launch/{hindsight-seeds-hd.sh,hseedtab.py}`,
`hd-stats.json`, `hn{r,1,2}-fit.json`, `hd?b{10,50}-proof.json`
and `audit-hd?b{10,50}.json`.

## Rebuilding on excluded sources

![Discarded work and its controls](../reports/learning-value-20261221/discarded.png)

**The apparent advantage at 50k survives scrambling the
labels.** The 50% mixture beats the same nonlinear model
trained only on verified solutions by 0.73 points [0.11,
1.35]. Against shuffling the auxiliary labels the difference
is −0.02 [−0.51, 0.46]. A possible explanation is simply
less fitting of the verified data. At 10k the mixture
beats shuffling by 0.49 [−0.11, 1.10] but has no clear
advantage over the linear student. It also trails
verified-only neural training on 4+ by 1.08 points at
10k [−2.52, 0.33]. With only unanswered requests for
extra supervision even the linear model slips slightly,
including −0.84 [−1.68, −0.14] on 4+ at 50k.

The nonlinear blend uses 4.48% less job CPU and 3.63%
less elapsed than ordinary search at 10k, then 8.09% and
7.34% less at 50k. No method clears the accuracy or
efficiency gate even without the extra training work.
Do not advance to dev. No positive cost claim from this
order. The graph preparation diagnostic used a separate
low-priority process on other logical CPUs for part of
the last fold.

All training stayed within each fold, and the original
prices and search path replayed. No sampled column was
truncated or omitted. The independent replay sample
matched 100% of its outputs and every returned answer
had a verified grade. Intervals resample sources after
averaging the seed effects within each request.

See `launch/{hindsight-hv012.sh,hvprep2.py,learn-from-misses-hf.sh,discard-oof-go.sh,pool-hf.py,plot-discarded.py}`,
`hv?-prep.npz`, `hf*-fit.json`, `go-paid.json`,
`audit-hv?.json` and `audit-go0f?b{10,50}.json`.

## Solving with late pooling on tune, 2026-12-25 Pacific

**Dropping examples in training looks promising on long
problems.** The mixture with delayed pooling and random
omission reaches 75.60% at 50k. It is 1.72 points above
the ordinary solver but only 0.34 above the same mixture
with early pooling and no omission. At 10k early pooling
wins that comparison. Late pooling on verified training
alone also clears the initial screen.

| Pooling and data | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original prices | 71.48% | 59.29% | 73.88% | 64.60% |
| Early, verified | 72.85% | 62.83% | 73.88% | 63.72% |
| Late, verified | 72.85% | 61.06% | 75.26% | 66.37% |
| Early, mixture | 73.20% | 61.06% | 75.26% | 66.37% |
| Late, mixture | 72.51% | 60.18% | 75.26% | 66.37% |
| Late, shuffled auxiliary labels | 69.76% | 55.75% | 73.20% | 63.72% |
| Late, shuffled properties | 71.13% | 58.41% | 74.23% | 65.49% |
| Late, mixture with omission | 71.82% | 60.18% | 75.60% | 68.14% |
| Anonymous early, mixture | 70.10% | 56.64% | 72.85% | 60.18% |
| Anonymous late, mixture | 69.42% | 55.75% | 72.85% | 61.06% |

Numeric predictions here use the halfway logit blend. The
anonymous policies do not. Early pooling exactly reproduced
the programs and work of the prior nonlinear learner for
verified, mixed and scrambled training. At 50k the late
mixture with omission costs 7.8% less job CPU and 7.2%
less elapsed than the ordinary solver in this order.
At 10k its costs are −1.8% and +0.3%. At 12.5k the ordinary
solver reaches 71.82%. These costs exclude training.
All grades agree. See `launch/planned-pool-test-qe.sh`,
`qe{10,50}-proof.json` and `audit-qe{10,50}.json`.

### Before checking training randomness

Repeat the verified and mixture comparisons at seeds
0, 1 and 2 with rotated solver order. Include the same
omission with early pooling. With late pooling and omission
also try verification alone and permuted auxiliary labels.
Mask half of each training example set, rounding the retained
number up. Keep the original task-level summaries and the
whole set at inference. Enable the common nested call cache
in every arm for this confirmation. Compare early and late
directly at each matched training choice as well as against
the linear policy. Verify original programs on the shared
seed. Use the existing decision rules including larger
controls and rebuilding on excluded groups. Credit a
training change only if the gain survives its controls.

## The most predictive questions kept the inputs, 2026-12-25 Pacific

All source and transformed paths replayed. No timeouts
were recorded. With an intermediate as the new input
and any generated goal, verified paths provided examples
for 57.90% of the requests. 40.76% of those examples use
more than one priced operation. With discarded paths,
coverage was 35.27% and 21.42% used multiple operations.
There, 51.89% of the new questions came from unsuccessful
searches, including 34.37% from those without any answer.

| Paths | New questions | Auxiliary mass | Word loss | Loss on 4+ | Loss with shuffled targets |
|---|---|---:|---:|---:|---:|
| None | Verified only | 0% | −1.64% | +0.82% | — |
| Verified | Original inputs, intermediate goal | 25% | −2.29% | −0.70% | +1.63% |
| Verified | Drop unused inputs | 50% | −2.58% | −1.52% | +2.06% |
| Verified | New inputs, original goal | 25% | −2.47% | −1.05% | −0.81% |
| Verified | New inputs, any goal | 25% | −2.25% | −0.52% | +0.44% |
| Verified | Require a composition | 25% | −1.78% | +0.46% | +0.33% |
| Discarded | Original inputs, intermediate goal | 25% | −3.74% | −2.12% | +0.21% |
| Discarded | Drop unused inputs | 50% | −3.70% | −1.19% | +1.57% |
| Discarded | New inputs, original goal | 25% | −2.68% | −1.63% | +0.67% |
| Discarded | New inputs, any goal | 50% | −2.93% | −1.67% | +2.30% |
| Discarded | Require a composition | 25% | −2.04% | −0.54% | +0.01% |

Each row uses the halfway nonlinear blend and the best
mixture by mean relative loss over all and 4+. Changes
are relative to the original linear policy, on programs
it already solved on tune. A negative value is better.
The best linear change was −0.60% overall and −0.25% on
4+, using discarded paths and unchanged inputs. Replacing
the inputs as well gave +0.15% and +0.18%. The 25%
linear mixture was better than the 50% mixture for all
these comparisons. The program distribution after changing
the starting inputs may be quite different from real
queries.

For actual 10k and 50k search use the 25% nonlinear mixture
for the first four transformations on each path source.
Include the stronger 50% settings for dropping unused
inputs on verified paths and new inputs with any goal
on discarded ones, with matched unchanged-input controls.
Check original vs new inputs for the linear learner on
discarded paths. Keep real-only and shuffled comparisons.
Skip the composition-only transformations. They had the
worst losses on 4+ for both sources. See
`launch/{cutdata.py,cut-c.sh,train-cuts-cvcu.sh,hvnet2.py,cutlin.py,hvdiag.py}`,
`c{u,v}-cut.log`, `c{u,v}-*-prep.npz` and `c-proxy.json` in the
main evidence directory.

## Changing both inputs and targets on actual requests

**The best tune result ties the unchanged-input result
at 50k.** These learners get 25% auxiliary training
from discarded computations. The remaining data are
verified solutions. The nonlinear learners mix their
predictions equally with the original policy.

| Tune | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% |
| Nonlinear, verified only | 72.85% | 62.83% | 73.88% | 63.72% |
| Change targets | 72.51% | 61.95% | 75.26% | 67.26% |
| Change inputs | 72.85% | 61.95% | 74.57% | 65.49% |
| Change both | 73.20% | 62.83% | 75.26% | 67.26% |
| Both, shuffled | 71.82% | 60.18% | 74.23% | 65.49% |
| Both, linear | 72.16% | 59.29% | 75.26% | 67.26% |

With the nonlinear learner changing both, deployment
costs 6.4% more CPU and 2.9% more elapsed at 10k.
At 50k it saves 7.8% and 7.6%. Shuffling saves 11.3%
and 11.1% there. Independent grading passed. This is
one training seed. Preparation, including generating
the discarded work, and fitting remain extra. See
`launch/change-starts-cb.sh`, `cb{10,50}-proof.json`,
`audit-cb{10,50}.json`. 2026-12-26 Pacific.

### Before replicating the starting-point comparison

Repeat the 25% nonlinear contrasts above for seeds 0,
1 and 2. Rotate the same linear fits as deterministic
controls. Recheck the first fit against the previous
solutions and weights. Include changing only inputs,
changing only targets and the shuffled labels for
each. Use the original at the same cap, 25%, 50%
and 100% extra as needed. Confirm the same screen
against the first original with covering median
deployment costs. Require a gain over both the
unchanged-input learner and verified-only with
the same architecture as well as over shuffling
to pursue changing inputs on excluded sources.
Expect the differences to shrink across seeds.
Evidence prefix `cbr`.

## Repeating the starting points changes the cost decision

At 50k, changing both inputs and goals still gains
**1.15 points** over the original at equal attempts.
Median elapsed time is 0.25% higher. The first
registered covering budget is 62.5k. The advantage
then drops below a point at both limits. The initial
promotion rule fails.

| Tune, changing both | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Nonlinear mix | 72.39% | 61.06% | 75.03% | 66.96% |
| Original with 25% more attempts | 71.82% | 60.18% | 74.57% | 66.37% |
| Change only goals | 72.05% | 61.06% | 74.57% | 66.37% |
| Change only inputs | 72.05% | 60.77% | 74.68% | 66.08% |
| Both, shuffled | 72.16% | 60.47% | 73.54% | 63.13% |

* At 10k the mix used 4.74% more deployment CPU
  and 3.61% more elapsed than the original. At
  50k it used 1.99% less CPU. The solve differences
  at covered cost were +0.57 [−1.51, 2.79] and
  +0.46 [−1.77, 2.77]. At the same cap it beat
  shuffling by 0.23 and 1.49 points. Its lead over
  verified-only neural training was 0.23 and 1.26.
  At 50k compared to changing goals alone the margin
  was +0.46 [0.00, 1.03]. The lower bound includes
  zero. The initial fit and repeated deterministic
  predictions agreed. Independent grading passed.
* These are equal-seed comparisons of deployed
  models. Generating auxiliary tasks and fitting
  remain extra. See `launch/{cbrepeat.py,repeatread.py}`,
  `confirm-cbr.log`, `cb-pooled.json`,
  `cbr?b*-proof.json` and `audit-cbr*.json` in
  the same directory. 2026-12-26 Pacific.

## The gain from late pooling shrinks across seeds

**Stop here.** With half the examples randomly omitted
during training, late pooling of the mixture reaches
71.82% at 10k and 74.80% at 50k on tune. All training
seeds preserved the original requests and splits.
Rotating the order of the solvers gives the following
changes in points against the first linear reference
covering median deployment CPU and elapsed. Extra
training remains unpaid.

| Training | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Early, verified | 0.00 | +1.47 | −0.80 | −2.06 |
| Late, verified | +0.34 | +0.29 | +0.34 | +0.29 |
| Early, mixture | +0.80 | +1.47 | 0.00 | −0.59 |
| Late, mixture | +0.69 | +0.88 | +0.11 | −0.59 |
| Early, mixture with omission | +0.46 | +0.29 | +0.69 | +1.18 |
| Late, mixture with omission | −0.34 | −0.29 | +0.92 | +1.77 |
| Late, verified with omission | +0.57 | +0.88 | +0.80 | +1.47 |
| Late, shuffled mixture with omission | −1.37 | −3.83 | −0.69 | −2.06 |

* At 50k, late pooling with omission on the mixture
  saves 1.6% CPU and 0.4% elapsed. The solve gain is
  +0.92 [−0.60, 2.50] vs linear. At 10k the linear
  control needs 15k for both clocks to cover.
  No comparison passes either promotion criterion.
* Holding attempts and omission fixed, the late mixture
  beats the shuffled mixture by 1.37 [0.11, 2.86] and
  1.60 [0.48, 2.86]. But the changes vs verified only
  are −0.57 [−2.21, 1.10] and +0.11 [−1.03, 1.31].
  Shuffling can damage a learner. Beating it alone
  does not show useful data augmentation. Moving pooling
  later changes the mixture by −0.46 and +0.11 without
  omission, −0.46 and +0.23 with it.
* The common initial fits reproduced the earlier
  programs. Independent grading and repeated linear
  controls passed. See `launch/pool-repeat-qp.sh`,
  `launch/setnet3.py`, `launch/repeatread.py`,
  `qp-pooled.json`, `qp-pooled.log` and per-cell
  `qpr?b*-proof.json` and `audit-qpr*.json` in the same
  directory. 2026-12-26 Pacific.
