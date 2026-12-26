# Which questions should the learner pay to answer?

## Before choosing a practice set, 2026-12-25 Pacific

[Shortening searches](traced-choosing-what-to-practise.md)
reduces training work. Another option is to leave related
questions unanswered so that other searches can go deeper.
Select **before** seeing a solution. Use only each batch of
training requests as it becomes available. The model must
still answer every request on the held-out split.

Try [experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf)
for [a learner that estimates prices by ridge regression](traced-stream-statistics.md).
Let x be the shown-pair features with an intercept after
standardization on the available requests. Let M be the
inverse regularized sum of outer products of already
accepted training examples, with ridge penalty 16. For a
pool X the predicted reduction in summed variance if x
provides one label is

```
||X M x||² / (1 + xᵀ M x)
```

Greedily maximize that reduction over current requests,
updating M as if each selected question will provide a
label. After a batch, keep only *actual* successes in M.
This treats all labels equally. It ignores their number
of operations, policy errors and changes to the library.

* Also predict label availability and search work from
  past selected questions only, using linear ridge fits
  on the same features. Weight each estimated reduction
  by predicted success divided by predicted cost. Use
  attempts as the reproducible cost, clipped to 5% of
  the cap and above. Compare with using predicted yield
  per attempt alone, random selection, and reversing
  the variance criterion. Recompute weights between
  batches, with equal weights at cold start. Keep half
  of each batch, in arrival order. Try 75% as a secondary
  option for coverage. No source metadata in selection.
* First simulate selection on the existing forward
  [correction histories](traced-learning-from-corrections.md)
  with 50k attempts, using only the selected feedback for
  the next choice. Measure work, correct solutions and
  diversity of verified actions retained, including 4+.
  Validate the formula against direct inversion. The
  original search policies have seen the full prefix.
  Only live training can establish cost or transfer.
* Expect a better trade of work for information with
  cost-aware selection. Try the rules live on order zero
  if one saves 10% of attempts relative to random with at
  least as many verified solutions, or retains at least
  5% more distinct non-read primitive actions at equal
  selection rate. Compare to all questions with 50k
  attempts, and to equal shorter caps with similar
  measured work. Same initial uniform prices, doubling
  batches, growing vocabulary and backward steps only
  at deployment. All held-out questions at 10k and 50k.
  Keep selection, failed searches and verification on the
  bill. Check that selecting all reproduces every answer.
* Repeat survivors across orders if they save 10% on
  both clocks within half a percentage point of full
  training at 50k or gain a point at a cap with 4+
  improvement for at most half a point lost at the other.
  To credit selection require a gain over random and
  uniform shortening. Give the cheaper solver 25%, 50%,
  100% more attempts, then double until it covers CPU and
  elapsed. Check on excluded sources with refits and
  require a positive lower paired 95% bound at covered
  cost with better 4+ accuracy before any dev proposal.
  Keep the locked test closed.

Artifacts under `checkpoints/learning-value-20261221/` in
the main checkout.

## Replaying the training choices, 2026-12-25 Pacific

**Trading information against cost selects cheaper
questions without losing as much long-program coverage.**
It retains 54.81% of the verified longer solutions for
43.72% of the original attempts. Compared with random
selection it keeps more such solutions and spends less
work in every order. Predicted yield alone retains the
highest share of verified solutions but loses diversity.
Variance alone keeps the broadest set of operations.

| Practice rule | Fraction kept | Attempts | Verified | Verified at 4+ | Distinct operations | Distinct at 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Random | 50% | 50.80% | 49.89% | 49.05% | 87.02% | 79.02% |
| Variance | 50% | 53.48% | 48.12% | 50.41% | 91.42% | 81.34% |
| Variance × yield | 50% | 43.72% | 52.85% | 54.81% | 87.23% | 77.62% |
| Yield per attempt | 50% | 42.87% | 53.19% | 46.65% | 83.38% | 71.04% |
| Reverse variance | 50% | 45.10% | 52.48% | 39.38% | 68.79% | 61.07% |
| Random | 75% | 75.95% | 74.80% | 73.70% | 95.37% | 90.75% |
| Variance | 75% | 77.39% | 73.84% | 81.37% | 96.09% | 92.65% |
| Variance × yield | 75% | 69.33% | 77.75% | 80.17% | 95.84% | 90.31% |
| Yield per attempt | 75% | 66.92% | 79.02% | 73.98% | 92.74% | 85.45% |
| Reverse variance | 75% | 69.74% | 77.75% | 74.82% | 87.54% | 83.05% |

Shares are relative to all practice in each order,
then averaged. Inlining the library makes distinct action
counts comparable across updates. Distinct operations
exclude reads. These results describe selection on old
searches, with **no** estimate of later solve rate.
The learner making each prior search had access to
all earlier solutions. For the selector the prior is
restricted to earlier *selected* questions. Predicted
success and attempt cost fractions each have a 5% floor
and 100% ceiling. The greedy update agrees with explicit
inversion on synthetic inputs.

Continue with all half-size rules and the 75% versions
of weighted, yield and random on order zero. Compare
with full practice, and with the live 20k, 25k and
30k uniform caps in [the earlier study](traced-choosing-what-to-practise.md).
Use the 50% weighted rule as primary. Keep the same
criteria. See `launch/{question_design.py,test_question_design.py,designstudy.py,designstream.py}`
and `qd1.json`.

## First live order, 2026-12-25 Pacific

![Choosing before solving](../reports/learning-value-20261221/choose-practice.png)

**Repeat the weighted selection.** At 50k deployment
attempts, spending up to 50k on each of a selected
half of training requests reached 74.57%. Full practice
reached 74.23%, and spending up to 20k on every training
request reached 72.51%. The respective costs including
training were 74.1, 114.7 and 90.2 CPU seconds and 22.4,
27.1 and 24.2 elapsed. Attempt totals during training
were 49.79%, 100.00% and 48.04% of full practice.
Even at similar attempt totals, choosing fewer questions
can save time on grading and updating the library.
Selection itself took 0.96 CPU seconds. The policy
retained 49.90% of all verified solutions and 47.03%
of the longer ones, relative to full practice.

The paired interval for the improvement over full
practice at 50k runs from −2.36 to +3.17 points.
Against a random half the gain is 2.75 [−0.33, 5.71].
Information alone trails by 2.06 [0.00, 4.36] and success
per attempt by 3.09 [0.37, 6.14]. That last comparison
also uses less CPU and elapsed time for success per
attempt alone. The joint decision earns a repeat without
settling the attribution.

| Select 75% of each batch | Tune 10k | 4+ | Tune 50k | 4+ | CPU at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Random | 69.07% | 54.87% | 72.85% | 62.83% | −20.03% | −9.60% |
| Yield per attempt | 68.73% | 52.21% | 74.23% | 64.60% | −21.70% | −10.57% |
| Information × yield | 69.42% | 56.64% | 74.23% | 67.26% | −17.53% | −7.00% |

Replaying every choice from the observed selected
history reproduced it. On the first batch all selected
answers reproduced the original full search, before
selection could change the next policy. Selecting
everything reproduced the full training and evaluation
answers. Initial and final grades were checked independently.
See `launch/{choose-practice-qd.sh,qdstats.py,plot-choose-practice.py}`,
`qd-early.json`, `qd0*.monotonic.json` and
`audit-qd0*.json`.

### Before changing the order

Repeat all selections on orders 1 and 2. Use the
same 50% weighted selection as primary. Report medians
of complete costs and group paired outcomes over orders
by their generating program. Reinvest the savings at
50k and 10k against the same full practice as
[the shorter-cap study](traced-choosing-what-to-practise.md#what-if-we-reinvest-the-savings).
Keep the last affordable point and the registered
first covering point separately. Include random and
the two separate factors at 50% selection before
crediting the combination. Also check 75% selection
if it qualifies on measured costs. No dev comparison
without the excluded-source trial.

## Choosing half saves time across orders, 2026-12-25 Pacific

![Selection after varying practice order](../reports/learning-value-20261221/practice-orders.png)

**The time savings survive. The improvement over full
practice does not.** The weighted half reached 73.65%
versus 73.88% with full practice at 50k, a change of
−0.23 points [−2.03, +1.50]. The difference in each
order was +0.34, −0.34 and −0.69 points. At 10k it
reached 69.76% vs 69.53%. The selection rule estimates
how much each question will reduce uncertainty on the batch,
weighted by estimated success per attempt.

| Practice | Training attempts | Verified solutions | 10k | 50k | 4+ at 50k | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| All, 50k | 100.00% | 100.00% | 69.53% | 73.88% | 65.19% | base | base |
| All, 20k | 47.64% | 92.62% | 68.04% | 72.74% | 62.54% | −23.18% | −13.50% |
| Weighted half | 48.58% | 50.53% | 69.76% | 73.65% | 64.60% | −36.44% | −17.90% |
| Random half | 55.66% | 47.74% | 68.84% | 72.62% | 61.65% | −36.92% | −17.89% |
| Information half | 57.41% | 46.75% | 68.73% | 72.85% | 62.24% | −34.23% | −16.39% |
| Yield half | 45.98% | 52.07% | 67.93% | 71.13% | 58.70% | −41.83% | −21.46% |
| Reverse information | 46.89% | 51.54% | 62.66% | 67.24% | 50.74% | −48.17% | −23.42% |
| Weighted 75% | 72.57% | 76.13% | 69.07% | 73.20% | 63.72% | −17.53% | −7.00% |
| Random 75% | 79.12% | 73.29% | 69.07% | 73.31% | 62.83% | −20.03% | −9.60% |
| Yield 75% | 69.04% | 78.00% | 68.04% | 73.08% | 62.83% | −23.00% | −10.93% |

Training shares are relative to full practice within each
order. Time changes compare the median costs of practice
plus deployment at 50k. Scores are means across orders on
the same tune problems, with paired 95% intervals resampling
program groups. No adjustments for multiple comparisons.

Choosing for information alone retained 91.15% of
distinct primitive operations in correct solutions. Random
selection kept 89.67% and weighting kept 89.60%. **Why the
policy works is still open.** At 50k weighting beats random
by 1.03 points [−0.25, +2.33] and information alone by 0.80
[−0.49, +2.14]. Maximizing expected labels per attempt gives
up 2.52 points [+0.97, +4.19] to weighting but costs less.
Even the 20k rule retains 96.61% of distinct operations.
Raw label volume and vocabulary coverage alone give a poor
guide to transfer here.

Reinvest savings for the weighted, random, information and
yield halves. No 75% version clears the repeat criterion.
Include the uniform shorter budgets from the linked study
before deciding what generalizes. Hold dev out.

All decisions replayed from each selected history, all
first and final grades agreed, and selecting all reproduced
the full practice searches. A wrapper terminated during the
first regrade on the second order. Archived the partial
audit in `interrupted-qd1/` and reran the audits from complete
search records. Only complete cells enter any comparison.
See `launch/{practice-new-orders-qd.sh,resume-orders-qd.sh,qdstats.py,qdlive.py,plot-practice-orders.py}`,
`qd-all.json`, `qd-live-vocab.json` and `audit-qd*.json`.

### What labels does a selected history help predict?

**Before comparing transfer within training, 2026-12-25 Pacific.**
Look ahead one batch using the existing histories. For each
choice of practice, fit the ordinary price model with fixed
primitive vocabulary and predict the operations in the *same*
next batch of correct full-practice solutions. Expand learned
functions and ignore reads, which have a fixed price. Do
not use the last batch to train a predictor of an earlier one.
Drop the first batch, when there is no history. Each new
source is still unseen, and the teacher that produced its
target knows earlier full practice. This biases the diagnostic
toward full practice.

Keep two versions. In one, learn from the answers the
selected learner actually earned. In another, replace these
answers with the full learner's answers on the selected
questions, failures included. The second controls for
changing search success and labels after early selections.
It gives up the live cost interpretation. Compare mean
negative log probability per priced operation, and per
operation in 4+ programs, relative to a random half. Also
check the pure frequency estimate. No new grading or solve
claim from this replay.

If information plus yield helps by representing useful
conditioning evidence, it should bring down conditional loss
vs random and yield alone in both versions, with a larger
gain than on marginal frequency alone. An advantage only
in the live version would point toward a change in which
answers earlier practice made available. A gain for full
practice despite its similar solve rate would warn against
choosing practice by imitation loss alone.

### Better prediction fails to explain the solve rates

**Reject the explanation.** On future full-practice answers,
the weighted half predicts operations *less* accurately than a
random half. Conditional loss changes by −0.24%, +2.77% and
+1.63% across the orders. The aggregate sign remains when
the selected history gets the full learner's answers.

| Training | Earned, conditional | Earned, 4+ | Earned, frequency | Common, conditional | Common, 4+ | Common, frequency |
|---|---:|---:|---:|---:|---:|---:|
| Random half | base | base | base | base | base | base |
| Weighted half | +1.36% | +0.37% | +1.30% | +1.38% | +0.73% | +1.00% |
| Information half | +0.82% | −1.17% | +1.46% | +0.97% | −0.42% | +1.16% |
| Yield half | +2.55% | +3.30% | +0.84% | +2.77% | +4.13% | +0.99% |
| Reverse information | +14.91% | +16.88% | +3.83% | +16.82% | +18.18% | +4.20% |
| All, 20k | −6.92% | −5.79% | −2.45% | −8.01% | −7.06% | −2.58% |
| All, 50k | −10.51% | −8.88% | −3.67% | −8.01% | −7.06% | −2.58% |

Each column gives the change in **log loss**, so a decrease
is better. Compare the mean over orders relative to the
corresponding random policy. The 4+ columns use conditional
predictions. The common history includes full answers on
every selected question, hence its identical results for
the two rules that select everything. See `launch/qdwhy.py`
and `qd-why.json`.

Full practice does give a much better prediction of its
own future answers. Even full practice at 20k predicts them
better than the weighted half, yet it loses in the tune solve
comparison. This test favors imitation of full practice, ignores
the benefits of acquired functions and has no information about
questions that stumped the teacher. Keep the solve and time
tests as the decision.

## Reinvesting the savings at 50k, 2026-12-25 Pacific

![Where the practice savings go](../reports/learning-value-20261221/spend-savings.png)

**The selected half plus deeper search beats full practice
on tune.** At the last point within both median time budgets,
the primary rule reaches 76.06% vs 73.88%, a gain of 2.18
points [0.11, 4.26]. CPU falls 15.42% and elapsed falls
4.24%. All orders improve. Selection by information alone
has an even higher point estimate at this cap, with little
room on elapsed time. Correcting for success and cost was
helpful at the smaller common cap. It is not clearly the
right way to allocate time overall.

| Select half by | 400k solve | 4+ | Gain vs full at 50k | Gain vs random at 400k | 800k solve | 4+ |
|---|---:|---:|---|---|---:|---:|
| Information × yield | 76.06% | 69.62% | +2.18 [0.11, 4.26] | +0.34 [−1.05, 1.68] | 76.29% | 70.21% |
| Information | 76.98% | 70.50% | +3.09 [0.79, 5.72] | +1.26 [−0.23, 2.77] | 77.66% | 71.98% |
| Random | 75.72% | 68.14% | +1.83 [−0.36, 4.22] | base | 75.72% | 68.44% |
| Yield | 74.46% | 65.49% | +0.57 [−1.76, 3.14] | −1.26 [−2.84, 0.24] | 74.57% | 65.19% |

Gains are percentage points with paired 95% intervals
resampling source groups. At 800k all four methods first
cover both clocks. The weighted policy costs 9.62% more
CPU and 12.67% more elapsed there. At 400k information
alone saves 8.19% CPU and 1.28% elapsed, random saves
14.65% and 3.93%, and yield alone saves 21.41% and 9.00%.

**The deployment workload matters.** These savings pay for
eight times the per-question attempt ceiling only under the
particular mix of training and deployment in this comparison.
Total time need not scale linearly with the cap. Some jobs
have unusually high grading costs. We used the original whole
jobs including these costs. Whether the result transfers
still depends on the short-budget check, cheaper ways to
practise and independent refits. A random half explains
much of this first gain. There is no reliable evidence yet
to credit the selection method itself.

See `launch/{pay-active-qs.sh,tuneprice.py,qsearly.py,practicecontrast.py,plot-spend-savings.py}`,
`qs-50-first.json`, `qs-contrast.json`, `qs?k*.monotonic.json`
and `audit-qs?k*.json`. The interim analysis reread only
complete 50k comparisons and verified the audits.

## Spending the short-search budget, 2026-12-25 Pacific

**The direction replicates at 10k on the same tune split.**
All the half-size policies can afford 320k. The reference
practises on every request at 50k then uses 10k on each
new problem. Keeping half the practice questions at random
explains most of the improvement.

| Practice | Solve | 4+ | Change vs full in points | CPU | Elapsed | First covering | Solve there |
|---|---:|---:|---|---:|---:|---:|---:|
| Full | 69.53% | 54.87% | base | — | — | 10k | 69.53% |
| Information × yield | 75.95% | 69.32% | +6.41 [3.74, 9.27] | −16.53% | −5.03% | 640k | 76.29% |
| Information | 76.86% | 70.21% | +7.33 [4.27, 10.68] | −11.61% | −2.25% | 640k | 77.43% |
| Random | 75.37% | 67.26% | +5.84 [2.86, 9.02] | −15.42% | −4.62% | 640k | 75.72% |
| Yield | 74.46% | 65.49% | +4.93 [1.93, 8.27] | −23.60% | −10.38% | 1.28M | 74.80% |

At 320k the weighted method gains 0.57 points [−0.84, 1.95]
over random, and information alone gains 1.49 [−0.11, 3.07].
All intervals resample source groups, keeping all orders
together. Recomputing the 50k comparison in the final analysis
reproduces the interim scores, costs and rounded intervals.

**How sensitive is affordability?** The earlier bills include
forming training groups each time. As a sensitivity check,
subtract just the logged grouping phase from each order
and require both costs to fit *in every order*. This models
receiving the same source partition for free. The weighted
half and the yield half can still afford 320k and 400k.
Both information and random fall to 80k for the 10k
reference and 100k for the 50k reference. With grouping kept but the
same order-by-order test, information falls to 40k and
100k, random to 80k and 200k.

Unusually expensive submissions can change the
answer to a timing question. In the new deployment jobs
we found two clusters after subtracting search CPU. A
particular program on a particular request occurred in
every expensive job and none of the others. It computes
extrema, generates a range between them and then measures
its length. Median residual CPU was 8.90 seconds with it
and 3.99 elsewhere. This is a post hoc association on
11.70% of jobs. We did not remove any of them or change
the objective. Training order can change deployment cost
through the program returned as well as the search itself.

See `launch/{tuneprice.py,practicecontrast.py,group_qs.py,group_cost_diag.py}`,
`qs-tune.json`, `qs-10-contrast.json`, `qs-grouping.json`
and `qs-residual.json`.

## Before independent fits on excluded sources, 2026-12-25 Pacific

The savings from half practice can buy more search on tune.
This may depend on both the particular tasks and how much
practice is charged per new request. Use the source groups
and disjoint fits from [learning from corrections](traced-learning-from-corrections.md).
Freeze a learner trained only on the complement of each
fold, then solve every request in that fold. Keep source
copies together and repeat across orders 0, 1 and 2.
Use the same visible feature space, ridge prior, choices
from past paid searches only, and search settings as on
tune. Reconstruct the selection from logged histories,
audit first and final grades, and check the deployment
models and bills independently.

* Primary question at 50k. Can weighting information by
  predicted yield, practising on half the questions and
  spending the savings on deployment improve on the
  corrected forward learner trained on all questions?
  Keep the 50k practice cap for both. Predict at least
  a point overall and an improvement on 4+. For controls
  use a random half, information alone and practising on
  every question at 25k. The last is the strongest short
  uniform training cap at affordable cost on tune for
  this reference. Test stopping after a prefix separately
  if [earlier snapshots](traced-practice-horizon.md) qualify.
* For each method charge rule discovery, practice,
  grouping, verification, selection and deployment. Sum
  across folds per order, then take medians. Give cheaper
  methods 25%, 50%, 100% more deployment attempts and
  double further until both CPU and elapsed are covered.
  At 50k extend this to cover the stronger multipass
  training reference as well. At 10k check only the
  full forward reference. Report the last affordable
  and first covering point for each. Include checks with
  grouping removed from **both** forward learners and
  the budgets imposed separately per order.
* Compare by paired 95% intervals resampling source
  programs. Keep every order of each program together.
  Require positive lower bound, better 4+ and both bills
  no larger for the primary gain. To credit selection,
  require the same gain over a random half and uniform
  shortening after each reinvests. Compare also to
  [dropping wrong answers](traced-learning-from-corrections.md)
  within the same budget. Carry a simpler method if
  selection has no advantage. A dev proposal must say
  which of these conclusions it tests and keep the
  stronger baseline. No locked test.

Private launcher and checks in `launch/{qfsched.py,qfread.py}`,
prefix `qf` under the same checkpoint directory.

### Before estimating the effect of reuse, 2026-12-26 Pacific

The 50k and 100k jobs have completed. Even doubling
deployment search after selecting half the questions
by estimated information times yield is behind practising
on all of them, 73.49% vs 73.89%. Simply halving practice
depth on every question gives 74.59%. At 400k deployment,
that last recipe reaches 76.21% at lower median costs than
the more expensive multipass reference at 50k (75.69%).
The covering caps and short-budget comparison are still
being measured. These are interim points, pooled over
out-of-fold training groups, not a deployment result.
See `launch/qflive.py` and `qflive-{50,100,400}.json`.

For a separate sensitivity check use the
[same expected cost calculation](traced-learning-from-corrections.md#a-finer-cost-comparison-by-varying-the-cap-between-deployments).
Compare changes in practice width, depth and prefix
length at one deployment, then at 2×, 5×, 10×, 20× and
100×, and when ignoring training. Keep the same 10k
and 50k references and 50k multipass reference. Include
discarding mistakes or imitating without verification
where the measured caps bracket those controls.
Mix adjacent **measured** caps within the budget based
on CPU and elapsed alone, averaged across orders or
required for each order in expectation. Results at a
missing bracket are bounds on the tested options only.
Predict that shortening practice uniformly suits a
short deployment but the ordering changes with reuse.
Use paired source intervals and distinguish projected
outcomes from actual runs. No new search or dev access.

## Less practice per question beats the chooser, 2026-12-26 Pacific

[Which cuts survive when training and deployment must both fit?](../reports/learning-value-20261221/practice-depth.png)

**With a 50k deployment reference, keep the questions and
reduce the search on each one.**
A weighted half chosen for information and predicted yield
scored 73.49%, below both a random half by 0.55 points
[−1.16, 0.05] and shorter practice on every question by
1.10 [−1.82, −0.39]. Only the second difference is clear.
A cheaper alternative to correction is to drop mistakes.
That has a 0.23 point lead [−0.26, 0.71] over shorter
practice at this resolution. All numbers use independently
trained policies on groups excluded by generating program.

| Practice | Deployment | Solve | 4+ | CPU change | Elapsed change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct at 50k | 50k | 73.89% | 58.99% | — | — |
| Chosen half | 100k | 73.49% | 57.96% | −15.38% | −7.21% |
| Information alone | 100k | 73.91% | 58.33% | −10.84% | −3.99% |
| Random half | 100k | 74.04% | 58.01% | −18.07% | −7.68% |
| Correct at 25k | 100k | 74.59% | 59.93% | −7.52% | −4.18% |
| Drop mistakes | 100k | 74.82% | 59.93% | −8.51% | −4.15% |
| Imitate every fit | 100k | 74.69% | 59.78% | −9.75% | −5.07% |

All rows start at equal prices, learn from a forward stream
and use learned backward steps at deployment. The single-pass
training cost includes grouping, search, grading and learning.
Each row also pays for discovering backward steps once per
learner and for a complete graded deployment. The imitation
learner ignores grades but its measurements here still include
them. Median job sums include all folds per order.

At 100k shorter practice improved by +0.70 points [0.16,
1.25] over the full learner. It still fits every order
individually. Taking grouping out of both bills leaves
the same result. At the first cap above **both** costs
(200k), scores were 74.65% for the chooser, 74.87% for
information, 75.06% for random and 75.53% for shorter
practice. None of these last scores fits the budget.

### What changes with a smaller search allowance?

[Measured short deployments](../reports/learning-value-20261221/practice-short-deployment.png)

**At a 10k reference, random half practice works well.**
The shorter search on every question also helps, but
doubling its affordable deployment cap to 80k exceeded
the CPU allowance by 0.98% even though it fit elapsed.
Do not treat the ordering at this boundary as stable.

| Practice | Last affordable | Solve | 4+ | CPU change | Elapsed change | First covering at 160k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 10k | 70.84% | 53.89% | — | — | — |
| Chosen half | 80k | 73.31% | 57.72% | −10.73% | −3.47% | 74.38% |
| Information alone | 80k | 73.52% | 57.87% | −5.74% | −0.69% | 74.59% |
| Random half | 80k | 73.63% | 57.63% | −12.01% | −3.60% | 75.00% |
| Correct at 25k | 40k | 73.08% | 57.96% | −8.22% | −4.04% | 75.29% |

The random half gains 2.79 points [1.91, 3.70] overall
and 3.75 [1.90, 5.67] on 4+. The chooser gains 2.47 [1.61, 3.33]
over full practice but trails the random half by
0.32 [−0.90, 0.25]. With a common cap that fits every
order individually, only information alone falls back
to 40k, scoring 72.07%. There is no evidence for paying
to select requests by these rules.

### Comparing against the stronger learner

Using the [multipass learner](traced-counterexample-teacher.md)
with its own library and handwritten joins as the 50k
reference gives a larger allowance. It scores 75.69%
overall and 60.96% at 4+. With 400k attempts, the chooser
scores 75.43%, information alone 75.52%, random 75.65%
and uniform shorter practice 76.21%. The last method
gets 62.36% at 4+ and saves 16.41% CPU and 6.14% elapsed.
Its gain of 0.52 points [−0.49, 1.55] fails the solve
criterion. First covering at 800k gives 76.13%, 76.15%,
76.20% and 76.62% respectively. Keep the stronger control.
These comparisons change multiple parts of the learner.

### Does the advantage depend on how often the policy is used?

These are **projections** from mixing adjacent measured
caps in proportions set by both clocks. One deployment
uses the measured request distribution once. Keep
the same distribution for longer service and divide
training cost by the reuse factor. With the 50k forward
reference and costs averaged over orders, 25k practice
scores 74.93% for one deployment (+1.04 [0.47, 1.62]),
73.60% for ten (−0.29 [−0.72, 0.13]). The chooser drops
from 74.22% to 72.41%. Against the multipass budget,
shorter practice changes from +0.63 [−0.39, 1.66] to
−1.54 [−2.51, −0.57]. Imposing both clocks for each
order gives +0.60 and −1.59 on that last comparison.

At the 10k reference the projected gain of the random
half falls from 3.54 to −0.37 points over the same
horizons. The 25k practice comparison at ten deployments
changes sign depending on the cost rule, +0.52 averaged
or −0.51 imposing the budget on each order. That estimate
is too sensitive to nominate a deployment policy.

The original reporting step lacked the clock comparison
helper after all jobs and independent replay finished.
Restored it and recomputed both reports on the same
outputs. Source intervals keep all presentation orders
of a source together and do not represent timing noise.
See `launch/{select-folds-qf.sh,qfsched.py,qfread.py,recheck-qf.sh,qfsens.py,qflottery.py}`,
`qf{10,50}{,-proof}.json`, `qfs{10,50}.json`, `qfl{10,50}.json`,
`qf50-{proof,validated}.log`, `qf10-proof.log` and
`audit-qf*.json` in the campaign directory.
