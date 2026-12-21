# Can an agent learn more by choosing when to return to a problem?

## Prediction, 2026-12-21 Pacific

**Solve the cheap problems first. Learn from them before
paying for long searches.** A randomly ordered
[stream](traced-stream-learning.md) finishes hard problems
before the learner has seen many examples. If a batch of
requests is available together, the agent can discover
which ones are easy and use their answers to improve how
it solves the rest. This tests whether a curriculum helps
the computation that generates the data. [Self-paced
learning](https://papers.nips.cc/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html)
increases the difficulty of training examples. [Levin tree
search with context models](https://arxiv.org/abs/2305.16945)
learns from problems solved with increasing budgets. Here
every answer counts, training uses no grades, and the same
per-problem attempt ceiling applies to the entire sequence.
The earlier [bootstrap](traced-fast-bootstrap.md) charged
a separate set of training problems to the evaluation.

1. Use the same shuffled **training** groups as in the online
   experiment. Try a short pass on every pending request. An
   answer is final on its first submission, even if wrong.
   Retry only tasks without a program. Charge every attempt,
   including joins, restarts and repeated work, against that
   task's 50k limit. Hold timing boundaries and worker count
   fixed. The objective is solve rate and total cost over
   the batch, not fast first response on a live stream.
2. Train only from previously submitted answers whose whole
   source group has finished. No task or related variant still
   waiting for a solution can appear in the fit. Use only the
   shown examples and the submitted operations, no hidden
   feedback. Start with the standard table and compare to
   uniform prices on every non-read word. Fit the ordinary
   price model, with and without function discovery before the
   final pass, and try fixed-size moments if competitive.
   No new operations before the final pass. Use the same
   positions, verification, grouping and charging conventions
   throughout. Record a digest at each fit and audit the
   chronology and total work per task.
3. Try initial limits of 256, 1k and 4k followed by the
   remaining effort. Also try 512 then 4k, or 1k then 10k
   and the remainder. Include fixed search with the same
   restarts to isolate the change in order from learning.
   Compare fresh runs with the normal first-encounter stream
   and ordinary fixed 50k, then 75k or 100k to cover total
   CPU and elapsed if needed. Check reversed scheduling order
   and repeat shuffled seeds where the reading depends on
   variation. The restart comparison needs the same total
   attempt cap per task. If needed, include intermediate
   total caps for matched compute.
4. Seek 1 point more than shuffled learning from the same
   starting prices at no greater total cost or at least 15%
   less total CPU at no lower accuracy and no higher elapsed.
   Require positive 4+ and a positive paired interval by
   source to claim a solve improvement. Inspect the fraction
   of answers that fail grading, and whether a schedule
   affects transfer to new groups. Compare to simple restart
   and one-pass search even if no schedule beats the stream.
   Check any promising recipe on tune and then on excluded
   groups, with fresh fits inside each fold. No use of dev
   as a pool for learning or for model selection. Evidence
   under `checkpoints/traced-open-20261220/` in the main
   checkout.

## Which problems should a learner see first?

**Before the order comparison.** On shuffle 0, a cheap first
pass of 1k attempts followed by learning functions gives
69.61% vs 71.85% on the ordinary stream. At the final fit the
ordinary stream has 29.59% longer examples in its history.
The easy-first curriculum has only 12.82%, though it has a
lower fraction of wrong answers (15.14% vs 20.51%). Both use
whole groups and 50k attempts per task. The longer first pass
at 4k improves the representation of long tasks to 20.21%
without closing the gap in overall solve rate (70.09%).
See `pk-check.log`, `pkb-l4000.json` and their rows.
The selected data differ. An intervention on the order can
probe whether that difference matters.

Try choosing what to solve first by **what could help on
the rest**. Use a batch in which all questions are known,
with no answers or grades. Spend every question's budget
on one search and submit once. Only change the order of the
usual online stream. For each source group take the mean
of the original question vectors using shown examples.
Standardize them over the pool, floor scales at 0.25 and add
a constant. Let A start at 0.05 times the pool size times
the identity. After selecting a vector x, add xxᵀ to A.

* Selection by novelty takes the largest xᵀA⁻¹x. Take the
  smallest for the opposite control. Also test
  [farthest-first coverage](https://arxiv.org/abs/1708.00489)
  in the same feature space starting with a random group.
* [Transductive experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf)
  motivates taking the largest reduction in uncertainty over
  the pool. Compute the sum over z of (zᵀA⁻¹x)² divided by
  (1 + xᵀA⁻¹x), by rank-one updates. Compare to a direct
  calculation. Leave the final half in shuffled order once
  the last update is determined. Check order and training
  digests independently.
* Start at seed 0 on the ungraded stream. Use standard and
  uniform initial costs, the library learner and optionally
  fixed-size ridge. Compare the same chronological updates
  and 50k search cap to a fresh shuffle control. Keep every
  problem, including those used early. Charge selection
  to full CPU and elapsed. Report 4+, the accuracy of the
  initial batch and how the examples used for updates
  change. Compare promising orders to fixed search at
  higher caps and other shuffles. I predict that reducing
  uncertainty across the pool beats seeking outliers.
  Require the original one-point gain or the 15% CPU
  saving and the original timing, interval and transfer
  checks to claim progress beyond random order.
  No dev questions are available to these schedules.

## Changing the order of questions

**Keep shuffling.** Choosing groups to reduce total uncertainty
does beat choosing outliers by variance. Neither reaches
the registered improvement over shuffling. Taking the
smallest uncertainty makes the first batch much easier,
but teaches a narrower set of paths. With given prices it
raises first-batch accuracy from 68.46% to 79.25%, while
final accuracy drops from 71.85% to 68.73%. The share of
4+ tasks in the trajectories used for the final update
drops from 29.59% to 23.31%. The opposite extreme, seeking
maximum distance, gives 36.32% from 4+ tasks but 23.30%
incorrect fits among those training submissions vs 20.51%
for shuffle. These associations do not isolate the cause.

| Order | Initial prices | First batch | Whole stream | 4+ | Total CPU (s) | Elapsed (s) |
|---|---|---:|---:|---:|---:|---:|
| Shuffle | Given | 68.46% | 71.85% | 55.76% | 102.48 | 26.38 |
| Reduce total uncertainty | Given | 63.37% | 70.24% | 52.67% | 110.03 | 27.96 |
| Smallest uncertainty | Given | 79.25% | 68.73% | 51.26% | 103.04 | 26.83 |
| Farthest first | Given | 57.34% | 70.14% | 53.09% | 108.72 | 27.68 |
| Largest uncertainty | Given | 60.59% | 69.95% | 53.23% | 118.15 | 28.90 |
| Shuffle | Equal | 62.37% | 70.04% | 53.79% | 125.47 | 29.38 |
| Reduce total uncertainty | Equal | 57.92% | 69.41% | 52.67% | 121.36 | 29.25 |
| Smallest uncertainty | Equal | 73.90% | 66.88% | 49.44% | 125.02 | 30.06 |
| Farthest first | Equal | 52.75% | 70.24% | 53.51% | 125.26 | 29.87 |
| Largest uncertainty | Equal | 54.19% | 68.49% | 51.69% | 127.98 | 30.20 |

The strongest ordered result over shuffle with equal
prices is +0.20 points, with worse 4+ and elapsed.
Selection itself cost 0.93–1.09 CPU seconds. Seed 0,
function learner at 50k, each group submitted once.
No order met the screen for additional seeds. The direct
calculation, history and independent grading checks passed.
See `launch/{active-order.sh,choose.py,choosecheck.py}`,
`qo0-checked.json`, `qo0-*.monotonic.json` and
`audit-qo0.json` in the same directory.

## Short attempts before long ones

**Cheap early answers biased the training data.** With the
given starting prices and the function learner, only 7.17%
of the paths available after 256 attempts came from 4+ step
problems. Among those paths 12.39% were wrong. After 4k,
20.21% came from 4+ and 17.79% were wrong. At the final
update in the ordinary stream these figures were 29.59%
and 20.51%. The cheap paths looked more reliable and taught
a less successful policy. The schedule also locks in early
answers and repeats work, so this does not isolate why.

| Start | Learner | Attempts before final pass | Solved | 4+ | CPU s | Elapsed s |
|---|---|---|---:|---:|---:|---:|
| Given | Functions | Stream | 71.85% | 55.76% | 105.43 | 27.35 |
| Given | Functions | 256 | 65.76% | 45.37% | 101.80 | 25.63 |
| Given | Functions | 1k | 69.61% | 50.42% | 94.00 | 24.87 |
| Given | Functions | 4k | 70.09% | 50.28% | 93.08 | 24.80 |
| Given | Functions | 1k then 10k | 70.87% | 52.25% | 89.94 | 25.39 |
| Given | Ridge | Stream | 71.07% | 54.35% | 106.65 | 25.60 |
| Given | Ridge | 1k then 10k | 71.26% | 52.81% | 94.82 | 24.94 |
| Given | Fixed | 1k then 10k | 65.56% | 44.52% | 89.25 | 23.19 |
| Equal | Functions | Stream | 70.04% | 53.79% | 125.30 | 29.37 |
| Equal | Functions | 512 then 4k | 68.92% | 50.00% | 104.90 | 26.35 |
| Equal | Ridge | Stream | 69.02% | 52.11% | 128.37 | 28.71 |
| Equal | Ridge | 512 then 4k | 69.12% | 51.54% | 105.82 | 25.79 |
| Equal | Fixed | 1k then 10k | 60.98% | 41.01% | 152.41 | 31.28 |

At 50k with the given prices, fixed one-pass search solved
67.17%. The best schedule with functions saved 14.69% CPU
and lost 0.98 points to shuffled learning. None cleared
the solve gate. One variant with equal initial prices,
[ridge](traced-stream-statistics.md) at 512 then 4k,
saved 17.57% CPU and 10.17% elapsed without a drop overall,
though the 4+ estimate fell. Repeat this cost comparison
in both remaining orders, reversing the order of execution
and comparing to fixed with exactly the same restarts.
Also compare to the stronger ridge stream with doubling.
Require the original CPU and elapsed thresholds against the
same estimator with ordinary updates. Only pursue transfer
if it clears that test. No dev or test use.

Each phase used a fresh worker pool. Each correct and
incorrect submission counted immediately. Cumulative
attempts, training prefixes, order, complete source groups
and independent grades checked. See
`launch/{self-paced.sh,self-paced-more.sh,self-paced-flat.sh,pace.py,paceproof.py}`,
`pk{,b,c}-checked.json` and `audit-pk{,b,c}.json` in the
campaign directory.

### Does the restart saving replicate?

**The CPU saving does. The accuracy requirement fails.**
At 512 then 4k with equal initial prices, the learner
reaches 69.12% regardless of arrival order. A whole
batch is available and an update uses all eligible
answers. The ordinary ridge stream averages 69.57%.
The difference is −0.45 points [−1.59, 0.66], with
15.48% less CPU and 6.96% less elapsed. This misses
the registered target of no decline. Compared to the
stronger [doubling rule](traced-stream-statistics.md#earlier-updates-help-from-an-equal-start)
at 70.73%, the change is −1.61 [−2.77, −0.46], with
12.24% less CPU and 5.67% less elapsed. For 4+ the
difference is −2.57 [−4.60, −0.62]. The ordinary stream
predicts a new group only once. Restarting can still beat
fixed prices under exactly the same restarts (61.42% →
69.12%, 30.31% less CPU and 18.07% less elapsed).

These are paired differences clustered over sources
across the orders. All attempts and grades checked.
The pooled comparison retains the first order of the
original pilot and uses the fresh fixed restart control.
A rerun of the original stream control agreed at 69.02%.
The doubling comparison uses the earlier timing block.
No transfer trial. See `launch/{pace-confirm.sh,paceagain.py,streamreport.py}`,
`pr*-checked.json`, `audit-pr*.json` and `pr-orders.json`.
