# Which functions pay for their place in a language?

## Before measuring marginal reuse, 2026-12-25 Pacific

The [current library](traced-open-search.md) rewards repeated
code. A function can also save work where **nobody has written
its body**. For example a long computation on lists may only
need to work on sorted nonempty lists at one call site. Another
function may do the same job there. Conversely, two apparently
excellent functions may compete for the same uses. Can a
learner tell what it still needs after each invention?

[Stitch](https://arxiv.org/abs/2211.16605) optimizes compression
after rewriting programs. [ReGAL](https://proceedings.mlr.press/v235/stengel-eskin24a.html)
studies generalization by refactoring, and
[decompiling a search policy](https://proceedings.mlr.press/v235/palmarini24a.html)
uses a learner to help choose abstractions. Here test whether
we can share calls by **executing** them on values from other
solutions. Make the comparison against a strong syntax-only
procedure that accounts for overlapping rewrites.

1. Use only the verified corrected student's mining archive.
   Expand the local vocabulary. Every repeated expression, a
   subtree with one or two arguments, and a subexpression that
   uses an argument twice can provide a candidate. Keep only
   calls saving at least one tree node at a training site. Start
   with the original functions and candidates used in at least
   two requests, and measure the rest separately. Compare the
   original induction set with using the complete solved archive.
   Keep the fit data and label weight fixed for comparisons.
2. For a call site collect its argument values and expected
   result from executing that solution. First check that the
   reconstructed tree works. Compare alternatives with the
   same argument and output types on all the shown executions.
   Require variation in each argument and result. Exclude a
   result that simply copies an argument. Probe argument swaps
   too. Record failures, undefined results and cases where the
   other function had no syntactic support in the request.
   For candidate substitutions that agree, check fresh
   executions on inputs from other mining requests when
   possible. Preserve the actual values at the site by
   re-executing its input subtrees on each panel. No equality
   guarantee follows. Check the entire rewritten program on
   the original training question before fitting any change.
3. For a fixed library, rewrite each tree by a shortest-path
   dynamic program. Require exact syntax for the first test.
   Add the behavioral alternatives in a separate test. To add
   a function greedily, recompute the savings it still offers
   given the existing library, over all its sites. Charge the
   definition once. Compare to the current independent savings
   estimate, frequency, a randomized library and optimizing
   node savings without the definition cost for a common
   library size. Measure how often functions become unused.
   A further objective uses estimated search cost on the
   expanded programs instead of node count. The ranking
   model must come exclusively from mining solutions.
4. Measure coding on excluded groups in the archived training
   paths. Split by original generating program. Count savings
   outside the groups supplying each new function, with root
   uses and internal uses separate. The earlier mining
   searches share a teacher across these groups so this
   is diagnostic only. Predict that choosing functions by
   marginal value will compress new solutions better. Predict
   that substitution by execution loses many apparent matches
   on other inputs. Carry it forward only if it adds a valid
   new encoding to at least 2% of solutions and still saves
   at least 0.5% of nodes compared to the same syntax-only
   procedure. Report the cost of finding these matches.
5. For a promising objective freeze the original library size
   and half that size. Also allow stopping at zero marginal
   gain. First compare to the original labels and reinduction
   from the same archive with the existing independent scores.
   Use the same regularized prices, total word weight and
   delayed cached learner at 10k and 50k on tune with 10%
   handwritten joins. A useful result gains a percentage
   point overall with a gain at 4+ steps at one cap and no
   loss above half a point at the other. Alternatively save
   10% solver CPU, gaining on both whole-job clocks with no
   loss. Include mining, induction, fitting, verification and
   deployment. Compare to giving the cheaper method 25%, 50%
   or 100% more attempts, doubling further to first cover
   both clocks. Rebuild without each held-out source fold
   for confirmation and require positive paired evidence
   by source, including gains on long problems, before any
   separate dev registration. Keep the locked test closed.

Private evidence in `checkpoints/learning-value-20261221/`
in the main checkout.

### Specifying the diagnostic

Use the source folds of the mining archive. Rebuild
function candidates within each fold complement from
the original induction paths or from all solved paths.
Score both on the same held-out archive. For a price
proxy fit a base-language classifier on that complement
using the streaming solver's accelerated fit. Use the
ordinary input-copy price of 3 and the library's default
price of 13 for every new call. Charge 13 per definition
node in this objective and one per node in the ordinary
one. Choose by this proxy, then use minimum node count
for the labels. The solver will refit the real prices.
Report how often a learned function occurs last and
below another operation, counting each separately.
Check the 96-function library, 48 and positive gains up
to 96. Compare the first 48 or 96 scored functions even
where the score is negative and give the independent
rule its original positive-only stopping variant too.

Carry forward a syntax-based selection if one of its
full or half libraries reduces held-out node count or
proxy cost by 0.5% relative to the corresponding
independent ranking, or if earlier stopping reduces
library size by at least 20% with at most 0.5% loss on
each. Use the full archive if induction sets disagree
and report both. Keep the substitution test on the
full training archive separate, including fresh panels.
Behavioral matches do not affect this syntax diagnostic.

## Charging only the savings still available, 2026-12-25 Pacific

**It improves syntax-based compression outside the
groups where the functions were discovered.** With the
complete archive and half the slots, the marginal rule
uses 1.70% fewer nodes than the independent estimate.
Across source folds the savings are 2.01%, 1.96% and
1.14%. At full size they are 0.90%, 1.28% and 1.19%.
For the earlier induction set alone, pooled savings
are 0.64% at half size and 0.48% at full size.

The table uses the complete archive. Each row compares
rewritten trees to the same original programs expanded
back to primitives. Unused is the share of selected
functions that do not occur in an optimal encoding
of these excluded solutions. Root and internal count
programs and can overlap. All syntax-only rewrites
expanded back to the original tree.

| Choice | Size | Nodes saved | Unused | Root | Internal |
|---|---|---:|---:|---:|---:|
| Independent | Full | 14.35% | 28.12% | 24.94% | 17.95% |
| Marginal | Full | 15.30% | 20.83% | 26.59% | 20.17% |
| No definition cost | Full | 14.94% | 30.21% | 25.00% | 18.86% |
| Independent | Half | 10.58% | 20.14% | 17.56% | 16.14% |
| Marginal | Half | 12.10% | 11.81% | 19.77% | 18.58% |
| Charge by price | Half | 6.58% | 32.64% | 10.34% | 12.44% |
| Random | Half | 3.75% | 54.86% | 6.76% | 3.47% |

The price proxy is a poor guide. At half size, a random
library cuts it 1.89% relative to independent choice.
Selection by price saves 1.48% while losing 4.48% on
nodes. The proxy charges all new calls the same and
rewards avoiding them when primitive prices are low.
With the full definition cost it never earns back
an addition on the excluded-group training complements.
Unused share is undefined for that empty library.
The keyword `inactive` in the raw diagnostic uses a
denominator floor for this case. The marginal rule
saves only 0.10% on the proxy at half size.

For actual search, take the complete archive.
Keep original labels as the main reference. Compare
independent, marginal, uncharged, frequency, price,
and random at both sizes. Compare early stopping
when the choices differ. Rebuild the original fit as
a check. The induction set is fixed across all of
the new choices. The diagnostic used 19.8 CPU seconds
for all variants, including held-out splits.

See `launch/{invention.py,library_dp.py,taildict.py}`
and `lf-library.json` under the checkpoint directory
above.

## Sharing a computation without sharing its syntax

**This crosses the diagnostic threshold for functions seen
in multiple programs.** Consider a solver that has learned
to count list elements at even indices, starting at zero.
It can use that call to replace taking a length, dividing
by two and rounding up. That substitution in the training
archive passed both fresh inputs and grading. A rewrite
can shorten the search description while making the
underlying execution more expensive.

The expanded training programs replayed on 99.32% of
requests under the native probe budget. Multiple-use
candidates had a matching call at a different site or
with different syntax on 31.14% of requests. 79.46% of
these matches came from functions with no direct syntactic
support in the request. Try fresh inputs from up to two
compatible mining requests from other generating parents.
Only a new typed argument tuple with a defined local
target counts. The enclosing solution can fail there.
If the proposed call fails to run there, it disagrees.

| Candidate pool | Agreed on fresh inputs | Failed | No fresh evidence | Matching CPU |
|---|---:|---:|---:|---:|
| Repeated | 57.26% | 42.29% | 0.45% | 4.87 s |
| Single use | 60.35% | 39.45% | 0.21% | 11.24 s |

Each trial adds only substitutions from its own pool.
Select by marginal node savings, rewrite, grade **the
whole changed solution** and revert failed changes.
Compare against syntax-only marginal selection from the
same candidate set. The new-encoding column includes a
different expanded tree, even when tied in length.

| Pool | Size | Verified new encoding | Rejected among changes | Additional nodes saved |
|---|---|---:|---:|---:|
| Repeated | Half | 4.03% | 1.39% | 0.87% |
| Repeated | Full | 4.66% | 4.65% | 0.87% |
| Single use | Half | 4.26% | 6.25% | 0.05% |
| Single use | Full | 5.57% | 2.97% | 0.29% |

All of these changes fit the visible pairs. Grading
rejected some on other examples. With repeated functions,
3.75% and 4.43% became strictly shorter through a verified
substitution at half and full size. Both libraries kept
87.50% of the corresponding syntax-only choices. This
is a description of training labels. The labels use
the original training feedback. No evidence of transfer
yet. The diagnostics ran on separate cores in parallel
with other timings.

For live search use the repeated pool at both sizes.
Compare the selected functions with only their syntactic
labels, the same library with verified new labels, and
original marginal functions with the new labels wherever
possible. Also try choosing and assigning labels from
matches on the original examples alone, still grading
each changed answer in full. No ungraded substitution
enters training. Keep the earlier solve screen. The
single-use pool falls short on savings.

See `launch/{semantics.py,sem_transfer.py,library_dp.py,invention.py}`
and `lf-{compare,tail}.json` in the same directory.

## Choosing a library on solved examples and using it on tune

**Execution-based selection just passes the first accuracy
screen.** With fresh checks, learning both definitions and
where to use them achieves 74.91% at 50k, a gain of 1.03
points on the original policy. Its paired 95% interval
[−1.12, 3.24] includes no effect. At 10k it gives up 0.34
points. Using only the original panels for local matches
leads at 50k but loses 0.69 points at 10k. Both approaches
still grade every changed program on the training problem.

| Choice from the full archive | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Keep the original library and labels | 71.48% | 59.29% | 73.88% | 64.60% |
| Independent | 70.10% | 54.87% | 72.16% | 59.29% |
| Frequency | 71.48% | 58.41% | 73.20% | 62.83% |
| Marginal without definition cost | 71.13% | 57.52% | 72.85% | 61.95% |
| Marginal | 72.16% | 59.29% | 74.23% | 64.60% |
| Marginal, half size | 70.45% | 57.52% | 72.16% | 61.06% |
| Fresh checks for selection only | 70.45% | 56.64% | 73.88% | 63.72% |
| Fresh checks for label assignment only | 72.16% | 59.29% | 74.57% | 64.60% |
| Fresh checks for both | 71.13% | 57.52% | 74.91% | 65.49% |
| Original panels for both | 70.79% | 56.64% | 75.26% | 66.37% |
| Fresh checks for both, half size | 70.79% | 57.52% | 72.85% | 61.95% |

Pricing by the base classifier, random selection and
the positive-only price variant reach at most 69.76%
and 73.54%. Positive-only selection by marginal nodes
takes the whole budget on the complete training data.
Reconstructing the original fit reproduced weights,
programs and work. All grades agreed. The library
comparison checks the exact vocabulary against each
model, since it varies across arms.

The two timing orders with marginal choice at 50k
saved 11.3% and 6.8% solver CPU. Both used 11.07%
fewer VM executions. The full fresh comparison took
5.54% fewer attempts and 10.29% fewer VM executions,
saving 4.9% solver CPU. These measurements exclude
training. The reduction in work alone is encouraging.
The elapsed improvement so far is small. Among whole
solutions rewritten by behavior, the share failing
grading was 28.57% without fresh checks and 4.65%
with them. The definitions and proposed rewrites
change too.

Evidence in `launch/{library_fit.py,sem_fit.py,lfproof.py,learned-libraries-lf.sh,substitutions-lfs.sh}`,
`lf-*.npz`, `{lfv,lfs}{10,50}-proof.json`, and
`audit-{lfv,lfs}{10,50}.json`.

### Before rebuilding without each source group

Use the original multipass teacher rebuilt for
[the correction comparison](traced-learning-from-corrections.md#one-pass-corrections-on-excluded-sources-2026-12-25-pacific).
Share only its mining work and intermediate fits up
to and including the last harvest. Fit each final
learner from those traces. Include every stage in
the bill. Parallelize grading the changes within
the usual allocation. Check the single-fit driver
against the pilot on the original archive.

* Take full-size fresh selection with fresh labels as
  primary. Compare with the old active learner, and
  the same choice from the full archive by independent
  scores or by marginal gains without any substitutions.
  Include the original-panel version and hold selection
  or labels fixed separately. Compare all at the same
  attempt cap. Pay the price difference vs the active
  learner and the marginal syntax-only version at 50k
  and 10k using the original rule. Check the marginal
  version against active too.
* Use medians over rotated deployments after summing
  fold jobs, with training measured once per model and
  fold. Report a separate reuse calculation. For new
  dev work require a positive paired lower bound at
  the first point covering both whole-job clocks
  against active, with a gain at 4+ there. Require a
  benefit vs marginal syntax alone before crediting
  behavioral matching. Keep a weaker secondary result
  as training evidence only.

## Reproducing each fit separately, 2026-12-25 Pacific

Training one policy at a time from the saved search history
reproduced the pilot libraries, normalization, labels, priors
and fitted weights exactly. This includes the unchanged learner,
independent and marginal selection, and each full-size behavioral
variant. This permits sharing the search history in the next
comparison and charging each policy for its own fit.
See `launch/{training-scripts-parity.sh,library_online.py,lpcheck.py}`
and `lop-parity.json`.

## Extra matching costs more than extra search

**Keep the existing fit.** On excluded training sources,
asking whether two functions agree on fresh inputs made
little difference to solves at the same limit. Deploying
the new fit at 50k also took 1.11% more CPU and 0.96%
more elapsed time. There is no speedup here to amortize.

![Matching by behavior vs keeping the old fit or matching syntax](../reports/learning-value-20261221/behavioral-substitution.png)

| How to select functions and rewrite the training paths | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original multipass learner | 71.94% | 54.63% | 75.69% | 60.96% |
| Independent scores | 71.80% | 54.78% | 75.40% | 60.81% |
| Marginal gain using syntax | 72.04% | 53.37% | 75.30% | 59.27% |
| Match behavior on the shown panel | 71.75% | 53.37% | 75.21% | 59.55% |
| Fresh checks for selection only | 71.89% | 54.07% | 75.74% | 60.67% |
| Fresh checks for labels only | 72.09% | 53.51% | 75.60% | 59.83% |
| Fresh checks for both | 72.09% | 54.21% | 75.79% | 60.53% |

At 50k the primary contrast is +0.10 points [−0.68,
+0.88]. The fresh fit costs 8.66% more CPU and 14.54%
more elapsed time including practice. The original
learner reaches 76.38% overall and 62.36% at 4+ at
100k with 3.09% less CPU and 9.49% less elapsed time.
At the first limit covering both clocks, 400k, the
original reaches 77.25%. The fresh fit trails by 1.46
points [−2.39, −0.54]. Even projecting ten deployments
of the same size per fit gives −0.44 [−1.27, +0.39]
at the covering 75k. At 10k even the affordable 40k
comparison costs 3.07 points [−4.12, −2.04].

Compared with marginal selection by syntax, matching
behavior at 50k gives +0.49 points [−0.10, +1.11].
Against the covering 200k that becomes −1.27 [−2.06,
−0.49]. Marginal selection by syntax itself trails the
original by 1.07 points [−1.91, −0.24] when the latter
spends its savings at 100k. The earlier improvement in
the validity of substitutions is real in the archive.
This test finds no corresponding advantage on new
tasks. No dev run.

Each fit used the same history through the final
harvest and paid for all of it. Training measured once
per fold, median total deployment time over rotated
orders, paired 95% intervals by source. See
`launch/{library_online.py,foldpay.py,foldread.py,lov-held-out.sh}`,
`lov-held-out.log`, `lov*-sboth.npz`, `audit-lov*.json`,
`lov{10,50}.json` and `lov{10,50}-proof.json` in the
same evidence directory. 2026-12-26 Pacific.
