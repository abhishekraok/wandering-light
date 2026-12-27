# When does a correct answer really need a learned function?

## Before withdrawing one function at a time

A [group of larger inventions](traced-inventing-small-functions.md#a-learner-builds-an-integer-mean-and-uses-it-on-a-new-question)
helped on its own. The [dev replay](traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev)
also found gains on requests that needed more
than direct recall. But a program can call a
learned function that search could easily rebuild.
How often is calling one actually necessary at a
given budget? I expect most individual calls can
be replaced. Losing access should still cost more
for a used function than a comparable unused one.

* Start from the [public solver](traced-refining-examples.md#the-public-command-also-pays-for-125k)
  on all excluded training groups, repeated for
  every practice order. It learned from ungraded
  practice at 25k, then used 125k proposals on each
  new request. Freeze its knowledge, including the
  exact rounded price of every other action for
  that request. Keep the search budget, inverse
  rules, optimizer and ordering fixed. Confirm
  original program, attempts and grades by replay.
* For each distinct learned function in the chosen
  answer, remove **only that function** from the
  deployment menu and solve again. Compare with
  removal of an unused learned function with the
  same argument signature and nearest price, then
  closest primitive count, practice frequency and
  name. Exclude unmatched comparisons and report
  coverage. Also try 25% more attempts after each
  matched removal. This is a stress test of
  replaceability, with extra compute explicitly
  allowed. No changes to earlier learning or
  other operations that might contain the same
  subexpression.
* First measure correctness lost per distinct
  used function in an originally correct answer.
  Include missing and wrong replacements. Use a
  paired 95% bootstrap by generating program across
  all orders. Require positive lower bound for
  excess loss over matched deletion. Report both
  budgets and what happens on originally incorrect
  answers. Separately report the share of **all**
  requests originally solved for which removing at
  least one used invention individually loses the
  solve, including the contribution on longer
  requests. Stratify by whether the original answer
  used one invocation on original inputs only,
  or composed calls with other operations.
* Conditioning on the winner makes this a
  diagnostic. It cannot directly identify the
  global effect of removing a function before
  search, or how much a replacement learner
  could recover. If most calls prove replaceable,
  ask if practice alone can predict which ones
  to keep. No dev or test. Records under
  `checkpoints/learning-value-20261221/`, prefix
  `nei`. 2026-12-27 Pacific.

## Most used functions are replaceable, with a larger cost inside a composition

![Withdrawing one learned function at a time](../reports/learning-value-20261221/necessary-inventions.png)

Correct answers used a learned function in **38.50%**
of cases. Disabling a single one cost the solve for
**3.29% of originally correct answers**, or **2.48%
of all requests**. A request qualifies if at least
one of the individual removals loses its solution.
Of these cases, **86.27%** combined the call with
other operations. On 4+ requests the corresponding
share of all requests is 3.09% and composition
accounts for 95.45% of the losses. With 25% more
proposals the shares of all requests fall only to
2.34% overall and 2.90% on 4+.

As an example, a learner invented a function that
removes duplicates and sorts. It then took the
first five items of that result on a new request.
In the middle order, removing the function left
no answer, even after the larger search. In
the other orders, the solver wrote out the two
operations separately and still solved. Necessity
here depends on the search and the order of
learning.

| Delete one distinct function per answer, tested separately | Solve lost at 125k | At 156.25k |
|---|---:|---:|
| Used | **8.22%** | **7.62%** |
| Matched unused | 0.00% | 0.05% |
| Used as the only operation | 4.02% | 4.02% |
| Part of a composition | 9.71% | 8.90% |
| At the final step | 5.14% | 5.14% |
| Below the final step | 11.78% | 10.49% |

The table conditions on originally correct
answers and weights each distinct used function
in each answer once. The primary paired difference
is **+8.22 points [6.44, 10.14]** and after extra
search **+7.57 [5.86, 9.42]**. For the former,
6.67% returned a wrong replacement and 1.55%
ran out of answers. One difficulty is
preferring the right explanation when several
fit. Originally wrong answers became correct in
10.46% versus 0.00% of the corresponding deletions,
10.87% versus 0.20% with extra work. Neither
percentage estimates a policy for knowing when
to delete a call.

All original replays on the affected cohort
matched. Matching covered 100% by signature.
47.23% had the same price and 72.91% the same
length in primitives. Within the exact-price
subset, the excess loss at 125k was +9.85 points
[7.24, 12.68]. This intervention freezes other
prices, including the contribution of the removed
definition to normalization. No claim about
retraining without access to the definition.

See `launch/nei.py`, `launch/neieffects.py`,
`launch/plot-necessary-inventions.py`,
`nei-fold0.json`, `nei-fold1.json`, `nei-fold2.json`,
`nei-effects.json`, `where-inventions-matter.log` and
`nei-analyze.log`. 2026-12-27 Pacific.

### Can practice predict which functions will matter later?

If downstream computations are where a call is
least replaceable, favor the ones that practice
used inside other computations. Contrast with
[retention by recent use](traced-retiring-functions.md#before-measuring-later-demand-2026-12-26-pacific)
and with the original compression score.

* Reconstruct each ungraded submission using only
  its own active menu. Expand old local references
  before looking for each final pattern, including
  its exact argument sharing. Count at most once
  per question. Record whether it occurs inside
  some larger expression and the distinct parent
  operations and argument positions where this
  happened. Use no grades, assessment inputs or
  knowledge of later deletions in building rankings.
* On each final library rank by number of different
  parent contexts, or number of internal uses.
  Break ties by the other quantity then original
  rank. Compare with original rank, total usage,
  size alone, presence in a recent submission and
  expected random retention. Compare the first
  25% and 50%. The primary measure is the share
  of used-function deletions costing a solution
  that a half-size library would cover. Check all
  used functions, wrong answers repaired by deletion
  and 25% more attempts separately. Report by
  practice order. This ranking study uses the
  interventions already measured, with no claim of
  gains from deploying a smaller library.
* Require a five point improvement over the
  original rank at half size with a positive
  paired lower 95% bound grouped by generating
  program and positive differences in each order
  to try the new ranking in search. Otherwise keep
  the existing compression rule. Prefix `nep`.
  Training only, 2026-12-27 Pacific.

## Predicting the loss from practice alone

| Ranking at half size | Uses covered | Losses covered | With 25% extra proposals | Repairs covered |
|---|---:|---:|---:|---:|
| Random expectation | 50.00% | 50.00% | 50.00% | 50.00% |
| Original compression | 72.07% | 73.78% | 73.03% | 61.54% |
| Different parent contexts | 72.75% | 76.83% | 76.32% | 59.62% |
| Internal occurrences | 72.91% | 76.22% | 75.66% | 61.54% |
| Total occurrences | 75.48% | 76.22% | 75.66% | 55.77% |
| Longer definitions first | 51.85% | 59.76% | 62.50% | 76.92% |
| Called in last block | 77.53% | 77.44% | 78.95% | 75.00% |

Losses and repairs refer to originally correct
and incorrect answers respectively that changed
grade when that function was removed. Each use
counts once per function in a submitted answer.
At half size, counting different parent contexts
improves coverage of losses by 3.05 points
[−6.32, 12.79] over the original rank. The
differences by order are +1.75, −3.64 and +11.54.
Counting internal uses gives +2.44 [−6.82, 11.92].

At quarter size, the original rank covers 57.32%
of losses, versus 53.66% by parent contexts,
55.49% by internal uses and 57.93% by recent
calls. A pattern can appear in a submission
without an explicit call after expanding the
whole expression. Only the last row requires
explicit use. Keep the original ranking. No
simultaneous removal or smaller deployment was
tested. See `launch/nep.py`, `nep-ranks.json`,
`nep-effects.json` and `nep-score.log`.
2026-12-27 Pacific.

### Can solving one problem require two independently useful inventions?

Hiding a name can [leave a useful answer](traced-learning-from-callers.md#the-public-repair-solver-saves-both-time-and-errors).
A stronger test of composition asks whether a
learner ever needs **both** of two functions where
practice provided no example of their joint use.

* Reuse the original single-deletion interventions
  on held-out training. Count each request in each
  practice order once. Among correct submissions using
  two or more distinct inventions, identify those
  that fail when either one of a pair is removed
  separately. Require success if its matched unused
  function is removed instead. Repeat at the larger
  cap. These events depend on search and its budget.
  An alternative policy could solve without either.
* Expand every submitted practice solution to the
  base vocabulary. Credit every matching occurrence
  of a typed pattern, even if it was never called
  by name. Check that every invention has support.
  A pair is new across sources when no originating
  program supplied both patterns, even in different
  solutions. Also pool all orders on the same side
  of the split for a stricter test.
* Report the share of all requests and of correct
  multiple-invention answers, with intervals by
  generating source. Expect such a pair in at least
  one ordinary answer, but less than 1% of all
  requests. If so, inspect a surviving example
  with extra search. Otherwise distinguish rare
  co-use from frequent substitution. No training,
  timing, dev or locked test. Prefix `nej`.
  2026-12-27 Pacific.

## A solution needed two functions learned from different sources

![The two calls together lead to a different answer on fresh input](../reports/learning-value-20261221/two-separate-skills.png)

**Yes, occasionally.** A new request needed the
remainder when the sum of a list is divided by
one less than its length. One learned function
computed `length(xs) − 1`, another `sum(xs) mod n`.
No training source provided both patterns in any
submitted practice solutions, even pooling the
three orders.

Removing either function separately changed the
first answer to `length(xs) − 3`. Both explanations
fit every visible example. They agree on
`[1, 2, 3, 4]` but the latter returns 1 instead of
0 on a new list of the same length whose sum is
divisible by three. The same wrong solution also
arrived first with 25% extra proposals. Both
matched removals preserved the original actions.
See `kodcode-Taco_34787_C@7`, first order,
`kmp02-split.json` and `nei-fold2.json`.

| Requirement on a correct answer using multiple inventions | 125k | 25% more after removal |
|---|---:|---:|
| Removing either member of a pair separately loses the solve | 5.47% [2.21%, 9.45%] | 3.98% [1.06%, 7.65%] |
| Also learned from disjoint sources in that order | 3.98% [1.32%, 7.32%] | 2.99% [0.55%, 6.02%] |
| Still disjoint when pooling every order | **3.48% [0.99%, 6.70%]** | **2.49% [0.46%, 5.36%]** |

Only 4.33% of correct answers used multiple
distinct learned calls. Within these, 40.80%
combined patterns from disjoint sources under
the pooled definition. Needing both was much
rarer. The strictest row covers **0.11% [0.03%,
0.22%] of all requests**, or 0.08% [0.02%, 0.18%]
with extra search. All orders contribute. For
the single-order definition the corresponding
rates are 0.13% and 0.10%.

Each answer counts once, even with multiple
qualifying pairs. Both matched deletions must
preserve success. Intervals resample source
programs with all orders together. The patterns
use the learner's typed operations after expanding
earlier inventions. Other programs could express
the same functions. This is evidence that search
can combine separately acquired skills. Conditioning
on original success leaves open how often such
combinations cause mistakes. See `launch/nej.py`,
`nej-evidence.log`, `nej-pairs.json` and
`launch/plot-two-separate-skills.py`.
2026-12-27 Pacific.

### Do useful combinations outweigh the mistakes?

Include initially wrong answers. Keep the full
solver fixed and select every submission using
a pair with disjoint sources even after pooling
orders. Count each distinct member of these pairs
once in the answer. Compare success after removing
that member versus its matched unused function,
averaging first within each answer. Reuse the
archived interventions, including the extra-search
condition. Report coverage, error and missing answer
rates, and how often deleting either part of a pair
separately repairs an initially wrong submission
while both matched removals leave it wrong.

Predict positive average benefit to the used
functions, but substantial uncertainty after
grouping by source. If the 125k effect has a
positive lower 95% bound, test both deletions at
once. Otherwise limit the claim to individual
examples and report the uncertainty. This is
conditional on the choice made by the original
solver. It does not measure a rule for deleting
functions before search. Training only. Prefix
`nek`. 2026-12-27 Pacific.

## The same new combinations can also cause errors

**Keep the example. The average benefit is
uncertain.** In 2.11% [1.61%, 2.65%] of all
requests the first submission combined patterns
with disjoint sources even after pooling every
practice order. On these answers removing a
participating call instead of a matched unused
one lowered solve rate by 4.87 points [−1.04,
11.51]. The corresponding effect over all
requests, counting zero outside this selection,
was 0.10 points [−0.02, 0.25].

| Removal in selected answers | Solved | Wrong | No answer |
|---|---:|---:|---:|
| Matched unused, 125k | 63.08% | 36.92% | 0.00% |
| Used, 125k | 58.21% | 35.77% | 6.03% |
| Matched unused, 25% more | 63.08% | 36.92% | 0.00% |
| Used, 25% more | 59.74% | 36.15% | 4.10% |

The loss with more search was 3.33 points [−2.57,
9.62]. Among initially **wrong** submissions in
this group, 6.25% became correct when either part
of some pair was removed separately, with both
matched controls staying wrong. With extra search
this rose to 8.33%. There is no simultaneous-removal
test. See `launch/nek.py`, `nek-check.log` and
`nek-effects.json`. 2026-12-27 Pacific.

### Does learning shorten the search even when both solvers find the same computation?

Most used inventions proved replaceable at 125k.
They might still reduce the work it takes to
rediscover an answer. Compare descriptions and
computation separately.

* Reuse the 125k single-removal records on
  held-out training sources. Keep other prices
  fixed. Compare **keeping** a used function
  (deleting the matched unused one) to deleting
  it. Start with originally correct submissions.
  Keep cases where both interventions solve.
  The primary subset must also reproduce the same
  expanded expression in both interventions and
  the original, after inlining every learned
  function. Compare base actions and input indices
  exactly. Check how often the result is a shorter
  description before inlining, counting copies.
* Sum proposal counts and VM executions on each
  side. Report the percentage saved by keeping the
  learned function and paired intervals from
  resampling generating programs across practice
  orders. Predict at least 20% fewer proposals
  and executions on the identical expressions,
  with both lower bounds positive. Also report
  per-case direction, and repeat on exact price
  matches, with direct answers excluded and where
  a different expression solved instead. Check
  the effect of weighting each request equally
  when it invokes multiple distinct functions.
* A use is selected after observing the original
  answer. Compare a call to another way to find
  that answer. This cannot estimate the savings
  from deploying an entire library. Do not equate
  calls with time. If the savings appear to be
  substantial, look for the same pattern in the
  unselected comparison with prices alone. No
  new search, dev or test. Prefix `nel`.
  2026-12-27 Pacific.

## A replaceable call can still avoid substantial work

**Keeping the used invention saved 38.44% of proposals
and 39.31% of executions** when both removal tests and
the original solution produced exactly the same base
actions on the same inputs. Both tests solved on 91.78%
of originally correct cases, and 67.72% of these met
the identity test. This comparison selects on observed
use. It measures a local benefit of a call.

| Both solve at 125k | Proposals saved | Executions saved | Actions saved before expansion |
|---|---:|---:|---:|
| Same computation | 38.44% [31.48%, 46.02%] | 39.31% [32.13%, 46.85%] | 21.84% [20.48%, 23.22%] |
| Same, exact price match | 33.71% | 33.09% | 23.33% |
| Same, excluding direct answers | 38.14% | 38.81% | 16.49% |
| Same, 4+ | 35.52% | 37.31% | 19.62% |
| Same, forward search | 63.62% | 61.90% | 22.85% |
| Same, equal weight per request and order | 39.24% | 40.43% | 22.33% |
| Computation changed | 26.21% | 24.09% | 13.30% |
| All where both solve | 31.73% | 30.95% | 18.83% |

Among identical computations the matched removal
preserved the used call throughout. Proposals fell
in 95.56% of cases and rose in 2.10%. Executions fell
in 96.61% and rose in 3.15%. Descriptions got shorter
in 85.65%. Exact price matches covered 38.79%.
Savings held across practice orders. Intervals
resample the generating program. See `launch/nel.py`,
`nel-effort.log` and `nel-report.json`. 2026-12-27 Pacific.

### Do the savings survive paying for the rest of the vocabulary?

Compare the existing 25k request-only learners on
held-out training sources at 100k deployment. Use
the same original scheduler for both. Each learner
sets its own prices. One can also invent functions.
Include the entire stream, regardless of call use,
and do the exact expanded computation comparison
again among pairs that both solve.

* Predict fewer proposals and executions on the
  identical solutions with positive lower bounds
  after resampling generating programs. Report
  savings separately when a call appears and when
  one does not. Count copies in description length.
* Report the same work measures over the **entire**
  stream, including failures. Split the total work
  difference into identical solutions with or
  without calls, different solutions, unilateral
  solves, and neither solves. Expect most savings
  from the identical computations with calls to be
  offset by the cost of searching the larger menu
  elsewhere. Compare search CPU as a diagnostic.
  Whole-job cost and solves remain in the
  [practice comparison](traced-practice-horizon.md).
* No new search, dev or test. Use audited
  `arr` deployments. Prefix `nem`. 2026-12-27 Pacific.
