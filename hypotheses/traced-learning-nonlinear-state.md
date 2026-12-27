# Can a program learn what to remember without assuming linear updates?

## Before learning how to keep a prediction current

If two histories have the same answer and react
differently to the same item, remembering the
answer alone cannot suffice. A witness to the
problem is also a proposal for a useful question
about the history. For example, to remember whether
an old value will matter after appending zero,
compute what the procedure **would** answer after
zero. Learn how that prediction changes with every
new item. The second update can be as hard as
the first.

This combines [distinguishing continuations](https://www.sciencedirect.com/science/article/pii/0890540187900526),
[nonlinear predictive state](https://papers.neurips.cc/paper_files/paper/2003/hash/72e6d3238361fe70f22fb0ac624a7072-Abstract.html)
and [synthesis of online algorithms](https://arxiv.org/abs/2404.04743).
The [linear approach](traced-learning-predictive-state.md)
can require many coordinates to express a simple
nonlinear rule. The [earlier symbolic learner](traced-learning-updates.md)
could express nonlinear updates but needed help
from other tasks when its memory was insufficient.
Can we combine the advantages?

* Use every varying integer procedure on integer
  lists from the earlier ungraded learner. Same
  inventory and practice as the
  [service comparison](traced-learning-predictive-state.md#the-cost-of-answering-at-every-step).
  Treat each program as a black box. Include all
  procedures in the denominator, even if discovery
  or execution fails on some inputs.
* Use the short practice streams with items in −6
  to 6. For each nonempty prefix and possible
  suffix store the observed answer to their
  concatenation. Try the empty suffix, singletons
  and the short random suffixes used in the linear
  study. Start with the empty suffix only. For a
  given item, count pairs of prefixes with identical
  current predictions and different next predictions.
  Choose the suffix separating most such pairs.
  Prefer earlier suffixes on ties. Repeat if
  necessary, with at most two additional predictions.
  Every added prediction has to be maintained too.
* Learn an update program per coordinate. Inputs
  are current predictions, new item and predictions
  starting with that item alone. The last inputs
  and initialization use only a table of singleton
  states on the alphabet from −50 to 50.
  Use the ordinary equal-price pupil with 25k
  attempts per update and no cross-lesson advice.
  Reject contradictions before synthesis. Keep
  the first fit passing all training transitions.
* Compare storing the answer alone, choosing a
  random available suffix when needed (three seeds),
  and choosing the first available, under the same
  limit. Check how often the state makes an update
  deterministic, the programs actually learned, and
  independent free rollout with no teacher calls.
  Use the same wider selection check as the prior
  service experiment, then freeze before scoring
  new streams with ordinary, constant and alternating
  items. Check every prefix. Compare to restarting
  the earlier frozen linear and singleton machines.
  In a combined solver prefer earlier validated
  machines and use new ones only on the remainder.
* Predict more coverage by learning nonlinear
  transitions than by using only the current answer,
  but less than by linear updates alone. Require
  three additional points above the union of both
  previous methods with at least 98% confirmation
  on newly accepted procedures to test service
  costs. Require beating random and first available
  on fresh recovery to credit suffix selection.
  Also report the contribution of extra state
  separately from having the raw symbol as input.
  Training only, no dev or locked test. Prefix
  `wns` in `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.

## Contradictions suggest useful experiments, but the linear solver already covers the wins

Choosing the continuation that separates the most
conflicting histories raises the share with a
deterministic training update from 48.39% to **76.61%**.
Solving for that update is harder. The improvement
after all checks is **3.23 points**. No additional
procedure passes that neither prior learner covered.

| State | Deterministic on practice | Program found | Passes wider selection | Fresh ordinary | Also repeated and alternating |
|---|---:|---:|---:|---:|---:|
| Answer only | 48.39% | 41.13% | 40.32% | 40.32% | 39.52% |
| First available | 62.90% | 45.16% | 44.35% | 44.35% | 41.94% |
| Random, mean | 63.71% | 44.35% | 43.55% | 43.55% | 41.13% |
| Separate conflicts | 76.61% | 45.97% | 45.16% | 45.16% | 42.74% |
| Prior singleton | | | 42.74% | 42.74% | 41.94% |
| Prior linear | | | 53.23% | 53.23% | 47.58% |

The first four all see the raw item and the answer
on that item alone. The extra predictions add
3.23 points on top of both. Separating conflicts
beats random by 1.61 points and the first available
by 0.81. With the prior linear predictions first
and singleton updates second, the total passing all
fresh checks stays at 55.65% even after adding the
new transitions. No service test. The stricter
check includes streams twice as long as in the
earlier timing comparison.

The first run stopped before learning because the
public teaching interface only installs unary or binary
functions. Used the same single-lesson search with
the larger input tuple, without installing the result.
No change to the public interface. See
`launch/wns-original.py`, `wns-learn.log`,
`launch/wns.py`, `launch/wnscheck.py`,
`wns-frozen.json`, `wns-report.json` and
`distinguishing-histories-retry.log`.
2026-12-27 Pacific.

### Before explaining the transfer and the failures

On the same frozen streams distinguish disagreements
on defined inputs, missing teacher answers, missing
student answers and extra student answers. Recheck
mismatches in the independent interpreter and inspect
whether the failure occurs within the first 16 steps.
Do not relax the original recovery criterion.
Two accepted programs suggest a product of recent
inputs and a rounding of the length. Check the
interpretation of the learned coordinates on fresh
prefixes, plus short concrete illustrations.
This is a post hoc explanation only. Prefix `wnt`,
2026-12-27 Pacific.

## What the predictions remember

![A learned recent item and a learned three-step cycle](../reports/learning-value-20261221/what-to-remember.png)

The histories `[2, 6]` and `[3, 4]` both return
12. After appending 5 they return 30 and 20.
The solver asked what would happen after appending
**1**. That answer is exactly the most recent item.
It learned to multiply this remembered item by
the new item, then remember the new item. For a
singleton the original answer is the item itself.

A second procedure returns length rounded down
to a multiple of three. Predicting answers after
`[0]` and `[3, 5]` gives the next two phases.
A step rotates the three predictions, adding
three to the oldest on its way to the end. Both
interpretations match **100%** of measured
coordinates on the fresh prefixes, including their
probe extensions. The identities describe the
observed behavior. Equivalence off this support is
open.

All failures after acceptance were **extra
answers**. On every fresh prefix where the original
answered, the student agreed. The earliest missing
teacher answer was at step 23. Some originals ran
out of fuel at step 23 or 24. Another encountered
an empty list at 32. The separate interpreter
reproduced the missing outputs and replayed the
symbolic updates on the affected streams. Linear
predictions use the frozen arithmetic directly.
The strict scores above stand. The [length-16
service study](traced-learning-predictive-state.md#the-cost-of-answering-at-every-step)
does not establish agreement for a longer service.

See `launch/wnt.py`, `wnt-diagnosis.json`,
`wnt-failure.log` and `launch/plot-what-to-remember.py`.
2026-12-27 Pacific.
