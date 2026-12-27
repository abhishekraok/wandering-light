# Can independent learners combine their skills without replay?

## Before merging two separately trained solvers, 2026-12-26 Pacific

Suppose one learner mostly encounters requests to
produce lists and another sees only other outputs.
Each has a policy for search and a language of its
own inventions. Can they exchange what they learned
without repeating a search or exchanging tasks,
solutions or traces? This would allow a learner to
benefit from another's practice even when they
cannot coordinate their updates.

[Learning the subjects in sequence](traced-remembering-skills.md#practising-the-other-subject-helps-on-return)
can improve performance on the first subject, and
the order matters. **Separate learners skip that
interaction during practice.** They solve different
questions with different programs, even if their
final memories can be combined exactly.

### Rule

* Start with the independently trained A and B states
  from the linked study, before either saw the other
  subject. Each uses the same primitive actions and
  request features, learns from first submissions at
  25k without grades and exports the same bounded
  statistics. Only these states enter the merge.
* Add action counts, request second moments and
  request sums by action. Fit once with the pooled
  normalization and regularization. Compare
  [Fed3R](https://fed-3r.github.io/), which combines
  statistics for least squares. Here each learner
  partly defined its own action vocabulary.
* Match invented functions by the expanded expression
  and argument types. The name of a local call is
  meaningless to the other learner. Add the votes,
  counts and sums by expression. For a table of
  capacity K, subtract the (K+1)th largest vote
  when necessary and drop nonpositive entries,
  following the [Misra–Gries summary merge](https://dimacs.rutgers.edu/~graham/ssbd/ssbd3.pdf#page=8).
  Surviving entries keep their observed counts and
  feature sums. Neither evicted observations nor
  context sums are recoverable from a vote bound.
  Select and price functions once in the combined
  language.
* Also try sharing just each local learner's exported
  finalists with their statistics, or only the
  primitives. Measure the fraction of the joint
  vocabulary that neither side had exported. Verify
  invariance to exchanging the states and exact
  addition of primitive statistics. Check the memory
  in numerical arrays, distinguishing it from the
  size of an encoded message. This is a data access
  restriction, with no privacy guarantee.

### Test

Use the same three folds and practice orders. Freeze
at 100k on unseen groups. Compare first with a
single interleaved learner, then with A and B in each
order. Also compare with always using the specialist
of the requested subject. This last choice uses
all shown variants to assign the subject and is a
diagnostic only. Measure solve, wrong and 4+ on each
subject and overall. Pair by generating source across
orders. Independently regrade and check archived
interleaved solutions and work.

Count the paid preparation, both practice jobs, the
merge in a fresh process and one deployment. Sum
CPU and elapsed, giving **no** assumed benefit for
parallel training. Share input preparation and rule
discovery once and include the subject split once.
Reuse practice receipts. Retime the interleaved
deployment in the same rotation. For the full
merge use the first interleaved deployment at
100k, 105k, 110k, 125k, 150k, 200k or 300k covering
both median whole-job clocks. Report any exceptions
by order.

Predict a pooled score within half a point of
interleaving, with a positive effect over routing
and most of the benefit coming from sharing the
primitive statistics. For practical consolidation
require a paired 95% lower bound above −0.50 points
against interleaving at covered cost, neither
subject nor 4+ losing a point, and the price of the
merge alone below 10% of joint practice on both
clocks. Check for a cheaper exchange if sharing
only finalists loses less than a quarter point to
full and cuts numerical state by at least 25%.
If the full merge fails, localize the loss between
the choice of practice trajectories and the
approximation in merging, before changing the rule.
Evidence under `checkpoints/learning-value-20261221/`
with prefix `bm`. No dev or test.

## Pooling knowledge helps existing specialists

![Combining independently acquired functions and prices](../reports/learning-value-20261221/sharing-memory.png)

**An opportunity for learners that have already trained
apart.** Combined memory scored 74.90%. Using each
specialist on its own subject scored 73.52%, a gain
from pooling of 1.38 points [0.74, 2.04]. On 4+
the change was +1.92. Wrong answers fell from
18.93% to 18.09%. The gains were 1.61, 1.75 and
0.78 points by order. This routing comparison uses
the matching specialist's results after scoring. It
still needs a live cost test.

**Prefer interleaving when the learners can train
together from the start.** That solver was cheaper
and slightly ahead at the same search limit. A
larger budget for the cheaper method puts the
predeclared half-point target out of reach here.

| Reference for the full merge at 100k | Solve | Full minus reference, points | 4+ change | Wrong change |
|---|---:|---:|---:|---:|
| Own specialist | 73.52% | +1.38 [0.74, 2.04] | +1.92 | −0.84 |
| Pooled primitive statistics, no functions | 73.47% | +1.43 [0.70, 2.17] | +1.69 | −1.38 |
| A then B | 74.88% | +0.02 [−0.53, 0.56] | −0.70 | −0.08 |
| B then A | 73.94% | +0.96 [0.29, 1.64] | +1.36 | −0.41 |
| Interleaved 100k | 75.13% | −0.23 [−0.84, 0.38] | −0.94 | +0.44 |
| Interleaved 200k | 76.02% | −1.12 [−1.78, −0.49] | −2.43 | +0.11 |

* On lists (A) pooling gained 0.74 points [−0.22,
  1.70] over the local specialist. On other outputs
  (B) it gained 1.89 [1.03, 2.78]. Combining only
  primitive statistics removes the specialists'
  functions as well. This cannot isolate the effect
  of sharing their code.
* The merge itself added 0.65% CPU and 3.59% elapsed
  to separate practice. Including both independent
  training runs and a 100k deployment, totals were
  5.88% and 13.12% above one interleaved learner.
  At 125k the joint learner still took 1.17% less
  CPU and 9.25% less elapsed, scoring 75.45%.
  At 150k it scored 75.68%, using 3.43% more CPU
  but 5.28% less elapsed. The first control covering
  both medians was 200k. It used 15.09% more CPU
  and 4.12% more elapsed. In order 1 the merger
  took 0.47% more elapsed than that control. Report
  the grid because the covering control has slack.
* Of the joint functions 3.47% were absent from
  **both** local menus. Only 2.55% were present in
  both. Exchanging only the local finalists' evidence
  would save 63.27% of the numerical state, before
  encoding. It scored 74.75%, −0.15 [−0.39, 0.11]
  overall versus full. On B the change was −0.44
  [−0.80, −0.11]. An exact smaller exchange is
  worth testing.

### Where did information go?

**The combined statistics reproduced the unlimited
replay policy here.** Each separate table retained
all proposals. Merging removed only singletons, which
can never pay for their own definition under this
selection rule. After the experiment, expanded the
two sets of actual ungraded submissions and replayed
them in the mixed order with room for every candidate.
All definitions matched, with maximum absolute array
difference below 1.4 × 10⁻¹². Every rounded price
on the excluded requests agreed. A bounded replay
in the same order shared 98.61% of the final calls.

Thus a richer merge cannot recover what the solvers
would have discovered by collaborating earlier.
Practice generated different trajectories. In addition,
the bounded joint learner may have evicted evidence.
The replay checks concern this workload. In general a
summary can lose information.

The merger only loaded the two states. Verified
primitive sums, reversing the inputs, control parity
and independent grades. See `launch/merge_skills.py`,
`launch/bmgrid.py`, `bm-results.json`, `bm-rungs.json`,
`launch/bmreplay.py`, `bm-replay.json`,
`launch/bmround.py`, `bm-round.json` and
`launch/plot-sharing-memory.py`. 2026-12-26 Pacific.

## Before exchanging just enough evidence

Only selected functions need fitted prices. Their
selection depends on how often the candidate occurred,
never on its vector of observed requests. Can learners
use that difference to share a model exactly?

* Compare full records, each specialist's finalists and
  two rounds of messages. First send primitive
  statistics and the keys, votes and counts of all
  local candidates. Pool and choose as before. Ask
  each specialist for the feature sums of just the
  joint winners it has seen. Include the requests
  for these sums and every reply in the bill.
* Use the same compact UTF-8 metadata and binary
  numerical arrays for every message. Measure total
  bytes both without compression and with zlib
  level 6 on each packet. Reconstruct the models from
  the messages only. Check all definitions, names and
  arrays against the original deployments before
  reusing any score.
* Predict at least 25% savings both ways against the
  one-round full messages and exact deployment parity.
  Report even a loss on compressed traffic. No
  assumption about latency or transport, no new
  solve test. Prefix `bx`, 2026-12-26 Pacific.

## Before routing to specialists in a live search

Independent practice is already complete. Should
a service keep a separate solver for each subject,
or combine what they have learned first?

* Train exactly as before by reusing the charged
  independent runs. On each deployment load both
  local policies once in one process. For each
  request ID route by the same observable criterion
  as in training. The outputs of the shown variants
  are available together. No grades or generating
  solutions may determine that choice. Check the
  100k result against actual specialist decisions,
  work and calls. Retime the full merged policy at
  100k too and charge the merge only to it.
* For attribution, swap the rounded prices of
  primitives and the menu of functions with its
  own prices separately. Each donor computes its
  prices with its original normalization. Compare
  both orders and average, as in the [previous
  intervention](traced-remembering-skills.md#a-new-subject-helps-through-both-prices-and-functions).
  In another control keep the merged prices fixed
  but allow only functions whose definitions were
  available in that subject's original policy. The
  three controls measure decisions at equal limits.
  Timing them does not establish an efficiency gain.
* Starting at 100k give the local specialists 105k,
  110k, 125k, 150k, 200k or 300k as needed to
  cover both median total CPU and elapsed. Include
  shared preparation, both practice jobs and one
  deployment. Inspect every order. Report rates,
  wrong submissions and 4+, independently regrade,
  and pair by source with orders together.
* Predict the joint solver beats routing at covering
  cost by at least half a point, with a positive
  paired lower bound, better 4+ and fewer mistakes.
  Require all four for a recommendation to already
  trained partners. Predict some of the benefit
  comes from sharing code. Require half a point and
  a positive lower bound against the restriction to
  familiar functions for that claim. This is a
  follow-up on the same practice histories and
  requests. No dev or test. Prefix `br`,
  2026-12-26 Pacific.

## Send counts first and request details for the winners

![Relative cost of exchanging memories](../reports/learning-value-20261221/smaller-exchange.png)

**Two rounds saved 27.75% of compressed traffic with
exactly the same model as sending everything.** The
specialists send all primitive statistics once, and
candidate definitions, votes and counts. These are
enough to select the combined language. Only then
does the coordinator request context sums from both
learners for each chosen definition.

| Message protocol | Uncompressed savings | Compressed savings | Excluded-source solve |
|---|---:|---:|---:|
| Send every record | reference | reference | 74.90% |
| Send only locally selected records | 63.59% | 28.33% | 74.75% |
| Select jointly, then request evidence | 62.67% | 27.75% | 74.90% |

Two rounds saved 28.86%, 27.63% and 26.74% compressed
in the individual folds. They cost just 0.80% more
compressed traffic than sending only the local
finalists. The fitted arrays were byte-identical
to each protocol's original model. Function names,
order and definitions matched. Scores above reuse
those deployments.

The measurement includes each request and reply,
with the same serialization and zlib level per
packet. Extra network round trips could dominate
on a high-latency link. This experiment says
nothing about speed or privacy. See `launch/short_exchange.py`,
`bx-results.json` and `launch/plot-smaller-exchange.py`.
2026-12-26 Pacific.

## Sharing beats live routing at covered cost

![Combining memories and routing by output type](../reports/learning-value-20261221/sharing-or-routing.png)

**When the partners have already learned separately,
combine their statistics.** With practice, merging
and deployment all included, the shared solver
improves by 1.33 points [0.69, 1.99] and reduces
mistakes by 0.93 points [0.31, 1.54]. The alternative
routes to each specialist in one process and gets
10% more search. From scratch, [mixed practice](#pooling-knowledge-helps-existing-specialists)
is still cheaper.

| Requests | Route at 110k | Share at 100k | Change in points |
|---|---:|---:|---:|
| Overall | 73.57% | 74.90% | +1.33 [0.69, 1.99] |
| 4+ steps | 57.35% | 59.18% | +1.83 [0.57, 3.11] |
| Any list output in ID (A) | 73.11% | 73.77% | +0.66 [−0.29, 1.62] |
| Others (B) | 73.93% | 75.79% | +1.86 [1.00, 2.75] |

* Wrong submissions fell from 19.01% to 18.09%.
  Solve gains by order were 1.61, 1.66 and 0.73
  points. Sharing used 3.02% less CPU and 0.33%
  less elapsed. All orders covered both, with only
  0.01% elapsed margin in the closest. At 105k,
  routing still used less elapsed time and scored
  73.55%. The choice is insensitive to that boundary.
* At equal limits routing scored 73.52%. Swapping
  in the joint prices for primitive operations alone
  gave 74.36%. Swapping only the functions and
  their prices gave 74.07%. Averaging over which
  component changed first attributes **0.84 points
  [0.35, 1.33] to primitive prices and 0.54
  [0.11, 0.99] to the function menu and its prices**.
  Interaction was −0.02 [−0.39, 0.36].
* Keep merged prices and allow only familiar
  functions, and the score is still 74.69%. The
  full language gains just 0.21 [−0.11, 0.54].
  On B the difference is +0.58 [0.14, 1.05],
  on A −0.26 [−0.76, 0.22]. The evidence supports
  merging what learners know about **using** code.
  It does not establish a general gain from giving
  them access to unfamiliar definitions. The
  familiar control used the pooled fit, including
  evidence from later masked functions.

Checked live against recorded specialist and pooled
decisions at the same limit. Replayed call prices,
subject assignments and grades. These are follow-ups
on the same training folds. See `launch/route_live.py`,
`launch/brgrid.py`, `route-after-practice.log`,
`br-results.json` and `launch/plot-sharing-or-routing.py`.
2026-12-26 Pacific.

## Reproducing the merged policies from saved states

The [merge command](../experiments/traced_fragments/merge.py)
in the [guide](../docs/GUIDE.md#resume-the-traced-learning-experiments)
reproduced every full model used here. The numerical
arrays matched byte for byte, as did their types and
shapes. Checked the serialized functions, ordering,
vocabulary, state sizes, stream lengths and training
digests. All agree. The command writes a frozen
policy and records both histories. The measurements
above charge the original research merger. The
command itself was checked for parity only.

See `launch/public_merge.py`, `bpub-check.log` and
`bpub-verified.json`. 2026-12-26 Pacific.

## Before sharing without a common library

Can two partners help each other if they can only
agree on names for the primitive operations? The
[price swap](#sharing-beats-live-routing-at-covered-cost)
used a global policy fitted with **both** sets of
function definitions. Even a familiar-only policy
required transferring details of those functions.

* Use the same independent ungraded learners and
  live routing. Keep every specialist's functions
  and its estimates for them. A partner sends only
  how often each primitive occurred in the programs
  it used to learn. Pool the counts, adding one
  pseudocount per operation once. Redistribute the
  receiver's original primitive probability mass
  according to that distribution. Keep its original
  request-dependent coefficients. Both partners
  keep the original intercepts for learned calls.
  Normalize all scores together as usual.
* For the second transfer give partners the same
  feature map. Also exchange primitive cross sums
  and the common second moments. Pool these before
  fitting the primitive slopes. Keep the same pooled
  primitive prior, same local call scores and the
  same total primitive mass as above before adding
  the feature terms. Transform the two linear models
  to a common coordinate system. Check the combined
  scores on every request against separate predictors.
  Exchange neither definitions nor evidence about
  invented functions. Measure traffic using the
  [earlier encoding](#send-counts-first-and-request-details-for-the-winners)
  with a direct packet in each direction.
* At 100k check against routing and the complete
  merger. For costs include the recorded preparation
  and both practice runs, preparing and consuming
  the messages and deploying once with routing.
  Count CPU and elapsed, excluding network latency.
  Use fresh processes for the new work. Compare to
  recorded routing at 100k, 105k and 110k. If none
  cover both medians, continue at 125k, 150k, 200k
  or 300k. As before check all orders, replay prices
  and independently grade. Use paired intervals by
  generating program.
* Predict the question features matter beyond counts.
  For useful transfer require half a point overall,
  a positive paired lower bound and improved 4+ at
  covering cost. For counts to replace the richer
  protocol, require losing at most half a point
  overall against it and improving on each side
  against routing. Report wrong submissions and any
  remaining gap to sharing everything. This tests
  what constitutes useful knowledge, with no claim
  to privacy. Training only. Prefix `bs`.
  2026-12-26 Pacific.

## Context crosses between learners that keep their own functions

![Operation counts with and without request context](../reports/learning-value-20261221/knowledge-in-context.png)

**Share when operations helped.** Sending counts
alone was cheap and gave essentially the original
behavior in aggregate. Sending the additional
statistics of the requests that elicited those
operations helped even when each partner kept
its own library. Neither case transferred a
function definition.

| What partners exchange | Search | Solve | 4+ | Wrong | CPU s | Elapsed s | Compressed savings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nothing, route | 125k | 73.66% | 57.49% | 19.11% | 199.71 | 33.51 | — |
| Primitive counts | 100k | 73.52% | 57.49% | 18.57% | 186.23 | 32.38 | 99.71% |
| Counts and request moments | 100k | 74.44% | 58.66% | 18.41% | 191.07 | 33.20 | 34.84% |
| Share everything, combine | 100k | 74.90% | 59.18% | 18.09% | 185.52 | 32.14 | reference |

* With context, sharing improved on the covering
  control by **0.78 points [0.22, 1.34]** and on
  4+ by 1.17 [0.14, 2.24]. Wrong answers fell
  0.70 points [0.16, 1.24]. The solve gains were
  0.63, 1.17 and 0.54 across orders. CPU fell
  4.32% and elapsed 0.93% at the medians. In
  one order elapsed exceeded the control by
  0.37%. At 110k, the previous step, the gain
  was 0.88 points [0.33, 1.43].
* Against counts alone, adding context gained
  0.93 [0.42, 1.45]. The change on A was +0.77
  [−0.14, 1.69] and on B +1.05 [0.48, 1.65].
  Counts versus no sharing at 125k changed overall
  solves by −0.15 [−0.69, 0.39], with −0.55
  on A and +0.17 on B. At equal limits the overall
  difference from counts was 0.00 [−0.53, 0.52].
* When partners can pool definitions too, keep
  the [complete merge](#sharing-beats-live-routing-at-covered-cost).
  The protocol with context lagged by 0.45
  points [−0.92, 0.02] and consumed 2.99% more
  CPU and 3.29% more elapsed. It was close to
  the earlier controlled swap of primitive prices,
  +0.08 [−0.21, 0.38]. Raw savings were 99.82%
  with counts and 69.29% with context. No actual
  network, privacy guarantee or latency estimate.

Verified each predictor against independent logits
from pooled primitive statistics and the corresponding
local function scores. Prices, routes, invocations
and grades checked. Used the existing timing grid
for earlier controls and extended it to 125k live.
See `launch/share_counts.py`, `launch/bsgrid.py`,
`single-packet.log`, `bs-results.json` and
`launch/plot-knowledge-in-context.py`.
2026-12-26 Pacific.

## Does an exchange during practice speed up discovery?

If the main benefit of sharing is knowing how to
**use** actions the other learner already has,
sharing early should change the answers obtained
during practice. It need not improve the final
learner if most practice requests are easy for
both. This separates two possible reasons to pay
for synchronization.

* Reuse the disjoint list and other subjects, visible
  pairs only, 25k first attempts, folds, orders and
  doubling schedule of the independent learners.
  Compare exchange after each equal-sized prefix
  (**early**) with exchange only at the end
  (**late**). Each side sees the same local tasks
  in the same order. Both complete a stage before
  another exchange. Keep an exhausted peer's final
  memory available. Each learner records only its own
  observations. At each exchange add the local
  statistics anew and merge bounded candidate tables
  by expanded definition as above. Expand calls back
  to primitive operations before local updates.
  Include the same final exchange in both.
* First measure the effect on discovery. Regrade
  practice submissions after freezing the learner,
  leaving feedback out of both histories. Compare
  all practice, the first shared stage onward, both
  subjects, errors and calls to functions contributed
  by the other side. Compare also to shuffled joint
  practice with the original doubling schedule. Pair
  by source program across orders and holdouts.
  Expect a point gained on practice after the first
  exchange. Require half a point with positive
  paired lower bound and neither subject losing a
  point there. Separate a gain on today's work
  from gains on future problems.
* Then deploy the final frozen models on the same
  excluded generators at 100k. Verify late exactly
  reproduces the two independent trajectories and
  full pooled model. Verify intermediate fits and
  grade deployments independently. Compare at the
  same cap and give late and joint practice the
  first limit covering early on both median clocks
  from 100k, 105k, 110k, 125k, 150k, 200k, 300k
  and doubling if necessary. Include preparation,
  discovery of backward rules, serial practice,
  communication within the machine, fitting and
  deployment. Count bytes and encoding costs.
  No network latency or parallelism assumed.
  Expect less than half a point between early and
  late at the same limit. For a paid improvement
  require half a point with positive lower bound
  and 4+ ahead vs the corresponding covering
  reference. Report joint and distributed options
  separately. Training folds only. Prefix `bh`.
  2026-12-26 Pacific.

## Early sharing helps with current requests

![Sharing during practice and after practice](../reports/learning-value-20261221/when-to-share.png)

**The current work benefits even though the final
model shows no clear advantage.** At the same
practice limit, early exchanges improved solves
on every order. Training on a single mixed stream
gave 68.57%. Separate learners sharing at each
doubling reached 68.51%, a difference of −0.06
points [−0.57, 0.45] from training together.

| Current requests at 25k | Wait until the end | Share during practice | Change in points, paired 95% | 4+ change | Error change |
|---|---:|---:|---:|---:|---:|
| All | 67.80% | 68.51% | +0.71 [0.25, 1.20] | +1.36 | −0.28 |
| After first exchange | 68.19% | 68.98% | +0.79 [0.28, 1.32] | +1.50 | −0.31 |
| Lists after exchange | 66.00% | 67.09% | +1.09 [0.31, 1.91] | +0.99 | −0.19 |
| Other outputs after exchange | 69.89% | 70.45% | +0.56 [−0.15, 1.26] | +2.06 | −0.40 |

* After the first exchange the answers changed
  on 21.07% of requests, counting abstentions.
  This fixed 2.53% and broke 1.74%. Of newly
  correct answers 42.20% used a learned function,
  only 7.80% a function in the peer's candidate
  table and absent from the learner's before that
  update. Sharing can change the price of familiar
  actions too. This breakdown is descriptive.
* Per training job early sharing sent 14.91 MB
  (3.26 MB compressed), late 4.53 MB (0.86 MB).
  Encoding, decoding and testing compression took
  3.60% of early practice elapsed and 1.02% of late.
  With the final merge and export included, the
  whole practice stage cost 82.48 vs 82.08 CPU
  seconds and 16.61 vs 16.15 elapsed. The gain on
  current requests still needs a paid control.

### After practice

At the same 100k limit early and late sharing
scored 74.77% and 74.90% on excluded generators.
The difference was −0.13 points [−0.61, 0.34],
with +0.37 on 4+. Errors rose by 0.23 points.

| Alternative to early sharing | Limit | Solve | Early minus alternative in points, paired 95% | 4+ change |
|---|---:|---:|---:|---:|
| Late exchange | 110k | 74.98% | −0.21 [−0.69, 0.25] | +0.23 |
| Practice together | 100k | 75.13% | −0.36 [−0.94, 0.21] | −0.56 |
| Practice together | 150k | 75.68% | −0.91 [−1.50, −0.35] | −1.36 |

Early sharing used 3.03% less total CPU and 1.49%
less elapsed than late at 110k, staying inside both
in every order. Joint 150k left 7.65% CPU and
1.26% elapsed on the medians, though early sharing
used 0.41% more elapsed on one order. All paths
include preparation, inverse discovery, training
and evaluation.

Reproduced local and joint control decisions and
the pooled arrays. Reconstructed each prefix, its
function definitions, the moments from local paths,
the fit used at the next stage and all grades.
Only the offline audit used additional examples
for practice. Repeated appearances stayed together
by source. See `launch/bhlive.py`, `launch/bhgrid.py`,
`launch/bhcheck.py`, `cooperation.log`,
`bh-validation.log`, `bh-paid.json`, `bh-results.json`
and `launch/plot-when-to-share.py`. 2026-12-26 Pacific.

## Before charging for the advantage during practice

**If the requests themselves matter, when should
the learners communicate?** The gain after the
first exchange passed the discovery screen at the
same attempt limit. Its timing included a final
exchange and export that helped none of the
current requests. Drop the export for both options
and spend the remaining budget on present needs.

* Preserve the split, orders, independent first
  stages, and chart search above. A fresh worker
  pool per learner per stage. Keep every local
  observation. Exchange the full local summaries
  at every doubling boundary or never. Reproduce
  the earlier decisions. Report total solve, 4+,
  error and results by subject. Count preparation,
  discovery, processing, packet encoding, decoding
  and trial compression as in the previous study.
  Run on the same machine without network delays,
  with CPU and elapsed summed over the practice
  folds then the median over orders. Evaluate only
  by replay after learning.
* Compare two smaller transfers. **Statistics**
  communicates only the primitive operation counts,
  feature sums and second moments at the same
  boundaries, preserving local definitions and
  their local coefficients as in the
  [earlier policy](#context-crosses-between-learners-that-keep-their-own-functions).
  **Once** exchanges full snapshots at the second
  update (102 ID groups per side). Subsequent
  decisions combine the growing local history with
  the same frozen peer snapshot. This tests whether
  later discoveries are needed often.
* Compare also to the original shuffled joint
  practice, without learning a final model. Exempt
  this option from the subject split. Give the
  independent and joint solvers 25k, 26.25k, 27.5k,
  31.25k, 37.5k, 50k then double if necessary to
  cover both median costs of each policy. Check the
  next step as a sensitivity for a change of decision
  at a margin below 1%. Keep the sharing policies at
  25k and report paid differences separately for
  distributed and joint controls.
* Predict the full exchange buys half a point over
  independent learners, but training together wins
  where possible. Require half a point with a
  positive paired lower bound, a gain on 4+ and
  neither subject down a point, on **all** current
  work including the initial stage. Pair by source
  across orders and folds. Prefer a shorter exchange
  if it also passes, cuts compressed traffic by
  50% or more and stays within a quarter point of
  full sharing. Use the traffic comparison only for
  choosing between methods that pass on solves.
  No training grades, dev or locked test. Prefix
  `bi`. 2026-12-26 Pacific.

## Pool practice when possible

![Comparing sharing with enough search for both clocks](../reports/learning-value-20261221/sharing-during-practice.png)

**For partners that must learn separately there is
a small, timing-sensitive gain.** Against the first
independent learner to cover both median costs, full
exchange passes the screen. The gains were +0.39,
+1.00 and +0.41 points by order, +0.72 on lists and
+0.51 on other outputs. Pooling requests costs much
less at the same attempt limit and does better when
the savings buy more search.

| During practice | Solved | Change vs independent 26.25k, points | 4+ | Wrong | CPU s | Elapsed s | Compressed MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent 26.25k | 67.91% | — | 48.53% | 18.17% | 84.71 | 16.28 | — |
| Exchange every update | 68.51% | +0.60 [0.14, 1.07] | 49.65% | 17.75% | 81.71 | 16.22 | 2.39 |
| Primitive statistics | 68.36% | +0.45 [0.03, 0.87] | 49.44% | 17.91% | 80.91 | 16.03 | 1.90 |
| Exchange once | 68.18% | +0.28 [−0.09, 0.65] | 49.06% | 17.80% | 81.74 | 15.93 | 0.52 |
| Together 37.5k | 70.07% | — | 51.80% | 18.29% | 94.18 | 16.55 | — |

* Full exchange saved 3.55% CPU but only 0.34%
  elapsed. The independent control was slightly
  faster on one order. At 27.5k it covers each
  order, reaching 68.08%. The gain falls to +0.43
  points [−0.03, 0.89]. At the same 25k, independent
  reached 67.80% and pooled 68.57%. The full exchange
  advantage over independent was +0.71 [0.25, 1.20].
* A single exchange cut compressed bytes by 78.12%
  but trailed the full version by 0.32 points
  [−0.01, 0.66] in favor of full. Sharing primitive
  statistics cut traffic by 20.71% and trailed by
  0.15 [−0.08, 0.39]. Neither met the joint rule.
  MB are averages per pair of partners over their
  entire interaction. No network wait or final export.
* Pooling at 31.25k already reaches 69.66% but takes
  only 15.42s. At 37.5k both clocks cover the full
  exchange, and pooling leads by 1.56 [1.00, 2.14]
  with 0.54 points more wrong. Pooling also changes
  the order of requests and worker utilization.

This is a comparison on the requests **being learned
from**, with no grades during practice. Reproduced
decisions at the common cap, checked the snapshots
against independent reconstructions and replayed
submissions before scoring. See `launch/bilive.py`,
`launch/bigrid.py`, `launch/bicheck.py`, `bi-first.log`,
`bi-paid.json`, `bi-check.log`, `bi-results.json` and
`launch/plot-sharing-during-practice.py`. 2026-12-26 Pacific.
