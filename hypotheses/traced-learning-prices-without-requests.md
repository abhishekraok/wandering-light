# Can learning how a machine works set its own search prices?

## Before reconstructing operations, 2026-12-25 Pacific

[Exploration](traced-learning-without-requests.md) teaches useful
inverse programs using only the machine. Hand-set prices still have
a strong advantage in forward search. Try a simple source of goals
that will be available on a new machine. Hide one operation and
train the solver to replicate it using the others. Reward operations
whose removal would lengthen solutions to many different problems.
This uses the component reuse idea in [DreamCoder](https://arxiv.org/abs/2006.08381)
with problems constructed from the actions themselves.

* Use the small-value pool from the exploration study, equal prices,
  fixed reads, and distinct teaching and validation operands. Remove
  aliases matching the target on the teaching values. Synthesize
  expressions for each nonconstant operation with up to 50k attempts
  and 16 fits, replaying them on separate arguments. Require at least
  four different outputs in both pools. Keep one vote per distinct
  target behavior.
* Compare credit for being present in every shortest verified fit
  with fractional presence in such fits. This measures alternatives
  found, so a missing alternative may be an artifact of the search.
  Ignore reads in lengths and repeated calls in votes. Give actions
  mass one plus their evidence relative to the average, cap at
  eight and normalize. Compare with uniform prices, valid-call
  frequency, containment in other expanded definitions, inverse
  definition length, shuffling within signatures, and manual prices.
  Give every method the same operations and ordinary read cost.
* First predict a gain on new synthetic goals at 10k. Withhold
  related definitions from the votes using their input signature
  and quotation structure. Use a fresh exploration seed and omit
  argument tuples from the training trials. Report coverage and
  outcome on fresh arguments. Require a gain over uniform, valid-call
  frequency and shuffled credit here before proceeding to real
  tasks. Check sensitivity to operation order or other exploration
  seeds if a conclusion depends on a small gap.
* For a survivor use the same self-taught inverse rules for every
  price model, 10k and 50k on traced tune, then excluded groups.
  Require a point over uniform and within one point of manual
  at one budget, with 4+ also improving, or halve the remaining
  deployment cost gap with no accuracy loss. Credit a learning gain
  only for beating the cheaper controls at covered CPU and elapsed.
  Price all discovery and report amortization separately. No
  training on shown dev or tune tasks. No locked test.

Evidence in `checkpoints/learning-value-20261221/` in the main checkout.

## The synthetic objective chose the wrong prices, 2026-12-25 Pacific

**Stop this route to setting prices.** Reconstruction on separate
operands reached 54.62% during training for 20.8 CPU seconds.
Crediting operations that occur in every shortest solution led
on fresh synthetic goals. That ranking reversed on traced tune.
The synthetic column gives equal weight to the exploration seeds.
All traced columns use the same small-value inverse learner.

| Price source | Synthetic | Tune 10k | Tune 50k | 4+ at 50k |
|---|---:|---:|---:|---:|
| Equal | 43.94% | 56.70% | 62.89% | 49.56% |
| Hand-set | 33.86% | 61.51% | 67.01% | 49.56% |
| Fractional presence | 45.73% | 53.61% | 59.11% | 44.25% |
| Present in every shortest fit | **46.62%** | 53.26% | 57.04% | 43.36% |
| Valid calls | 43.05% | 56.01% | 61.17% | 46.90% |
| Contained in definitions | 45.56% | 58.76% | 65.29% | 49.56% |
| Inverse definition length | 45.75% | 57.73% | 64.26% | 49.56% |
| Shuffled within signature | 41.80% | 53.95% | 61.17% | 47.79% |

Complete agreement among short solutions improved on equal pricing
on average, with sensitivity to the exploration seed. This measure
can overvalue an operation when the search missed an alternative.
Even the best static definition statistic missed the transfer
criterion. At 50k it used 21.38% less job CPU and 18.25% less
elapsed time than equal prices. Hand-set prices saved 44.91%
and 37.05% respectively. No amortization claim, excluded-group
run or dev selection. Use real requests to learn demand for calls.
The separate [inverse experiment](traced-learning-without-requests.md)
shows that the machine itself can teach a transformation.

See `launch/{selfprice.py,reconstruct-op.sh,reconstruct-op-extend.sh,prior-traced-oq.sh,opproof.py}`,
`op/train.json`, `op/paths.jsonl`, `op/cross-*.json`, `op/*.npz`
and `oq{10,50}-proof.json`.

## Before basing exploration on the cost of producing a change

**How much prior knowledge does learning from
search require?** [Pricing by measured work](traced-learning-while-practising.md#learning-the-cost-buys-more-search-with-an-uncertain-solve-gain)
started from expert prices and observed costs
on real problems. [The small synthetic panel](traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper)
already tests the functions before the first
request. Measure what they do and how much
work they use at the same time. Use that
experience to set the initial prices from
scratch. This borrows the preference for
cheap computation from the [Speed Prior](https://people.idsia.ch/~juergen/speedprior.html).
Here it is a local prior over calls in a fixed
vocabulary. No universal prediction claim.

* Try each operation on the same synthetic
  panel. Count interpreter steps on all
  calls including failures. Estimate the
  fraction returning a valid result distinct
  from both arguments with one observation
  of smoothing on either side. Nullary calls
  produce a change on any success. Set mass
  proportional to this fraction divided by
  mean steps, floored at one step. Normalize,
  round negative twice the natural log and
  clip as in the learner. No names, goals or
  reference paths as inputs to the formula.
  Input signatures, operation order, reads,
  commutativity and backward rules stay fixed.
* Compare inverse work alone, change alone,
  expanded code length alone (inverse), uniform,
  expert, and a within-signature shuffle of
  the joint prices with seed 9079. Measure
  how well predictions transfer to a fresh
  panel and check all probe responses against
  the unmodified evaluator. Run ordinary
  100k practice with selective verification.
  Fit PCG and 96 reusable functions on verified
  solutions. Deploy at 100k on training tune
  with a uniform fallback for every method.
  Check parity against the earlier expert
  control. Include probes and all learning
  costs, exclude builds and independent replay.
  Single timing per cell as a screen.
* Expect the joint rule to improve practice
  over uniform by at least two points while
  using less CPU, and to keep later solves
  within one point of the expert. Try the
  joint rule or work alone on excluded sources
  if it meets both predictions, beats shuffled
  prices in practice and loses at most one
  point to expert on later 4+ questions.
  Require comparison with the simpler length
  and work priors at covered cost before
  attributing any benefit to recognizing
  productive calls. No dev or locked test.
  Prefix `d28ld`. 2026-12-29 Pacific.

## Operation cost predicts time better than usefulness

![Setting prices before practice](../reports/learning-value-20261221/setting-prices-before-practice.png)

**Keep the expert prior for practice.** The
work rule saved 50.95% of practice CPU against
equal prices but solved fewer requests. It
saved 12.19% of total CPU against expert prices
while losing 4.81 points on later requests.
Adding a preference for calls that changed
their inputs lost 2.29 points to equal prices
in practice. Neither rule qualifies for a
comparison on excluded sources.

| Initial preference | Practice | Tune | Tune 4+ | Wrong on tune | Total CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Expert | 69.80% | 74.91% | 67.26% | 17.87% | base | base |
| Equal | 64.34% | 72.16% | 62.83% | 20.62% | +67.26% | +53.10% |
| Short code | 65.85% | 71.13% | 60.18% | 21.31% | +2.07% | +1.19% |
| Cheap calls | 63.81% | 70.10% | 57.52% | 21.65% | −12.19% | −9.11% |
| Change | 64.15% | 72.51% | 63.72% | 19.93% | +87.18% | +99.88% |
| Change per unit work | 62.06% | 70.45% | 58.41% | 21.99% | −8.19% | −6.16% |
| Shuffle joint prices | 56.21% | 72.16% | 63.72% | 20.96% | +193.59% | +182.35% |

* On fresh synthetic inputs the measured mean
  work stayed within a factor of two for 100%
  of operations taking arguments. The corresponding
  rates were 94.65% for change and 97.33% for
  change per unit of work. Every response matched
  the ordinary evaluator. The panel measures
  interpreter steps on small inputs. It cannot
  tell which operations are worth paying for.
* Verified practice, fresh PCG fits and ordinary
  100k deployment, with uniform fallback. Expert
  practice, fit and deployment reproduced. Grades
  checked independently. Single timings, training
  tune only. Registration `88417bd1`. See
  `d28ld-panel.json`, `d28ld-results.json`,
  `d28ld.log`, `launch/d28ldgrid.py`,
  `launch/d28ldprior.py`, `launch/d28ldmake.py`,
  `launch/d28ldentry.py`, `launch/d28ldcell.sh`
  and `launch/d28ksprobe.py`. 2026-12-29 Pacific.
