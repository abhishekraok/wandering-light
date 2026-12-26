# What does it cost to use a partial answer?

## Before trying learned completion costs, 2026-12-25 Pacific

The [delayed solver](traced-open-search.md#can-the-search-defer-execution-without-losing-distinctions)
spends an attempt on each proposal and usually runs it on
one example before postponing most of its work. Even the
[earlier type experiment](traced-open-search.md#can-demonstrated-invariants-safely-defer-work)
still allocated every proposal. Try postponing the *entire
production*, including the attempt, until there could be a
consumer for it.

Use the idea of an outside cost from
[A* parsing](https://nlp.stanford.edu/pubs/klein2003astar.pdf).
After exploring an unfamiliar operation, the machine may
have seen only integer results. If a list is required, a
call of this operation could still help as an intermediate.
Any complete forward answer using it needs at least one
more application. The same argument works in the other
direction. An empirical result type may be wrong. All
productions remain eligible and results still go through
ordinary execution.

* Infer possible results from synthetic trials, using
  [exploration](traced-learning-without-requests.md) with
  the corrected student's lifted vocabulary. Use seed 0.
  Recognize constants directly. Otherwise require at least
  eight successful argument tuples and agreement on kind.
  Check predictions on disjoint held-out tuples and an
  independent exploration seed. Keep ambiguous, untested
  and sparsely supported results unrestricted. Keep reads
  and mixed goals unchanged.
* Delay the entire production by the minimum charge for any
  consumer, less one price unit to allow promotion before
  any use. Keep the expression's original price when it
  becomes a child. Thus the cost of a complete program
  need not grow with each type switch. This is an ordering
  heuristic. Capped search, tied orders, missing predicates,
  uncertain types and the final inverse lookup can all change
  which answer comes back. The agenda still ends at 160.
* Compare full and half delay, no delay, shuffled predictions
  within argument signature, delaying matches instead, and
  simply adding the delay to each operation's price, which
  also raises the cost of programs using it. Check off against
  the original first submissions, attempts and grades. Test
  that an answer using such a child still appears at its
  ordinary price. Use independent regrading throughout.
* Predict fewer attempts spent reaching the original correct
  answers, particularly at 4+ steps. More attempts may now
  require materialization, so check actual CPU, elapsed time
  and execution counts. Use tune, 10k and 50k, learned words,
  caching, delayed execution and 10% ordinary backward search.
  Require a gain of a point overall with improvement at 4+
  at either cap and at most half a point lost at the other,
  or 10% savings in both solver clocks with no score loss.
  Recheck with learned backward rules if promising.
* Give the cheaper comparison 25%, 50%, 100% more attempts,
  then double to cover both whole-job clocks, including
  discovery. Require a gain with positive source-paired 95%
  lower bound at the first covering point on excluded training
  sources before proposing a frozen dev comparison. Require
  improvement over shuffling to credit the learned information
  and over the simple price penalty to credit the ordering.
  Keep dev and the locked test closed.

Local evidence belongs in `checkpoints/learning-value-20261221/`
in the main checkout.

## Testing result kinds on fresh inputs

The solver learned a single result kind for 90.00% of
the operations, including constants. On held-out argument
tuples, 99.99% of successful typed calls agreed with the
prediction. There was no disagreement for 99.60% of
the nonconstant operations tested. On the two panels of
an independently generated pool, call agreement was
99.98% and 100.00% after excluding the training tuples.
Unknowns do not count as correct predictions. This
accuracy does not measure the cost of reordering work.

The training part took 0.42 CPU seconds and 0.51 elapsed
in a low-priority process, excluding startup and the
independent checks. Synthetic checks on the scheduler
include an ambiguous target, a deliberately incorrect
prediction and a correct answer with a delayed child.
See `launch/{getkinds.py,outside.py,outside-src/smoke.py}`
and `ot-fit.{json,log,time}`.
