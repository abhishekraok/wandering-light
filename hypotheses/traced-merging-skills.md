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
