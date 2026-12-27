# Can a solver prepare for its first request by playing with the machine?

## Before generating a practice stream

What can a solver learn **before seeing any user
request**? The machine can supply both the starting
state and the question. Start with literal actions,
discover small values by trying operations and draw
input stacks from those values. Search forward with
equal prices and no attainable goal. Every distinct
nonconstant output is a possible question, with a
witness to how it arose. Can the pattern of change
in a future request tell us which of these procedures
to try?

This combines the [program generation idea in DeepCoder](https://arxiv.org/abs/1611.01989)
with [relabeling experience](https://arxiv.org/abs/1707.01495).
The [earlier relabeling test](traced-learning-from-discarded-work.md)
started from real inputs with a teacher already
fitted to requests. [Direct demonstrations](traced-first-prices.md#similarity-predicts-useful-operations-on-both-machines)
matched each action separately. [Rebuilding hidden
operations](traced-learning-prices-without-requests.md)
did poorly as a source of fixed prices. Try learning
from computations of several steps generated together.

* Generate inputs with the same exploratory play used
  for [backward search](traced-learning-without-requests.md).
  Use the small-value limit, joint draws from the
  generated types, arities one to three, and eight
  input stacks per exercise. Vary the arguments. Do
  not sample a teacher solution, a real input or any
  grades. Use uniform costs, the lifted base library
  and forward enumeration. Use the earlier private
  reservoir to keep at most 32 different outputs per
  search at 10k attempts. Start with 128 searches
  at seed zero. Check the execution of each witness
  independently. Keep the costs of collecting the
  examples and fitting, with independent audit separate.
* Estimate conditional prices by the same streaming
  statistics as for real tasks. Compare the
  [anonymous relations](traced-relational-transfer.md)
  and the standard representation. Compare keeping
  estimated frequencies versus starting all operations
  equally likely. As controls use frequencies alone
  and permute the witnesses within each starting
  panel, preserving the type and input distribution.
  Include the simpler prior from one demonstration
  per action with anonymous relations at strength four,
  uniform search with the same discovered backward
  operations and the existing handcrafted solver.
  No additional search at deployment to fit the policy.
* Screen at 10k and 50k on training tune only.
  Primary, predict that anonymous relations with the
  generated frequencies gain two points over uniform,
  one point over permuting and one point over direct
  demonstrations at 10k. Check 4+ and wrong answers.
  Take the simplest arm meeting these contrasts with
  positive change at 50k and 4+ over uniform and
  permuting to additional independent generators.
  Prefer anonymous relations and estimated frequencies
  on a tie. If gains do not survive, look at which
  practice problems were actually generated before
  considering a change.
* For an efficiency claim require a win over the
  strongest cheaper control when increasing its
  search until it covers CPU and elapsed including
  play. Check unseen training sources before dev.
  Do not use the locked test. Prefix `ipt` in
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-27 Pacific.
