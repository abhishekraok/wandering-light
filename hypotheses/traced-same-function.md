# Do independent inventions compute the same function?

## Before looking up functions by behavior, 2026-12-27 Pacific

A learner already discards repeated answers inside a
single search. Can it do the same for **the language
it learns between searches**? The [earlier behavioral
match](traced-choosing-reusable-functions.md#sharing-a-computation-without-sharing-its-syntax)
rewrote whole answers using their own input examples.
The [statistics merger](traced-merging-skills.md)
uses expanded syntax. Here compare candidate functions
directly on arguments of our own making, in the spirit
of [random tests for code clones](https://smusg.elsevierpure.com/en/publications/automatic-mining-of-functionally-equivalent-code-fragments-via-ra/).
A match on probes can be false, especially on partial
functions.

* Replay the same ungraded 25k histories as for
  [selecting different operations](traced-diverse-inventions.md).
  Combine the positive-savings candidates and original
  actions. Group functions of identical argument
  signature, including order, if both validity and every
  value agree on the same training panel. Require
  at least eight successes and varying output. Use
  the generated arguments from [learning by example](traced-teaching-by-example.md)
  with the practice order as seed. Keep the original
  actions, then the highest-ranked invention per
  behavior. Leave unsupported cases separate.
* Check each proposed match against independent
  arguments, requiring the same evidence floor for
  confirmation. Log the fraction of the usual 96 that
  could be spared, including matches to original
  actions, and their use in the archived 100k tune
  solutions. Confirm all proposed matches with ordinary
  execution. Estimate time including making the probes.
* Expect at least 10% of the library to be redundant.
  If at least 5% can be spared with fresh disagreement
  below 2% among its matches and confirmation above
  90%, compare refilling the freed slots, also pooling
  evidence for matched functions, against ordinary
  selection. Keep fitted prices for base actions fixed
  in the refill-only case up to shared normalization.
  No equivalence or safety guarantees follow from
  agreement. No dev or test. Prefix `als` in
  `checkpoints/learning-value-20261221/`.

## Some pairs differ only in where they do arithmetic

**5.90% of the library had an apparent duplicate**,
1.04% matching an original operation. One learner
invented both `(x − 1) + y` and `(x + y) − 1`.
It also invented squaring from multiplication.
Across all profitable candidates 8.05% had an
earlier match. Every proposed match in the ordinary
menu passed on separate arguments. Both the independent
native evaluator and Python reproduced the valid
and invalid results for every proposed match including
the rest of the candidates. This cannot rule out
counterexamples, for instance near an overflow.

The redundant names accounted for 1.31% of calls
to learned functions in correct answers. They appeared
in 0.63% of correct answers. Rebuilding the groups
including both operand panels cost 1.43 CPU seconds
and 1.47 elapsed on average in a side process. The
question is whether a few additional functions, or
the evidence accumulated by their aliases, justify
that work. See `launch/alsdiag.py`, `launch/lmpbatch.py`,
`launch/xfs.py`, `alias-opportunity.log` and
`als-results.json`. 2026-12-27 Pacific.

### Before deploying without the duplicates

Use the original savings order, skipping prospective
duplicates until reaching 96. Also try pooling their
frequency and context estimates into **the retained
inventions**. Count occurrences from every profitable
matching candidate. This can count one solution more
than once. Ignore evidence for matches to original
operations to keep the background statistics unchanged.
Compare both with ordinary savings, with deleting the
same names without replacement, and with replacing
the same fraction at random. Use the same tune orders
and 10k and 100k. Reproduce each selection from
the training panel alone and audit the grades.
No evidence from fresh tests enters any grouping.

I expect a gain below half a point. Require at least
half a point overall and one on 4+ against ordinary
selection at 100k, an improvement over random
replacement at that limit and no solve loss against
ordinary selection at 10k to try the paid source
exclusion. No dev or test. Prefix `alf`, 2026-12-27
Pacific.

## Pooling the evidence falls just below the target

**Keep the original library.** Removing the duplicates
did not change aggregate accuracy at 100k. Refilling
the library had the same overall effect as replacing
an equal fraction at random. Pooling uses in addition
gained 0.46 points over ordinary selection, short of
the 0.50 criterion even before paying for discovery.

| Treatment | 10k | 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Ordinary | 67.93% | 72.51% | 62.24% | 20.16% |
| Remove duplicates | 68.04% | 72.51% | 62.24% | 20.16% |
| Replace random names | 68.04% | 72.85% | 62.83% | 19.82% |
| Replace duplicates | 68.16% | 72.85% | 63.13% | 20.05% |
| Also pool evidence | 67.93% | 72.97% | 63.42% | 19.93% |

Training tune only. Pooled estimates combined evidence
for 9.03% of deployed inventions. Grouping reproduced
from the teaching panel alone. The ordinary control
matched both archived attempts and programs. Regraded
every submitted answer. See `launch/alfgrid.py`,
`sharing-between-equal-functions.log`,
`alf-live.log`, and `alf-tune.json`. 2026-12-27 Pacific.
