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
