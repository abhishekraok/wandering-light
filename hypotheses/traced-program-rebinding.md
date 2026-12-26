# Can a learned computation be reused with different inputs?

## Before constructing the graph, 2026-12-21 Pacific

Replaying [complete programs](traced-search-then-train.md)
requires their old calling convention. [Rare functions](traced-retrieving-rare-functions.md)
can bind to any compatible value but must compete in
the main search. Try a middle ground. Keep the expressions
from successful searches as a **shared graph**. An expression
depends on its inputs, not their old stack position. Bind
them to new arguments and compute common subexpressions
once. A small extension allows a fresh computed value to
fill an argument. This is related to [program
sketches](https://proceedings.mlr.press/v97/nye19a.html),
with the structure supplied by previously verified searches.

* Extract the compressed expression trees from the verified
  training paths of the corrected learner. Keep the student's
  vocabulary and the order of children when expanding calls.
  Replace each input read by a variable, preserving repeated
  reads of the same input. No names, generator identifiers,
  grading pairs or outside programs at inference. Keep only
  the requested word costs and the compiled expressions.
* Compare exact original programs, changing the binding
  of read variables to input slots, and including intermediate
  expressions. Try allowing one input to be another
  computation, starting with a single call or another
  archived subtree. Use imperative, type-checked execution
  in dependency order. Deduplicate by syntax. Charge actual
  evaluations, including intermediate and failed operations.
  Include compilation in learning costs. Validate every
  returned expression by expanding it to normal mark-28.
  Keep an exact replay control that does not even change
  the height or position of a read. Measure the effect
  outside the original complete-program successes.
* First ask whether the graph contains solutions missed
  by ordinary search at 10k and 50k on tune. For each
  variant collect a prefix of up to 32 fits and 10k
  operation proposals. Order by the student's prices,
  using frequency to break ties, and compare a frequency
  or fixed price order. Confirm the choices by standard
  grading. Estimate the best possible solve gain if we
  could recognize the correct proposals. This is diagnostic
  potential only. Predict at least two points of potential
  over standard search and a point beyond replay at 10k
  or 50k, with positive change at 4+. Check what share
  is also present among first matches and on unmet
  requests, before deciding whether a learned choice
  is worthwhile.
* If there is room, combine the graph with ordinary
  search, as an early prefix or a fallback. Debit all
  work from the same allowance. Require a point gained
  at a budget with positive change on longer work
  and at most half a point lost at the other, or at
  least 15% savings in both CPU and elapsed at equal
  accuracy. Compare a control with 25%, 50%, 100% more
  attempts as needed to cover both clocks and repeat
  close timings. Require a gain over unchanged bindings
  to credit transfer and positive paired intervals
  on excluded source groups before a dev comparison.
  No training on tune or evaluation. No locked test.

Evidence in `checkpoints/learning-value-20261221/` in
the main checkout.

## Coverage of the shared computation graph

The graph clears the opportunity screen. At 10k the
strongest first answer adds only 0.69 points net on tune.
Perfect recognition of when to use a learned graph answer
could add 4.81 points, of which 2.75 are beyond whole
answer replay. These are upper bounds using grades, all
**before paying for the graph**.

| Learned prices | First correct | Any correct | 10k opportunity | At 4+ | 50k opportunity |
|---|---:|---:|---:|---:|---:|
| Same calls and arguments | 21.65% | 24.05% | 2.06% | 1.77% | 2.06% |
| Change argument positions | 36.77% | 40.21% | 3.44% | 3.54% | 3.44% |
| Also keep intermediate results | 39.86% | 42.27% | 3.44% | 3.54% | 3.44% |
| Change arguments of compressed trees | 37.46% | 40.21% | 3.44% | 3.54% | 3.44% |
| Allow one computed argument | 47.08% | 50.86% | 4.81% | 4.42% | 4.47% |
| Allow larger substitutions | 47.08% | 50.52% | 4.47% | 4.42% | 4.47% |

Computing one argument made the first answer right where
ordinary search failed on 1.37% at 10k. Wrong first answers
would have cost 0.69%. Only 0.34% had no ordinary fit.
The hit limit affects 2.75%. Fixed prices give 46.74%
first correct with 50.86% attainable, 4.47 points of
opportunity. All graph fits passed replay on shown examples.
The first compilation wrote its archive and then failed
while printing a statistic. A fresh run after fixing the
diagnostic reproduced all graph arrays. See
`launch/{graphbuild.py,graphcheck.py,graphvm.py,graph-src/}`,
`{ga,gb}.npz`, `{ga,gb}-build.log` and `gc.{rows.jsonl,json}`.

### Before deciding whether this pays

Test the original first fit and a prefix trying up to 256,
1024, 4096 or 10k attempts with the graph. Try stopping
at its first answer or requiring the answer to be sufficiently
short relative to a cheap chart fit, using a normal search
prefix if needed. Leave at least half of the budget to the
ordinary search if the graph does not solve the problem.
An attempted graph call consumes the same allowance as a
proposed word, even if it fails type checking. Use the
original, intermediate and single-substitution graphs.
Include a prepared graph implementation with the same
order and costs. Check the prefix against the independently
graded graph results before drawing conclusions. Keep the
previous advancement criteria.

## A prefix loses most of the opportunity, 2026-12-25 Pacific

**Stop.** Rebinding with a prefix of 256 calls reached 72.16%
vs 71.48% at 10k and 74.57% vs 73.88% at 50k on tune. Both
longer-reference scores were unchanged. The intermediate graph
used 13.33% more CPU and 17.48% more elapsed at 10k, then 5.24%
and 5.48% more at 50k. Exact replay alone lost 2.41 points at
each budget. Substitution, longer prefixes and checking the
price against the ordinary solver did not pass the criterion.
The graph can express better answers than first-match search
can recognize. The cost of even a short prefix also matters.

Individual graph attempts, first hits and selected programs
matched the earlier saved trace. Independent grading agreed.
See `launch/{planned-bound-prefix-gd.sh,gaterun.py,gate_check.py,quickgraph.py}`,
`gd-cert.json`, `gd{10,50}-proof.json` and `audit-gd{10,50}.json`.
