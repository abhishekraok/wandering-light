# What inputs can an unfamiliar operation use?

## Before discovering signatures by experiment

[Delaying groups of calls](traced-delaying-families-of-calls.md#inheritance-saves-calls-and-misses-the-larger-budget)
learned the result kind and assumed the input
kinds. [Learning from call counts](traced-learning-from-call-counts.md)
can work with very little information about
which operations were used. Can a solver also
discover how to invoke unfamiliar operations?
For example, if a procedure constructs a pair
of numbers, could it also take lists?

[Learning Abstractions for Program Synthesis](https://arxiv.org/abs/1804.04152)
motivates inferring properties that guide
synthesis. Try an empirical interface for
black boxes. A signature specifies how many
arguments to pass and what kinds of values
to use. Discover it from trials through a
single-result interface. A finite experiment
can miss legal inputs and the solver's original
declarations can omit working signatures.

* Use the original operations and inventions
  of the verified 100k PCG learner. Hide
  names, bodies, arity, declared signatures
  and result kinds from the learner. It has
  access to execution and can make integers
  and lists. Try every input signature up to
  arity two on the same small synthetic panel
  used for [probing](traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper).
  Accept a signature with any well-formed
  result. Compare choosing all, the highest
  success fraction, and all with support from
  changing each argument while holding the
  rest fixed. Treat literals separately. Use
  a deterministic tie order from shorter to
  longer and then integer before list.
* On a separate panel with examples sharing
  no argument tuples with the original tests
  for that signature, measure repeatability
  and missed working signatures. Also measure
  recall on declared signatures, both uniformly
  and weighted by actions in the original
  verified practice solutions. Distinguish new
  arguments to familiar actions from learned
  functions. Check the last operation's result
  prediction on new signatures. Compare query
  effort against a full product.
* Expect at least 95% declared recall and 95%
  confirmation of additional signatures on new
  inputs, with additional signatures for at
  least 5% of operations. If at least 3% have
  additional independently working signatures,
  try search on training tune. If the gain is
  rare, check whether behavior alone recovers
  the existing interface using fewer probes.
  No changes based on tune outcomes here.
  Evidence prefix `d28kw` in
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-29 Pacific.

## Varying each argument exposes accidental success

![Discovering how to call an unfamiliar function](../reports/learning-value-20261221/discovering-how-to-call.png)

**A procedure can accept a value without ever
using it.** For instance, mapping over an empty
list can succeed even with an unusable extra
argument. Only 44.62% of additional signatures
found from any success worked on fresh inputs.
Requiring each argument to change the result
at least once held up in 100% of the additional
signatures it kept.

| Acceptance rule | Declared kept | Only declared | Practice calls kept | Functions with a confirmed new use |
|---|---:|---:|---:|---:|
| Any success | 100.00% | 79.67% | 100.00% | 8.33% |
| Highest success rate | 99.00% | 99.00% | 99.56% | 1.00% |
| Each argument matters | 99.00% | 94.00% | 100.00% | 5.00% |

* The top choice recovered every original
  declaration, and 96.88% of the invented
  ones. The changes were all from an integer
  and list to two lists. No new arities passed.
  Requiring an effect of each input missed some
  rare operations. It found confirmed new uses
  for 2.45% of original and 10.42% of invented
  functions. A pair constructor could, for
  example, put a list alongside a number.
  The outer operation's kind prediction agreed
  throughout the confirmed extra signatures.
* Shuffled anonymous operations, with a known
  convention of returning a single value. The
  small synthetic panel used 13.87% of a full
  product in calls. Froze the decisions before
  testing every combination from another pool,
  excluding any repeated tuples. A new use
  requires some fresh success. An input effect
  requires differing successful results when
  changing just that position. Literals have
  no fresh argument tuples. Call weighting uses
  compressed verified practice programs, omitting
  input copies. No claim of safety, speed or
  improved solves yet. The original solver used
  its declarations to acquire those programs.
* Registration `86829776`. See
  `d28kw-frozen.json`, `d28kw-results.json`,
  `d28kw.log`, `launch/d28kwgrid.py`,
  `launch/d28ksprobe.py` and `d28ax0-pcg.npz`.
  2026-12-29 Pacific.

## Before using the discovered signatures in search

Could new uses rescue problems the original
operations never solved? Use the previously
frozen observations, with no access to the
fresh panel or task answers for these choices.
Use the 100k PCG learner on training tune. It
already learned prices and definitions using
the declared types during practice. Hide those
declarations during deployment only.

* Compare ordinary typed deployment, any
  success, the most reliable signature, and
  requiring a demonstrated effect from each
  input. Also combine the top signature and
  every signature with an effect. Keep the
  top first, followed by the rest in discovery
  order. Grant each variant the original
  operation price. In a separate comparison
  add four to the price of every alternative
  to the top choice. Keep operation order,
  execution, equality, verification and joins.
  Check the original with these same adapters.
* At 25k and 100k report solved, wrong, 4+,
  work and agreement with the original. Track
  uses of additional signatures in submitted
  programs and check by regrading. Expect the
  top choice within 0.50 points of declared
  at both limits. Advance extensions if correct
  programs use extra signatures on at least 1%
  of requests and improve overall by 0.50
  points at either limit with at most 0.50
  lost at the other, without a 4+ loss at the
  better limit. Otherwise test how cheaply
  the learner can acquire useful types without
  declarations. Training tune only. No dev or
  locked test. Prefix `d28kx`. 2026-12-29 Pacific.

## One guess per operation keeps every program

![Search with discovered input signatures](../reports/learning-value-20261221/search-by-guessed-inputs.png)

**The most reliable signature sufficed.**
On training tune it preserved every submitted
program despite missing some original signatures.
Across all methods, 0.00% of submissions used a
new signature. Adding working options displaced
correct answers without providing new ones.

| Signatures | Solved 25k | Solved 100k | Wrong 100k | 4+ at 100k | Attempts at 100k | VM executions at 100k |
|---|---:|---:|---:|---:|---:|---:|
| Declared | 73.54% | 74.91% | 17.87% | 67.26% | base | base |
| Highest success rate | 73.54% | 74.91% | 17.87% | 67.26% | +0.03% | +0.19% |
| Each input matters | 72.85% | 74.57% | 18.21% | 66.37% | +2.50% | +4.46% |
| Top and each input matters | 72.85% | 74.57% | 18.21% | 66.37% | +2.52% | +4.54% |
| Same with dearer alternatives | 73.20% | 74.57% | 18.21% | 66.37% | +0.66% | +1.58% |
| Any success | 72.85% | 74.57% | 18.21% | 66.37% | +5.11% | +7.31% |

* Ordinary search with masked names and declared
  signatures matched the unmodified solver in
  grade, decision and work. With the top choice,
  termination and attempt counts jointly matched
  on 85.91% at 25k and 80.41% at 100k. Correct
  programs using a different signature could
  exist beyond these limits. Regrading passed.
  No dev or locked test. The original learner
  knew the declarations during practice.
  No discovery cost in the table.
* Registration `b06c2f4d`. See `d28kx-results.json`,
  `d28kx.log`, `launch/d28kxentry.py`,
  `launch/d28kxcell.sh`, `launch/d28kxgrid.py`
  and the frozen panel above. 2026-12-29 Pacific.

## Before learning which inputs to try first

Can old operations teach the machine how to
question the next one? A list of *which* test
calls tend to expose each signature might
be sufficient. A procedure can succeed on the
wrong signature. Learn to avoid those probes
by comparing against the most reliable signature
of the older procedures. No access to any
declarations until scoring.

* Record responses to the small panel above,
  counting each argument tuple as a call. First
  train on original operations and test on the
  invented functions. Also exclude original
  operations in turn by a seeded partition
  keeping identical bodies together. Ignore names
  and the implementations when learning, probing
  or choosing a signature. Use successful and
  failed calls only. This measures incremental
  discovery after seeing the older operations.
* Greedily choose the probe answering the most
  remaining questions with no wrong answers
  among them, then remove the procedures it
  answered. If there is no such probe, maximize
  correct minus incorrect. Stop at the first
  success on a new function. Compare greedily
  covering any success, trying short nonempty
  arguments in rounds across signatures with
  or without their frequencies, random order
  and the full panel. Check whether disallowing
  empty list arguments alone explains the gain.
  Repeat random orders. Break ties by a fixed
  order independent of query results.
* Give the short rules 5% of a full panel
  per operation, rounded up. On no success
  finish the full tests and choose the highest
  rate, counting probes already done only once.
  Also measure coverage before fallback.
  Compare declared signature recovery, agreement
  with full discovery and mean fraction of calls.
  Include the fraction of verified practice calls
  handled using the right declaration. Separate
  invented and original operations.
* Expect at least 95% recovery with 10% or
  less of the calls for both groups. Prefer
  a learned order only for at least two points
  of recovery at no more calls, or 20% fewer
  calls with at most a point lost against the
  best equally accurate simple rule. Otherwise
  use the simpler order. Test a promising rule
  on a different collection of operations.
  Training only, no dev or locked test. Prefix
  `d28ky`. 2026-12-29 Pacific.

## Old operations teach a short test for new ones

![Learning the order of diagnostic inputs](../reports/learning-value-20261221/a-short-test-for-inputs.png)

**Use the learned order on unfamiliar original
operations. Short inputs were better on
inventions.** The learned order asks first about
values which worked for many older operations
and gave no misleading answers on those still
unidentified. An answer is misleading if it
succeeds outside the operation's most reliable
signature. No declarations used as labels.

| Rule | Original recovery | Calls | Invented recovery | Calls |
|---|---:|---:|---:|---:|
| All inputs | 100.00% | 100.00% | 96.88% | 100.00% |
| Random | 94.76% | 41.28% | 92.94% | 34.13% |
| Random without empty lists | 95.70% | 44.26% | 92.71% | 37.18% |
| Short nonempty inputs in rounds | 98.53% | 14.02% | 98.96% | 6.49% |
| Rounds by earlier frequency | 97.06% | 15.60% | 90.63% | 7.34% |
| Cover any success | 95.59% | 1.76% | 93.75% | 4.43% |
| Avoid misleading probes | 99.02% | 1.97% | 95.83% | 1.09% |

* The learned order found a success before
  fallback for 99.02% of excluded originals and
  100% of inventions. Weighted by verified use,
  it recovered 98.47% and 97.28%. Short inputs
  recovered 99.05% and 99.36% by the same
  weighting. On inventions the learned order
  agreed with full probing 98.96% of the time.
  The full procedure itself sometimes prefers
  a different signature to the one used during
  search. Neither stopping rule proves validity.
* Replayed a complete table of successful
  and unsuccessful calls. Calls are relative
  to that full panel on new operations only,
  including fallback. No time or solve claim.
  Original procedures excluded by body in
  seeded folds. For inventions all originals
  supplied the order. Random controls average
  over shuffles. Training only.
* Registration `ef53ba3e`. See `d28ky-calls.json`,
  `d28ky-results.json`, `d28ky.log`,
  `launch/d28kygrid.py` and `launch/d28kyplan.py`.
  2026-12-29 Pacific.

## Before learning the interface of Python functions

The stack accepts many arguments only when
they are of exactly the intended kind. On an
ordinary programming language the declared
use may be one of several possibilities.
What can we learn by asking questions then?

* Transfer the same planner to the typed-list
  machine's Python basis. Learn fresh orders
  on its standard example inputs. Exclude
  operation bodies in turn, grouping identical
  code even under different declarations.
  Keep each question to a single input value.
  Sort kinds alphabetically and order simple
  inputs by size, then original position.
* Compare the public typed interface against
  calling the same known function bodies
  directly on those values. Learn from return
  or failure alone. The former enforces
  declarations. The latter measures actual
  execution without that check. Compare the
  same 5% cap, then a cap of one trial per
  possible signature in total. The Python
  panel is much smaller relative to the
  number of signatures. Count full fallback.
  Report accuracy, coverage, calls and how
  often a returned value has the declared
  output type. Compare to random and simple
  orders and to the full panel.
* For the raw interfaces also measure how
  often several kinds work on all examples
  and how well even an ideal memorizer could
  label procedures with identical responses
  on the whole panel. Do the same given the
  code alone. Inspect whether a working but
  unexpected type yields stable useful results
  on additional inputs, using fresh small
  values for each kind that permits them.
  Exclude duplicate inputs from confirmation.
* Expect at least 95% recovery for guarded
  calls with at most 25% of full calls at the
  larger cap. Expect a drop of at least 15
  points in raw recovery. Prefer the learned
  order over short rounds for at least 20%
  fewer calls at most one point behind.
  Pursue the working alternatives if new
  output types are stable on at least half
  of their testable input signatures. No
  dev or locked test. Prefix `d28kz`.
  2026-12-29 Pacific.

## Python exposes more working inputs than declarations

![What can be recovered with and without checking the arguments](../reports/learning-value-20261221/recovering-python-signatures.png)

**Checking types makes the declaration observable.**
On the typed Python interface, asking in order of
frequency was as good as learning a sequence that
avoids misleading probes. With type checks removed,
88.98% of procedures worked on every test value of
several types. Maximizing success and breaking ties
alphabetically recovered 16.95% of the intended
types, worse than a random order.

| Method at wider limit | Guarded recovery | Guarded calls | Raw recovery | Raw calls | Raw output type agrees with declaration |
|---|---:|---:|---:|---:|---:|
| Full panel | 100.00% | 100.00% | 16.95% | 100.00% | 78.81% |
| Random | 100.00% | 33.71% | 35.06% | 8.82% | 82.28% |
| Short rounds | 100.00% | 16.65% | 16.95% | 5.12% | 80.51% |
| Rounds by frequency | 100.00% | 9.87% | 18.64% | 3.95% | 77.97% |
| Cover any success | 100.00% | 9.87% | 32.20% | 3.52% | 86.44% |
| Avoid misleading probes | 100.00% | 9.87% | 17.80% | 4.07% | 78.81% |

* At the smaller 5% allowance the last rule got
  a response before fallback on 55.93% guarded
  and 93.22% raw. Including fallback it recovered
  100% at 46.40% of calls and 16.95% at 10.15%.
  At the wider limit both reached 100% coverage
  before fallback. The wider allowance equals the
  number of input kinds. Costs include the
  complete panel on failure. The planner relearned
  the order on Python with identical bodies kept
  in the same fold.
* Even remembering the best input label per
  complete response table, including returned
  values, would give 77.97% on the raw functions.
  With success flags alone it falls to 61.02%.
  Identical source bodies put the corresponding
  ceiling at 78.81%. Names are hidden. An identity
  operation illustrates why its preferred use can
  be unknowable from examples.
* **Working alternatives are common.** Test an
  undeclared input kind if the body worked and
  returned the same type throughout the initial
  examples. Among those with new inputs available,
  97.07% kept that output type everywhere on the
  fresh set, and 75.12% also returned varying
  values. Among the cases with a new output type
  all stayed stable, 98.06% with varying values.
  The fresh panel is small and Boolean inputs
  were already exhausted. No claim of safety
  or novelty relative to the available routines.
* Registration `b24f6294`. See `d28kz-frozen.json`,
  `d28kz-results.json`, `d28kz.log`,
  `launch/d28kzgrid.py`, `launch/d28kyplan.py`
  and the [Python basis](../wandering_light/basis_sets/wl-core-v1.json).
  2026-12-29 Pacific.

## Before asking how much new behavior is available

High stability of the type prediction does
not tell us if the new calls do anything
useful. Multiplying by two duplicates a
string as well as doubling an integer, but
the string library may already offer that.

* Work with the frozen Python training panel.
  Take all additional input signatures with
  consistent return type, including those with
  no distinct Boolean examples left. Compare
  to the original typed functions and to an
  identity. Group by the response vector on
  the initial inputs including result kinds.
  Use the first representative in basis order.
  Also consider all variants to measure what
  the grouping misses. Check fresh responses
  separately and report any accidental ties.
* Use ordinary verified solutions from the
  [typed discovery streams](traced-first-prices.md#starting-with-a-function-recovers-most-of-the-typed-loss)
  at the 1024 call limit. Verify the saved
  paths independently. At each reached state
  ask whether a single application to the
  whole batch of examples can replace at least
  two consecutive operations. Compute the
  shortest expression along the path with any
  combination of replacements. Give the
  original library and identity the same
  opportunity. Also test direct solutions for
  unanswered requests. The answer must match
  on every input. Do not search beyond the
  recorded intermediate states.
* This is a diagnostic on an expanded Python
  interface. No change to the original grader
  or any existing search. Record failures
  including unsupported data. Use bounded
  probes for operations allocating outputs
  from arbitrary numbers. Report changed
  lengths, use beyond original primitives and
  any fills on each stream. Expect at least
  20% of signatures to give distinct new
  responses and 5% of verified paths to
  shorten further on either stream, or a
  direct gain of 1% on all requests. If so
  try live search. Otherwise separate a lack
  of demand from lack of generality. No dev
  or locked test. Prefix `d28la`.
  2026-12-29 Pacific.

## Old code on new types shortens verified programs

![Which paths can be shortened with new calls](../reports/learning-value-20261221/old-code-on-new-types.png)

**The extra applications shortened 13.00% and
12.96% of successful paths beyond optimally
reusing the original operations at the same
states.** Examples included using a reciprocal
on integers and encoding a mutable byte sequence
directly as hexadecimal. No additional call
directly solved a previously unanswered request.

| Replacement menu | Shorter on A | Calls saved A | Shorter on B | Calls saved B |
|---|---:|---:|---:|---:|
| Existing operations | 3.51% | 1.41% | 2.00% | 0.74% |
| Also distinct new applications | 16.31% | 5.95% | 14.65% | 5.28% |
| All new applications | 17.03% | 6.25% | 14.75% | 5.32% |

* Grouped by input, output type and observed
  responses on the initial panel. 47.03% of
  the additional signatures duplicated existing
  functions or an identity there. A further
  20.66% duplicated other additions. This left
  32.31% distinct. Only 84.00% of testable ties
  held on the fresh panel. Keeping everything
  shortened 13.83% and 13.07% beyond existing
  operations.
* Replayed the ordinary 1024-call paths on the
  two typed discovery streams and every chosen
  replacement from the original inputs. Allowed
  a single operation or identity between any
  nonadjacent states with a matching result.
  Kept a strict representation check on internal
  states. The original solutions covered 51.54%
  and 50.48%. Of additional trials with compatible
  endpoints, 0.12% and 0.12% failed, and 0.27%
  and 0.21% returned a different type. No safety
  cutoff was hit. Type discovery, testing and
  the extra branches are still unpriced. This
  expanded Python library is separate from the
  fixed benchmark.
* Registration `17aea25b`. The first launch
  stopped on a wrong import before inspecting
  any paths. See `d28la.log`,
  `launch/d28lagrid.py`, `launch/d28lafix.py`,
  `d28lafix.log`, `d28la1-paths.json`,
  `d28la2-paths.json`, `d28la-results.json`,
  `tip1r0b1024-stock.rows.jsonl` and
  `tip2r0b1024-stock.rows.jsonl`.
  2026-12-29 Pacific.

## Before live search with invented interfaces

A procedure can take unexpected arguments.
Does the learner need to see where the new
uses help before trying them in search?

* Use the first half in each verified stream
  above for training. Fit action prices on
  these paths, using the ordinary relation
  features. Use the remaining half of each
  stream for assessment. Exclude repeated
  training inputs. Keep streams separate.
  Parts of their input distributions overlap
  and the previous diagnostic used their
  outcomes. No claim of independent validation.
* Start with the ordinary actions and prices,
  also refit after shortening with the original
  menu alone. Compare adding all distinct new
  applications at the price of the original
  procedure, and just the ones used to shorten
  a training path beyond the original menu.
  For the latter also try training the prices
  directly on the shortened programs. Compare
  to expanding the same set with prices
  shuffled among the added operations.
* Use the same priority search with a relaxed
  type bound throughout. Compare 512 and
  1024 calls on every request. One application
  to the batch costs one call, including
  failure. Replay solutions independently. Test
  all displayed values. Measure uses of new
  operations and their contribution on newly
  solved requests. This broader Python program
  space allows direct applications of a body
  on new types. Report time as a diagnostic.
* Expect the smaller learned menu to retain
  most uses at higher solve rate than adding
  everything. Require an overall gain of at
  least one percentage point at either limit
  on both streams relative to ordinary and
  recompressed prices and no loss at the other
  limit before end-to-end timing. Otherwise
  inspect the balance of new answers, displaced
  solutions and time spent on new applications.
  No dev or locked test. Prefix `d28lb`.
  2026-12-29 Pacific.

## Shorter demonstrations did not improve search

![Search with new ways of calling old functions](../reports/learning-value-20261221/search-with-new-interfaces.png)

**Keep the original menu.** Training identified
useful new calls, but it did not make the extra
branches pay for themselves in live search.
The largest gain over ordinary prices was
0.53 points on A at the smaller limit. That
disappeared at the larger limit and was matched
by shuffling prices.

| Menu and prices | A 512 | A 1024 | B 512 | B 1024 |
|---|---:|---:|---:|---:|
| Ordinary | 44.04% | 48.62% | 37.77% | 43.09% |
| Recompress original | 43.83% | 48.83% | 37.77% | 43.19% |
| All distinct uses | 39.89% | 44.15% | 34.57% | 38.94% |
| Uses from training | 43.51% | 48.19% | 37.77% | 42.98% |
| Also learn prices | 44.57% | 48.40% | 37.55% | 43.09% |
| Shuffle new prices | 44.57% | 48.51% | 37.55% | 42.87% |

* Training used 16.33% and 15.65% of distinct
  additions. With learned prices at 1024 calls
  they consumed 7.68% and 6.14% of attempts.
  They appeared in verified solutions for 6.60%
  and 6.17% of all requests. Gains using the new
  calls covered only 0.43% and 1.38%. Including
  gains from other paths, the learner gained
  0.64% and 1.60% and lost 0.85% and 1.60%.
* Adding all distinct uses at that limit spent
  28.22% and 26.90% of calls on the additions
  and raised search CPU by 32.1% and 20.1%.
  Learning prices on the smaller menu raised
  CPU by 2.1% and 1.6%. Single timings, without
  charging discovery. Every solution replayed.
  No assessment input repeated a training input
  within a stream. This is an expanded Python
  program space on discovery data.
* Registration `8a2a325b`. See
  `launch/d28lbgrid.py`, `launch/d28lbcell.py`,
  `d28lb.log` and `d28lb-results.json`.
  2026-12-29 Pacific.
