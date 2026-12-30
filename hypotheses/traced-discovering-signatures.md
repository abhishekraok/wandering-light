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
