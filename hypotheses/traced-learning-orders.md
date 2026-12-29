# Can a program teach a reusable order on its answers?

## Before learning from pairs of observations

An earlier [learner of local changes](traced-learning-local-changes.md)
can append an answer or change its end. It cannot
ordinarily insert a new item into the **middle**
of an arbitrarily long result. Try learning which
observations should survive and how to order them.
For example, a program responds to each single
symbol with that symbol. On pairs it puts the
smaller item first. Can a machine discover an
algorithm for arbitrary lengths and know that it
can combine independent answers in any grouping?

Use the same inventory of programs found by
search as the local study. Include stack lists,
Python number and text sequences, and scalar
answers. Use only input and output examples to
learn from each teacher. Keep the names, bodies,
sources and grades out of the learner. No new
synthesis task is being scored here.

### Learn an operation on summaries

* Treat each distinct nonempty singleton response
  as an atom. Read it out by concatenation. A
  scalar response must be the only remaining atom.
  Check the response to every ordered pair on the
  small alphabet. Explain it by keeping the atoms
  in order, swapping them, keeping either one or
  dropping both. Prefer in that order. Reject
  inconsistent explanations after identifying equal
  atoms. Try both reading directions.
* First try adjacent rewrites. A swap must be
  stable in the opposite order. This terminates
  since no rule adds new occurrences and each
  surviving pair can cross only once. Test every
  overlapping reduction on a triple for a common
  descendant. Disjoint rewrites commute. By
  [local confluence and termination](https://www.doc.ic.ac.uk/~kb/MACTHINGS/SLIDES/2013Notes/14LRewrite4up13.pdf)
  this suffices for a unique result. For example
  the pair rule might implement insertion sort.
* Also allow distant pairs to decide survival,
  even if no swap brings them together. A rule
  retaining only one member defines a directed
  preference. Reject joint erasure. Require
  transitive elimination and a transitive order
  among survivors, checking every possible triple,
  including repetitions. Require every swapped pair
  to stay in order once swapped. Then a discarded
  occurrence is dominated by a retained one in
  the same block, which also dominates anything
  outside it that the discarded one would remove.
  Surviving pairs inside that block preserve their
  order and the block is still on the same side
  of every outside item. So normalizing a block
  first preserves the final summary. This admits
  removal of distant duplicates while keeping the
  original order.
* In both cases the guarantee is about the learned
  summary on **any** input over its checked alphabet.
  Agreement with the teacher remains empirical.
  Independently check all cuts on short strings
  as well as positive and negative synthetic cases.

### Frozen comparison

Use the [same training panel and larger alphabet](traced-learning-local-changes.md#most-stack-list-answers-that-could-be-updated-needed-only-singletons)
as the earlier experiment, and reproduce the
training decisions and final comparison. Use
the original local learner first. On teachers
for which no local rule passed training, try
adjacent, then distant interactions. Select on
training prefixes alone. Compare the incremental
coverage of both and separately disallow swaps
or dropping atoms. Also measure either method by
itself. Retain rules only when all checks of
internal consistency hold. Extend a selected rule
by querying singles and pairs on the full alphabet
before checking longer answers. No switching
after failures there. Check every prefix including
patterned streams. Missing teacher answers count
against recovery. Report failures of the teacher
separately from real disagreements.

Predict an extra 5 points on sequence outputs for
at least one of the three populations, or on
integers beyond the local rule in at least two.
Require at least 95% confirmation among additional
proposals for a cost study. If there are gains,
compare against a small catalogue of fixed
ordering and duplicate-removal rules before
crediting discovery of an unfamiliar operation.
Check transfer across machines and whether a
useful law can be taught with fewer than all
pairwise questions. No dev or locked test.
Prefix `d28cx` under `checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Pairwise order recovers more programs on both machines

[Recovery plot](../reports/learning-value-20261221/learned-orders.png).
**Pairs let the learner move or remove items
inside an answer.** The largest gain came on
Python number sequences, from 8.57% to 20.00%.
No added proposal disagreed with an available
teacher answer. Stack list teachers sometimes
failed to return an answer. This measures reproduction
of older programs, independent of whether they
solve the original requests.

| Output | Local | Also adjacent | Also distant | Either | Precision of additional proposals |
|---|---:|---:|---:|---:|---:|
| Stack list | 44.23% | 49.36% | 50.64% | 50.64% | 41.67% |
| Python numbers to sequence | 8.57% | 17.14% | 20.00% | 20.00% | 100.00% |
| Python text to sequence | 41.84% | 49.65% | 51.77% | 51.77% | 100.00% |
| Stack integer | 31.45% | 39.52% | 39.52% | 39.52% | 100.00% |
| Python numbers to integer | 17.46% | 27.78% | 27.78% | 27.78% | 100.00% |
| Python text to integer | 39.06% | 42.19% | 42.19% | 42.19% | 100.00% |

* Use the earlier local rule first. Try the added
  learner only when the local one failed on training
  prefixes. The last column checks only the additions
  to that policy. For stack lists, missing teacher
  answers affect 58.33% of those additions. Leave
  them out of cost claims. The other populations
  pass the confirmation criterion.
* On stack lists, forbidding swaps leaves 48.08%
  and forbidding deletions leaves 46.15%. On
  Python number sequences the corresponding rates
  are 17.14% and 10.00%, on text 51.06% and
  42.55%. Deletion alone accounts for the gains
  on scalar outputs. The additional rules on
  their own recover 48.08%, 15.71% and 43.26%
  of sequence outputs and 10.48%, 10.32% and 7.81%
  of integer outputs in the same domain order.
* The wider alphabet still needs single and pair
  questions. It introduces no new choice of model.
  All additional proposals passed the internal
  grouping checks on the wider alphabet. Reproduced
  the earlier local training decisions and all
  its per-program outcomes. Compared both reduction
  orders on critical triples, checked all cuts on
  short strings and tested a separate implementation
  of the survivor calculation. Exhaustively checked
  the small two-symbol tables against explicit
  reductions through length five. No assertion
  that every future answer matches its teacher.
* See `d28cx-frozen.json`, `d28cx-results.json`,
  `d28cx.log`, `launch/d28cxlaw.py`,
  `launch/d28cxproof.py`, `launch/d28cxgrid.py`
  and the [local experiment](traced-learning-local-changes.md#most-stack-list-answers-that-could-be-updated-needed-only-singletons).
  2026-12-29 Pacific.

## Before checking whether a small catalogue explains the gain

A system can discover a sorting rule without being
told to sort. That does not imply the new procedure
earns a larger vocabulary. Could a library of
fixed choices plus the response on each singleton
recover the same programs? Include controls that
also allow the program to teach an intermediate
representation through these responses.

* Keep the local learner and its precedence. For
  its unanswered procedures, first try filtering
  empty singleton contributions, preserving or
  reversing input order, and sorting by input
  in either direction. Return the whole sequence,
  the first or last contribution, remove adjacent
  duplicates or retain only the first or last of
  each distinct key. Try in both original and
  reversed reading direction before ordering. For scalar teachers require
  exactly one remaining item. Also try comparing
  and deduplicating by the **output** of a single
  symbol, using ordinary order on numbers, text
  and recursively on sequences. No name, no
  reference to an operation's implementation.
* Use the same training examples. Choose the
  first consistent rule, with input keys before
  output keys. Extend it only with singleton
  responses. Use every previous evaluation
  prefix unchanged. Also check whether **any**
  training-consistent fixed rule explains each
  recovery after extending the alphabet. The
  latter is a hindsight ceiling. Report losses
  and gains on the same procedures, and whether
  the extra pair evidence recovers anything
  beyond even that ceiling.
* Predict the catalogue covers most of the extra
  confirmed procedures. Require at least 10% of
  the additional recoveries in any population
  to fall outside the ceiling to claim a reason
  beyond convenience to learn the order. If the
  catalogue suffices, check the cost of recovering
  arbitrary orders on a separate controlled
  family. Use the observed transfer to choose
  where to test execution costs. No dev or test.
  Prefix `d28cy`, 2026-12-29 Pacific.
