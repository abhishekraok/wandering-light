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
