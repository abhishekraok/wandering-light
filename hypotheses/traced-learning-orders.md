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

## Equal answers can hide different priorities

[Catalogue comparison](../reports/learning-value-20261221/ordering-inputs.png).
**Keep the distinction between the input and its
response.** For a Python procedure that squares
the maximum, both −3 and 3 give 9 in isolation.
Pairing each with 2 produces 4 and 9 respectively.
Treating singleton answers as the state destroys
exactly the information the learner needs. A
fixed ordering on the original inputs can keep it.

| Output | Fixed input keys | Also output keys | Any consistent fixed rule | Learned |
|---|---:|---:|---:|---:|
| Stack list | 48.72% | 48.72% | 48.72% | 50.64% |
| Python numbers to sequence | 27.14% | 27.14% | 27.14% | 20.00% |
| Python text to sequence | 45.39% | 49.65% | 52.48% | 51.77% |
| Stack integer | 39.52% | 40.32% | 40.32% | 39.52% |
| Python numbers to integer | 38.10% | 38.10% | 38.10% | 27.78% |
| Python text to integer | 42.19% | 42.19% | 42.19% | 42.19% |

* Each method keeps the earlier local learner
  where training accepted it. The fixed learner
  uses the first rule that passed training. The
  third column gives hindsight credit for any
  training-consistent catalogue rule. The extra
  Python number gains mostly involve an extremum
  followed by a transformation such as squaring,
  taking the magnitude or finding the bit length.
  On text sequences the fixed choice alone gained
  0.71 points and learning alone gained 2.84.
* **Stack list responses are the exception.**
  Some procedures move one group of items to the
  front while preserving their relative order,
  possibly after reversing traversal. These
  partitions account for 30.00% of the extra
  learned recoveries over local on stack lists.
  No fixed choice in the stated catalogue
  reproduces them. In every other population
  that share is 0.00%. A catalogue with a learned
  partition key could change this conclusion.
* Same teachers and test streams. The fixed rules
  require just singleton queries to extend the
  alphabet. See `d28cy-frozen.json`,
  `d28cy-results.json`, `d28cy.log` and
  `launch/d28cygrid.py`, `launch/d28cylib.py`.
  2026-12-29 Pacific.

## Before learning a hidden priority

Can the learner recover an extremum even if
it cannot directly observe the ordering? When
the two possible outputs differ we can tell
which item won. Otherwise the comparison is
hidden. [Bipartite sorting](https://arxiv.org/abs/2211.04601)
poses a related restriction when there are two
classes. Here infer the classes and all observable
comparisons from the teacher. Do not pass the
learner the natural order of its inputs.

1. For a teacher returning a scalar or a sequence,
   label each symbol by its singleton response.
   For this trial consider teachers with no empty
   response on a singleton. Require that every
   pair chooses one of its members and both orders
   agree. Between raw items with different labels
   add an edge from the losing item to the winner.
   Require acyclicity. Any topological order now
   respects all observed comparisons. Merge
   adjacent items with equal labels in that order.
   They need no distinction unless a third item
   of another label lies between them. Compute a
   summary as the maximum learned class and read
   out its label. This makes the learned operation
   associative for all inputs.
2. Keep all training decisions of the earlier
   local and pair rules. Try the new model on
   remaining teachers. Check every training
   prefix, then freeze the choice. Rebuild ranks
   from singleton and pair responses alone on
   the wider alphabet. Verify all relations,
   label changes, grouping and recovery on the
   same complete streams. Compare to a rule that
   requires one priority per distinct output,
   a random priority on the inputs and the
   [first consistent catalogue](#equal-answers-can-hide-different-priorities).
   Include a simple control which explicitly
   chooses the minimum or maximum **input** and
   returns its observed singleton response.
3. Add an independent controlled test. Randomly
   rename the inputs, vary the hidden order and
   coarsen the outputs. Include alternating
   labels, repeated blocks and randomly assigned
   labels. Verify on every pair and new longer
   sequences against a known priority, including
   a test with deliberately cyclic responses
   that must fail. Use arbitrary permutations to
   check that the learned comparisons survive
   changes to the names. No score on a new
   synthesis task.
4. Predict gains of at least 5 points on both
   Python number populations over the previous
   learner, with 95% confirmation of the additions.
   On these original populations expect the
   simple input control to explain most of the
   gain. Require full recovery on the controlled
   family, with a gap over that control and the
   visible-output model, before investigating
   the cost of learning hidden orders. The next
   question would be how few comparisons the
   learner needs. No dev or locked test. Prefix
   `d28cz`. 2026-12-29 Pacific.

## Hidden priorities distinguish two ways to return false

[The learned rule for lowercase text](../reports/learning-value-20261221/hidden-priority.png).
On the printable characters the learner discovered
the following order without seeing the original code.
A lowercase letter overrides punctuation. An uppercase
letter overrides both. Punctuation and uppercase
both return false on their own. **The summary must
distinguish them to predict a later answer.**
Taking the greater of two such summaries works
for arbitrary chunk boundaries. These classes
describe the tested alphabet only.

| Recovery after keeping earlier choices | Earlier | One level per output | Raw min or max | Inferred levels |
|---|---:|---:|---:|---:|
| Stack list | 50.64% | 50.64% | 50.64% | 50.64% |
| Python numbers to sequence | 20.00% | 20.00% | 25.71% | 25.71% |
| Python text to sequence | 51.77% | 51.77% | 51.77% | 53.90% |
| Stack integer | 39.52% | 39.52% | 40.32% | 40.32% |
| Python numbers to integer | 27.78% | 27.78% | 38.10% | 38.10% |
| Python text to integer | 42.19% | 42.19% | 42.19% | 42.19% |

* All additional proposals were confirmed. Each
  kept distinct states for some equal outputs.
  An arbitrary ordering added no recoveries. Every
  added numerical behavior was also recovered
  by keeping the natural minimum or maximum.
  The earlier larger catalogue still does better
  on Python number sequences at 27.14%. Its
  hindsight ceiling on text is 52.48%.
* On randomly renamed synthetic orders the learned
  operation achieved 100.00% in every family, the
  natural order in either direction and the random
  order 0.00%. The one-level-per-output learner
  recovered 100.00% with consecutive blocks of
  repeated labels, 0.00% on alternating labels and
  0.00% with random labels. Learned levels used
  12.50%, 100.00% and 87.27% respectively of the
  state needed to distinguish every input. This
  tests a known model class with full pair evidence.
* The learner repeatedly removes all current
  minima of the comparison graph together. They
  share an answer since different answers have a
  directed comparison. Any two successive groups
  differ in answer since removal of an earlier
  group has to release a later one. Consequently
  equal answers at different levels have some
  intervening level that distinguishes them. We
  checked level equivalence against all pair response
  profiles, rejection of a cyclic example, invariance
  to symbol order and combination across cuts.
  Preserved the previous selection on training.
* See `d28cz-frozen.json`, `d28cz-results.json`,
  `d28cz.log`, `launch/d28czgrid.py`,
  `launch/d28czlaw.py` and `launch/d28cztoy.py`.
  2026-12-29 Pacific.

## Before asking only comparisons that matter

Under the hidden priority model, can the learner
infer the same classes with fewer queries? For
each new symbol ask its singleton label. Compare
to representatives of levels with **other**
labels by binary search. At most two neighboring
levels could contain members on both sides of
the newcomer. Compare to all members of those
levels. Split the affected level if necessary,
insert the new item and merge adjacent equal
labels. Ignore levels of its own label in the
comparison. They cannot contain a distinction
that it exposes.

For a correct hidden order each adjacent pair
of final levels requires **every cross-comparison**
unless some prior information is available.
Choose arbitrary members of the lower and
upper levels. They can be made neighbors by
reordering within their levels, leaving all
answers unchanged. Swapping just those neighbors
then changes only their mutual comparison among
all singleton and pair questions. Thus omitting
it leaves ambiguity. Conversely the comparisons
between adjacent levels suffice by transitivity.
This gives a lower bound on the number of
queries for an exact learner using only singles
and pairs with known singleton labels. It can
be quadratic. This is a cost for identifying
behavior, even if many raw orders are equivalent.

* Compare ordered insertion with collecting every
  unordered pair of differently labeled symbols.
  Give both the singleton responses. Report
  comparisons as a fraction of that baseline,
  the mandatory fraction, and cost including
  singleton queries. Use independent random
  arrival orders and natural order separately.
  On the same recovered teachers, verify the
  learned levels against the full table. Also
  include the earlier teachers that fit the
  priority hypothesis on the small alphabet
  even if another rule already captured them.
  Freeze eligibility before the wide comparison.
  No learning from test streams.
* Reuse the synthetic families and permutations
  and vary alphabet size. Include consecutive
  blocks, alternating and random labels. Exhaust
  small orders and arrival patterns. Check the
  lower bound on each order and verify each
  mandatory comparison is actually asked.
  Distinguish correct identification under the
  model from detecting a departure. Flip a
  uniformly chosen differently labeled pair in
  both directions, keeping other responses.
  Count detection or disagreement, including
  whether a changed pair remained unqueried.
  The model has no guarantee on such a teacher.
* Require exact agreement on the model and at
  least 40% fewer pair queries on the random and
  alternating synthetic orders at width 64 and
  the verified numerical teachers. Compare query
  cost to a simple raw-order control that has
  extra prior information. Record elapsed and CPU
  costs separately before a claim of efficiency.
  No dev or locked test. Prefix `d28da`,
  2026-12-29 Pacific.
