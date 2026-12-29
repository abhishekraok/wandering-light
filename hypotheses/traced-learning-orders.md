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

## Binary insertion leaves no saving on the text procedures

[Question cost](../reports/learning-value-20261221/priority-questions.png).
**There is an information bottleneck for pair
questions.** Insertion recovered the original
priority exactly while asking 13.18% of informative
pairs on the Python number routines. For text,
every unlike pair crossed adjacent levels. Even
a learner that guessed the correct order would
need all those comparisons to establish it with
only pair questions and no prior about the order.

| Eligible teacher | Required | Random arrival | Natural arrival | Including singles |
|---|---:|---:|---:|---:|
| Stack | 2.18% | 10.89% | 9.89% | 12.67% |
| Python numbers | 4.81% | 13.18% | 12.49% | 15.02% |
| Python text | 100.00% | 100.00% | 100.00% | 100.00% |
| Renamed blocks | 25.00% | 29.66% | 29.72% | 32.08% |
| Alternating labels | 6.15% | 28.80% | 28.97% | 32.99% |
| Random labels | 4.08% | 16.97% | 16.92% | 19.88% |

* Shares of all differently labeled unordered
  pairs, pooling queries. Last column includes
  singletons in both numerators and baselines for
  shuffled arrivals. The renamed families here
  have width 64. For random labels the pair cost
  fell from 41.88% at width 16 to 7.46% at 192.
  For the extra recoveries among Python number
  teachers alone the pair cost was 15.46%.
* Included every nonconstant priority found on
  the short training panel, even when an older
  method already solved that procedure. Checked
  every wide pair before simulating question
  counts. Separately checked the learned priorities
  themselves on all earlier test streams. All
  eligible procedures transferred, including
  lowercase with punctuation below lowercase
  below uppercase. With the **correct** natural
  direction given, no pair questions are needed
  for 92.31% of stack, 100.00% of Python number
  and 14.29% of text teachers. That comparison
  uses additional information.
* Each insertion locates the boundary on one
  representative per other-label level using
  binary search. Only the closest levels in
  that subsequence can split. Verified that
  every required pair was queried. Exhausted
  label patterns up to renaming and every arrival
  order through width five, including the
  neighboring swaps used in the lower bound.
* A changed answer between adjacent levels gives
  another valid priority. Conditioning on the
  other flips, 92.94% of corruptions went unasked
  on Python numbers, 87.74% on random labels at
  width 64. The learner rejected 0.00% and 0.27%
  respectively. The remainder induced an incorrect
  order without rejection. Independent validation
  is essential when the teacher's form is unknown.
  This is a query result only.
* See `d28da-frozen.json`, `d28da-results.json`,
  `d28dav-results.json` and `launch/d28dainsert.py`,
  `launch/d28dacheck.py`, `launch/d28dagrid.py`,
  `launch/d28daheld.py`. 2026-12-29 Pacific.

## Before asking a program about a group

Can the learner change what it asks? One teacher
call can prove that a letter outweighs **every**
punctuation mark. If a question contains one item
of label A and several of other labels, an answer
of A identifies the winner unambiguously.

For a fixed priority, call the successive level
sizes from low to high b₁, b₂, … . With queries of
at most w distinct symbols, w ≥ 2, a lower bound
given all singleton responses is

    sum over i of bᵢ₊₁ × ceil(bᵢ / (w − 1)).

For each neighboring exchange in the earlier proof,
a question that can change answer must contain
both symbols, no symbol at a higher level, and
no other symbol in the upper level. It can cover
only one such upper member and at most w − 1
members of its neighboring lower level. Once the
order is known these checks suffice to certify
it under the model. They establish every adjacent
inequality. Transitivity fixes the others between
levels. This is a certificate size. Finding the order can
cost more.

* Learn the top level, remove it and repeat.
  Compare each candidate with groups of items
  having a different response. Stop at the first
  loss. After a win against every group, only
  candidates with its label need consideration.
  Compare to insertion and all unlike pairs. Count
  distinct calls and total input symbols, charging
  singletons to every method. Use widths 4, 16
  and 32 and the full alphabet. Keep random orders
  independent of the answer. Include the cost of
  rejected candidates and record missing responses.
* Verify full identification under the model on
  the same controlled families and sizes and check
  all mandatory exchanges on small instances.
  On the original numerical and text teachers
  actually execute the proposed questions.
  Require the same priorities on all wide pairs
  and the earlier prefix tests for a confirmed
  recovery. Try the real procedures first with
  width 16. Then compare the widths above. Treat
  unavailable teacher responses as failed discovery.
* Predict at least 70% fewer questions with
  width 16 versus insertion on the text teachers
  with full recovery and no increase in symbol
  work. Expect losses on alternating labels.
  If so, seek a strategy that switches when
  levels are small. Count choice and discovery
  before recommending a faster implementation.
  No dev or locked test. Prefix `d28db`.
  2026-12-29 Pacific.

## A group question helps most where pairs cannot save work

[Calls and input cost](../reports/learning-value-20261221/questions-in-groups.png).
**On the Python text routines, a question of up
to 16 symbols saves 87.36% of calls and 40.29% of
input symbols over insertion.** This is the same
workload on which every unlike pair was necessary.
The strategy is costly on numbers. Proving that
one item wins clears a group, but finding that
it loses still leaves the winner to discover.

| Relative to insertion, including singletons | Certificate, width 16 | Calls, width 16 | Symbols, width 16 | Calls, unrestricted |
|---|---:|---:|---:|---:|
| Stack | 30.87% | 214.94% | 1636.47% | 396.65% |
| Python numbers | 28.31% | 169.90% | 1263.97% | 293.71% |
| Python text | 11.79% | 12.64% | 59.71% | 7.82% |
| Renamed blocks | 20.15% | 40.41% | 212.63% | 24.40% |
| Alternating | 35.39% | 247.40% | 1788.98% | 316.30% |
| Random labels | 34.95% | 191.98% | 1416.81% | 267.16% |

* Every method recovered the same levels at all
  widths. For text at width 4 the cost was
  38.19% of calls and 69.31% of input symbols.
  At width 32 it was 9.43% and 61.49%. The cost
  of searching for winners matters. Even on the
  renamed blocks at alphabet size 64, an apparent
  win in calls loses if work scales with input
  length. All synthetic rows here use that size.
  We used a single shuffled arrival on each smaller
  and larger synthetic instance, and the earlier
  repeat set for the main comparison.
* For real procedures we executed the adaptive
  queries. Reused identical transcript entries
  between simulated repetitions for the same
  procedure, counting each policy's own distinct
  calls. All observed group answers matched
  the prior ordering, all teachers supplied
  answers, and all wide pairs and longer test
  prefixes agreed. Checked every required exchange
  through width five and on the actual teachers.
  This establishes question costs only.
* The first comparison stopped because reproducing
  the arrival seeds omitted a random draw for a
  corrupt comparison between shuffles. Restoring
  that draw reproduced the insertion bill of
  every real procedure. See `d28db-actual.json`,
  `d28db-results.json`, `d28db.log`, `d28dbfix.log`,
  `launch/d28dbgrid.py`, `launch/d28dbprogram.py`
  and `launch/d28dbstudies.py`.
  2026-12-29 Pacific.

## Before using early comparisons to choose what to ask

Grouping wins on text and loses on alternating
labels. **Both can have just two possible answers.**
Ask whether the comparison structure observed so
far can distinguish them. Use only responses and
the cost of discovering the order. No teacher
identity, code or final order as input.

* Get all singleton answers. A candidate requiring
  every unlike pair has at most two distinct
  labels. With more than two, the lowest, middle
  and highest distinct labels would include a
  nonadjacent unlike pair. Stay with insertion.
  With two labels, use insertion on an initial
  sample of 16 in the arrival order. Count how
  many of the unlike pairs are mandatory there.
  If all are mandatory, including the case with
  no unlike sample pairs, switch to finding
  winning groups, width 16. Otherwise continue
  insertion from that state. Count the cost
  of the sample exactly once. Also test a smaller
  sample of 8. A late distinction could still
  invalidate the forecast.
* Compare with always using insertion, always
  using groups, and choosing groups whenever
  the singleton response set has only two labels.
  Use the identical procedures and shuffled
  arrivals of the preceding study. Reuse the
  checked transcripts for a cost analysis. Check
  exact query counts including any duplicates,
  total symbols, and identity of the learned
  state. For the smaller and larger synthetic
  sizes keep the same single shuffle per instance.
  Also vary the number of switches between two
  labels at fixed alphabet size and balanced
  label frequencies. Test the transition from
  a single divide to many switches.
* Predict at least 70% fewer calls than insertion
  on text with fewer symbols, no more than 5%
  extra of either cost on both numerical workloads
  and on the alternating synthetic orders at width
  64. Require full recovery and a gain over label
  count alone on alternating labels. Report losses
  near the switching point. Check wall time and CPU
  separately if these pass. No dev or locked test.
  Prefix `d28dc`, 2026-12-29 Pacific.

## Early comparisons reveal when to ask about a group

[Query comparison](../reports/learning-value-20261221/choosing-group-questions.png).
**Use the longer pilot for the timing test.** After
paying for the sample, the choice saved 84.80% of
calls and 37.66% of input symbols on text. The
numerical procedures continued with pair insertion
at its original query cost. Every choice produced
the same hidden levels.

| Cost vs insertion | Calls by label count | Calls, short pilot | Calls, long pilot | Symbols, long pilot |
|---|---:|---:|---:|---:|
| Stack | 100.00% | 100.00% | 100.00% | 100.00% |
| Python numbers | 104.07% | 100.99% | 100.00% | 100.00% |
| Python text | 12.64% | 13.24% | 15.20% | 62.34% |
| Two balanced levels | 14.79% | 16.10% | 20.39% | 62.51% |
| Four balanced levels | 24.72% | 78.33% | 98.66% | 100.31% |
| Alternating labels | 247.40% | 128.32% | 100.34% | 104.09% |

* All synthetic rows above use two possible
  responses and alphabet size 64. With just two
  labels, every unlike pair is required exactly
  when there are at most three levels. On the
  alternating family the longer pilot inferred
  this incorrectly 0.26% of the time, the shorter
  one 19.27%. The shorter one spent 423.72% as
  many symbols as insertion. At four levels
  the longer pilot almost always missed a large
  call saving, avoiding a 6.66% symbol penalty.
  On the renamed blocks with more labels staying
  with insertion gives up a 59.59% reduction
  in calls but avoids 112.63% extra symbols.
* The pilot costs use the verified orders and
  the earlier group search. Replayed the pilot
  prefix, checked inclusion in the insertion
  transcript and counted identical questions
  only once when switching. Matched the stored
  charges of each group search used by the pilot.
  Prior training examples and question planning
  time are outside these counts. See
  `d28dc-results.json`, `d28dc.log` and
  `launch/d28dcgrid.py`. 2026-12-29 Pacific.

## Before timing discovery with real questions

Is it faster to identify the priority from a
small number of adaptively chosen queries, or
to execute a large batch? A fast teacher may
make the cost of planning dominant.

* Reuse the eligible procedures and larger
  alphabets. The workload is to identify **each
  priority** when the teacher is already known
  to fit this model. Charge singleton calls,
  comparisons, construction and any pilot.
  Check every level and its label against a
  separately computed table. Include the earlier
  longer answers in the independent check.
  Do not claim a gain at detecting the model
  class or accelerating the original searches.
* Compare the long pilot with pair insertion,
  choosing by singleton label count alone, and
  one batch of every unordered unlike pair
  after asking all singletons. Supply responses
  in both directions to the batch estimator
  and charge only for the one orientation.
  Use the same native stack or Python teachers
  as before, in one process per timed cell.
  Use one batch for singletons everywhere and
  individual adaptive calls. No reusing answers
  between methods or procedures. Match the
  shuffled arrivals in the preceding comparison
  and verify the call and symbol charges. Rotate
  timing order across applications. Measure CPU
  and monotonic elapsed within a warm worker.
  Separately report call, symbol and cost shares.
* Require exact outputs and at least 20% less
  CPU and elapsed than both insertion and the
  batch on text, with less than 5% overhead
  versus insertion on the other populations.
  Compare to choosing by label count before
  crediting the pilot with a speed advantage.
  If the batch wins, try choosing the questions
  in batches before considering a public method.
  If the adaptive algorithm wins, check the
  cost of using the answers as well as learning
  them. No dev or locked test. Prefix `d28dd`,
  2026-12-29 Pacific.

## Choosing questions beats a batch on text

[Live timing](../reports/learning-value-20261221/priority-discovery-time.png).
**The pilot saved 58.29% of elapsed time over a
batch on text.** Choosing by label count alone
saved a further 25.60% there. On the numerical
routines the longer pilot stayed within 1% of
insertion and cost less than either full batch.
There is no clear overall timing win over
counting labels.

| Teacher | Method | Calls | Symbols | CPU | Elapsed |
|---|---|---:|---:|---:|---:|
| Text | Batch | 100.00% | 100.00% | 26.36% | 26.36% |
| | Label count | 12.64% | 59.71% | 8.19% | 8.18% |
| | Pilot | 15.20% | 62.34% | 11.00% | 10.99% |
| Numbers | Batch | 665.91% | 708.88% | 110.17% | 110.17% |
| | Label count | 104.07% | 147.16% | 104.25% | 104.23% |
| | Pilot | 100.00% | 100.00% | 99.13% | 99.12% |
| Stack | Batch | 788.99% | 848.07% | 361.15% | 361.31% |
| | Label count | 100.00% | 100.00% | 99.67% | 99.69% |
| | Pilot | 100.00% | 100.00% | 100.20% | 100.22% |

* Shares of pair insertion on the same workloads.
  Time uses medians across rotated fresh workers
  with warm teachers. Calls count individual
  questions, including singletons even in batches.
  Summing the three workload medians, the pilot
  saved 47.51% CPU and 47.52% elapsed over the
  batch but only 0.80% CPU and 0.78% elapsed
  over label count.
* Every worker returned the same levels and
  labels as the independent full ordered table.
  Checked those levels on all earlier long
  prefixes. Every question and symbol bill
  matched the prior cost analysis. The costs
  here cover discovery once the class of
  procedures is known. Detecting the class and
  using the result are separate questions.
* See `d28dd-results.json`, `d28dd.log`,
  `launch/d28ddcell.py` and `launch/d28ddgrid.py`.
  2026-12-29 Pacific.

## Before paying to learn and use the order

Does an invented summary pay for itself in a
complete job? The earlier comparison assumed a
priority exists. Keep that assumption and the
same eligible teachers. This time charge the
cost of choosing between learning an order,
using familiar order and executing directly.

* Each job receives streams of length 16 from
  the wider alphabet and asks for every prefix.
  Separately ask only for the final answer.
  Use independent new streams. Test a short job
  of 64 streams and a longer one with eight
  such requests in sequence. A request can run
  as one batch. Provide the same input tuples.
  Include forming prefixes when needed, and
  return the same flat answer list. No discovering
  across teachers or sharing work across methods.
* Compare the warm batched teacher with learning
  by the longer pilot. Try a cheaper learner
  that queries singleton responses and picks
  natural minimum or maximum of the **inputs**,
  returning the response to the winning item.
  Finally try that simple learner first and ask
  about hidden comparisons only if it fails.
  Each learner also pays for a separate validation
  batch of random pairs and longer strings, common
  to both learning steps. Use the original teacher
  when validation rejects every model. Report any
  false acceptance, discarded answer or missing
  response. Verify all outputs against direct
  execution outside timing.
* Use fresh workers, rotate order and include
  all training and checking against the validation
  batch once per job. Compare median CPU and
  elapsed times with startup and steady execution
  separated. Require exact answers and at least
  15% savings against both direct and the natural
  control on one long workload to credit learning
  a hidden priority. Report losses on the short
  and final-only jobs. If this passes, test which
  teachers to try without the prior selection.
  No dev or locked test. Prefix `d28de`,
  2026-12-29 Pacific.

## Learning pays for repeated prefix requests

[Job comparison](../reports/learning-value-20261221/paying-for-a-priority.png).
**Try the natural order first. Learn a hidden
order only when it fails validation.** On the
longer prefix job this saved 73.84% CPU and
73.87% elapsed over natural order alone on text,
and 62.25% CPU and 62.28% elapsed on stack.
These savings depend on preselecting teachers
known to have an order. Every answer matched
direct execution. No responses were missing.

| Job | Natural alone | Learned alone | Combined CPU | Combined elapsed | Short combined elapsed |
|---|---:|---:|---:|---:|---:|
| Text prefixes | 99.37% | 26.45% | 25.99% | 25.97% | 164.32% |
| Number prefixes | 5.65% | 78.95% | 5.64% | 5.61% | 32.46% |
| Stack prefixes | 10.38% | 11.50% | 3.92% | 3.91% | 33.73% |
| Text final | 208.54% | 409.14% | 392.82% | 394.59% | 3137.62% |
| Numbers final | 52.46% | 903.80% | 52.13% | 52.04% | 323.64% |
| Stack final | 35.92% | 118.22% | 36.83% | 36.89% | 312.28% |

* Median time relative to batched direct
  execution. The first two columns are elapsed.
  All but the last column are the longer jobs.
  Each short job serves the first 12.50% of
  requests and pays the full learning cost.
  For combined learning, steady execution alone
  on prefixes took 1.60% of direct time on text,
  2.16% on numbers and 0.26% on stack. On text
  the one-time cost consumed 24.36% of the entire
  longer direct prefix job and 369.19% of the
  corresponding final-only job.
* The validation batch checked pairs and complete
  streams of length 16 before choosing any model.
  The combined learner used native minimum or
  maximum on 14.29% of text, 100.00% of number
  and 92.31% of stack routines. **The extra stack
  gain is fragile.** Its source squares each
  item before taking the maximum. Natural
  order on the singleton **output** could already
  express that. Include it in the next control.
* Worker startup, native builds, generating
  caller inputs and the audit are outside timing.
  Inside timing the direct teacher includes its
  input and output conversion. All procedures see
  the same tuple interface. Compared digests of
  every returned list. See `d28de-results.json`,
  `d28de.log`, `launch/d28decell.py` and
  `launch/d28degrid.py`. 2026-12-29 Pacific.

## Before offering priorities to every procedure

How much of the advantage survives when the
learner must decide which teachers it can
replace? Offer the learner each procedure in
the original population from search, including
partial procedures. Withhold prior test results,
teacher names, code, eligibility and discovery
tables.

* First look for a counterexample to an order.
  Ask about random pairs, their reversals and
  the corresponding singletons. Reject if a
  singleton is unavailable or empty, if both
  directions disagree or if neither response
  wins. Otherwise query the rest of the
  alphabet. Exclude constant singleton
  responses. Test natural minimum and maximum
  on the **inputs**, then the corresponding
  choices on the **singleton responses**. Only
  when both fail, try the longer pilot. Reuse
  answers within the learner. Reject on a
  missing or inconsistent response. Require
  agreement with the initial evidence and an
  independent random validation batch of pairs
  and long streams. Record each question.
* Freeze decisions before auditing. Use fresh
  wider-alphabet streams, including long runs
  of equal or alternating items. Compare every
  prefix and every ordered pair. Include
  attempted replacements that fail these checks.
  Record missing answers separately. Compare
  coverage to the previous preselected panel
  without using it in the choice. Require full
  agreement and a hidden-order gain of at least
  1 percentage point above input and output
  order on any full population to pursue live
  timing there. Compare against the direct
  procedure and simpler choice, charging all
  failures. Otherwise retain the model as a
  controlled example and return to learning
  for synthesis. No dev or test. Prefix
  `d28df`, 2026-12-29 Pacific.

## Random validation confuses counting with presence

[Audit](../reports/learning-value-20261221/counter-or-presence.png).
**Keep the model as a controlled example.**
Offering it to the whole library recovers all
the earlier successes. But the shortcut based on
the response to a single item also accepts some
wrong rules. All such errors count the occurrences
of a particular symbol. A maximum of singleton
indicators can only tell whether it occurs at all.
Repeating that symbol would expose the difference.

| Population | Proposed | Confirmed among proposals | Confirmed from input | Additional from output | Additional hidden |
|---|---:|---:|---:|---:|---:|
| Stack | 5.00% | 92.86% | 4.29% | 0.36% | 0.00% |
| Python numbers | 17.35% | 100.00% | 17.35% | 0.00% | 0.00% |
| Python text | 9.27% | 73.68% | 0.98% | 4.39% | 1.46% |

* The last three columns use all procedures as
  denominator. On stack, order on the response
  explains the remaining gain on the selected
  procedures. On text, the hidden priorities
  for lowercase and uppercase still add coverage.
  Only those added rules needed to split an
  output into multiple levels. The text and stack
  comparisons miss the full-agreement requirement.
  Stop before timing the full population.
* The screen and discovery together used 0.65%,
  0.88% and 1.13% as many questions respectively
  as asking every singleton and ordered pair.
  These are query costs. Procedures that were
  eventually offered a replacement accounted for
  25.24%, 65.34% and 32.98% of the questions.
  Checked all proposals against every pair and
  fresh ordinary and patterned streams. No
  missing answers in those audits. The accidental
  matches were all new acceptances. An obvious
  next diagnostic in other applications is to
  repeat a rare event deliberately.
* See `d28df-frozen.json`, `d28df-results.json`,
  `d28df.log`, `launch/d28dflaw.py` and
  `launch/d28dfgrid.py`. 2026-12-29 Pacific.
