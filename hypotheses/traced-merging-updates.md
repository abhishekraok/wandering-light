# Can separately learned updates handle mixtures neither learner saw?

## Before combining two local programs

[Learning an incremental rule from requested answers](traced-learning-changes-of-state.md#replaying-the-reusable-prefix-learner)
allows a program to handle new sequences over
a familiar alphabet. Suppose two installations
learned from different sets of symbols. Can we
merge their programs for sequences that cross
the boundary, **without replaying their data**?
[Combining search policies](traced-merging-skills.md)
does not have this requirement. Here each new
sequence may exercise a new interaction.

* Split the original ordered alphabet, integers
  from −50 to 50, into disjoint parts. Compare
  division by sign, parity and a matched random
  split. Repeat for the [irregular alphabet](traced-learning-changes-of-state.md#all-pairs-pass-on-a-range-where-longer-requests-fail)
  by rank, parity and a matched random split.
  Train on each side from scratch, using the
  public learner and the same [workload](traced-learning-changes-of-state.md#before-learning-directly-from-answers-that-were-requested)
  as before. Match the trained rules by teacher,
  with no access to the teacher code. Include
  the same full inventories of stack and Python
  number programs and fresh orders. Seed 68149265.
* Merge rules of the same operation by taking
  the union of their tables. A different operation
  or a refusal on either side precludes a merge.
  Keep the original specialists unchanged for
  unmixed inputs. Compare leaving mixed requests
  to the original program, and a joint learner
  starting from actual mixed answers at equal
  total initial histories. Verify local as well
  as combined rules. Report compatibility,
  correct coverage and any loss relative to
  joint practice.
* Test the merge alone and with new cross-checks.
  For every symbol choose a partner from the
  other part. Prefer a different nonempty
  contribution, then one that differs, then any
  partner. Ask the ordinary short and long
  reversed probes. Also test equal-cost random
  partners, and short checks alone. Compare
  calls and symbols **after** the two learners
  exist against the cost of a joint fit with
  fresh replies, and show the cost when the
  joint histories are needed anyway. Do not
  charge mixed validation to old specialists.
* Freeze all proposals before the independent
  stress audit. Check every ordered pair of
  symbols, including repeats in blocks of
  length 3, 8 and 16. Include random, constant,
  alternating and forced cross-boundary sequences
  through length 32. Require complete agreement
  including unavailability for any claim of a
  correct replacement on this panel. This is
  a test of a finite population, without a
  guarantee on arbitrary sequences.
* Expect sign and parity to expose more false
  mergers than a random split, with fewer errors
  after crossing the boundary deliberately.
  Seek 100% audited accuracy, at least 90% of
  the joint learner's correct coverage on each
  machine and lower cost in both queries and
  symbols than collecting fresh responses.
  Credit deliberate partners over random ones
  only on an actual difference. No timing, dev
  or solve claim. Prefix `d28ot`, evidence in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Matching local operations is insufficient on mixed inputs

![Verification after merging independently learned rules](../reports/learning-value-20261221/when-two-local-programs-meet.png)

**Check new interactions before trusting a
merged program.** On ordinary Python numbers
the local rules passed every test but only
90.00% of direct merges did. A short pair
and a long reversal across the boundary
cleared all observed failures on both
machines. Choosing a random partner on the
other side worked just as well.

| Accuracy among accepted rules | Joint fit | Direct merge | Short | Short and long | Joint successes retained |
|---|---:|---:|---:|---:|---:|
| Stack, ordinary | 100.00% | 97.01% | 100.00% | 100.00% | 94.20% |
| Stack, irregular | 97.87% | 98.14% | 98.14% | 100.00% | 95.65% |
| Python, ordinary | 100.00% | 90.00% | 100.00% | 100.00% | 90.00% |
| Python, irregular | 100.00% | 90.00% | 100.00% | 100.00% | 90.00% |

* **The earlier [finite audit](traced-learning-changes-of-state.md#replaying-the-reusable-prefix-learner)
  has a concrete limit.** The same public
  learner on fresh joint histories over the
  irregular stack alphabet accepted incorrect
  rules. Its correct coverage was still
  18.40%. Local fits over restricted alphabets
  failed too. On ordinary stack inputs 98.18%
  of left and 98.73% of right installations
  passed their own stress panels. Retaining
  them on unmixed traffic does not guarantee
  correct service.
* On ordinary stack inputs, among merges of
  independently correct local programs, 9.09%
  failed after splitting by sign. On Python
  numbers 23.08% failed after splitting by
  parity. No such failures on random splits.
  On the sign split the operation names matched
  on just 70.00% of jointly eligible Python
  procedures. A constant local answer can
  hide which operation was intended.
* With both specialists in hand the long and
  short checks used 6.09% to 6.56% of fresh
  joint calls and 11.61% to 12.30% of symbols.
  When joint histories were needed anyway,
  the corresponding shares of additional
  queries were 82.52% to 91.17% and 94.12%
  to 98.85%. The merged programs covered
  17.33% and 17.60% of the full stack inventory
  and 15.00% of Python in each setting.
* Used a common joint fit per order across
  splits. Matched total histories. Froze
  tables and decisions before checking the
  local ranges and the union separately on
  ordered repeated blocks and fresh streams,
  including forced crossings on the union.
  Compared against the original procedures.
  Tested final answers including refusals.
  No time or solve-rate claim.
* Registration `f292c2d6`. See
  `checkpoints/learning-value-20261221/`
  for `d28ot-frozen.json`, `d28ot.log`,
  `d28ot-results.json`, `d28otscore.log`,
  `d28ot-stack-irregular-review.json`,
  `launch/d28otgrid.py`, `launch/d28otscore.py`.
  2026-12-30 Pacific.

## Before merging the possible meanings of a rule

On a set where all contributions agree,
choosing the first element, the last or
an extreme can yield the same output.
Two local learners may pick different
operations and still admit a single exact
implementation.

**For the public update family on a fixed
finite ordered alphabet, agreement on
all singletons and pairs implies agreement
on every nonempty stream.** Singletons
determine the table. Distinct selectors
can agree on both orders of every pair
only for a constant table. Comparing a
selector and an accumulator on each repeated
symbol forces every contribution to be
zero or empty. The two concatenation orders
agree on every pair precisely when the
contributions commute. Adjacent swaps then
give equality on every length. The result
uses integer addition and tuple concatenation
and is about the learner's language, with
no assumption that a teacher is in it.

* Keep the same frozen local installations.
  Derive the set of all operations equivalent
  on each domain. Check it against exhaustive
  pair evaluation and validate the argument on
  small synthetic tables. Intersect the two
  sets. Test whether this recovers the jointly
  correct programs lost by name matching.
* For each nonempty intersection, use the
  joint table. While remaining operations
  disagree, ask the cross-domain ordered pair
  that separates the most pairs of currently
  possible operations. Eliminate any contradicting
  the reply, rejecting if none remain. Prefer
  the public order for ties. Compare using the
  first candidate without asking. As a control,
  infer just from singleton values without
  requiring equivalence to either specialist.
* Compare all proposals with and without
  the same short and long cross-checks,
  including the name-matched baseline.
  Check also requiring agreement on both
  specialists after learning from singletons.
  Charge every extra query. Freeze the choices
  before the same stress audit. Report exact
  preservation of the two local functions
  separately from agreement with the original
  on fresh queries.
* Expect at least 95% retention of the joint
  correct rules on both machines and improved
  retention over matching names. Require full
  stress accuracy after validation and lower
  query and symbol costs than learning afresh.
  If local ambiguity never needs resolution,
  prefer the simpler equivalence check. Test
  no dev or locked set. Prefix `d28ou`.
  2026-12-30 Pacific.

## Equivalent local rules recover every correct joint rule on this panel

![Comparing operation names and equivalent local programs](../reports/learning-value-20261221/merging-by-equivalence.png)

**Match what the rules do.** After independent
learning, allow each local program to choose
any [equivalent implementation](#before-merging-the-possible-meanings-of-a-rule).
Take one compatible with both. Then check
interactions between their two input sets.
This recovered 100% of the joint learner's
correct rules with 100% accuracy on the
mixed stress panel. On the split by sign,
Python retention rose from 70.00% to 100%.

| Joint successes retained after checks | Match names | Singleton tables | Equivalent rules | Correct coverage |
|---|---:|---:|---:|---:|
| Stack, ordinary | 94.20% | 95.65% | 100.00% | 18.40% |
| Stack, irregular | 95.65% | 97.10% | 100.00% | 18.40% |
| Python, ordinary | 90.00% | 100.00% | 100.00% | 16.67% |
| Python, irregular | 90.00% | 100.00% | 100.00% | 16.67% |

* **The simpler rule suffices.** Among pairs
  of installed rules, 4.17% to 4.20% of stack
  pairs and 9.09% of Python pairs allowed
  multiple names. None gave distinct merged
  predictions within the shared set of
  implementations. Asking distinguishing
  questions never changed the result. In
  contrast, keeping just singleton tables
  and asking about disagreements lost stack
  coverage, even when requiring preservation
  afterward.
* Equivalence preserves all local answers.
  It cannot establish that the whole program
  agrees with the teacher. Without validation,
  only 97.18% and 97.87% of stack merges and
  90.91% on Python passed the mixed audit.
  This is why the learner must test how the
  two input sets interact. Even passing the
  audit is finite evidence.
* With the local programs already available,
  validation took 6.70% to 6.93% of the
  calls and 12.77% to 13.01% of the symbols
  of fresh joint practice. If the caller
  needed the joint histories anyway, the
  shares of **additional** checks were
  90.77% to 96.62% of calls and 98.67%
  to 108.74% of symbols. No speed claim.
* Checked local equivalence against all
  pairs and exhaustively compared short
  sequences on small integer and tuple
  tables. Repeated the earlier audit with
  all new choices frozen and reproduced the
  name-matching controls. No dev or locked
  test. Registration `beb0348b`. See
  `checkpoints/learning-value-20261221/`
  for `d28ou.log`, `d28ou-frozen.json`,
  `d28ouscore.log`, `d28ou-results.json`,
  `launch/d28oucore.py`, `launch/d28ougrid.py`,
  `launch/d28ouscore.py` and `launch/d28otscore.py`.
  2026-12-30 Pacific.

## Before making exact local preservation reusable

Implement a small checked merge for the
[public learner](../experiments/traced_fragments/prefix_updates.py).
Accept nonempty, disjoint sets of ordered
symbols and preserve the old programs.
Decline on incompatible operations or
distinct ways to extend them to the union.
Keep the same seeded cross-checks. A single
teacher callback can answer a batch of tests.
A refusal or a mismatch rejects the merge.

* Compare with every frozen pair from the
  preceding result. Require identical decisions,
  probes, cost in calls and symbols, operations
  and tables. Check previous outputs and
  refusal on unknown symbols. Require agreement
  throughout the independent panel by matching
  the audited implementations. Test genuine
  global ambiguity, empty contributions, ordered
  selectors, summation, tuple concatenation,
  malformed replies and a teacher outside
  the family. No change to the original
  learner or to search.
* Include a runnable example. This is a
  reproducibility and correctness check.
  No speed or solve-rate claim. Prefix
  `d28ov`. 2026-12-30 Pacific.

## A reusable merge reproduces the frozen decisions

The [public function](../experiments/traced_fragments/merge_updates.py)
and [example](../docs/GUIDE.md#merge-rules-from-disjoint-input-sets)
are available separately from the learner.
All choices, refusals, queried histories,
call and symbol costs, operations and tables
matched the frozen study exactly. Checked
both alphabets on both machines. Each installed
program was identical to one that passed the
independent stress panel. That gives 100%
accuracy on that panel at 18.40% coverage
on stack and 16.67% on Python. This reuses
the previous audit.

* Checked the local outputs, unchanged parents
  and refusal on an unseen symbol. Added
  [tests](../tests/test_traced_merge_updates.py)
  for ambiguity, integer and tuple operations,
  exhaustive short streams on small tables and
  a wrong teacher prediction that escapes the
  probes. Finite probing cannot establish global
  correctness. This API spends quadratic work
  in the alphabet size to sample partners.
  No time or solve-rate claim.
* Registration `e7af571f`. See
  `checkpoints/learning-value-20261221/`
  for `d28ov.log`, `d28ov-results.json`
  and `launch/d28ovgrid.py`, using the frozen
  offers and reviews from the preceding study.
  2026-12-30 Pacific.

## Before extending a program to unfamiliar symbols

What if only **one** trained rule is available?
Suppose an existing procedure works on familiar
symbols and the next batch contains unfamiliar
ones. There are no histories or specialist for
the new range. Can the learner update its rule
at a cost proportional to the new symbols?

* Start with the public prefix learner on the
  old alphabet. For each installed procedure,
  ask about each new singleton. Consider the
  operations equivalent to the old rule on
  its entire alphabet. Collapse operations
  equivalent on the union. While interpretations
  still disagree, ask the pair separating the
  most of them, including pairs of new items.
  Eliminate incompatible proposals. This step
  cannot change old predictions. It costs fewer
  pair queries than the initial number of
  candidate operations.
* For each new symbol ask one short pair with
  a contrasting old partner and a reversal in
  blocks of length 16. Choose partners as in
  [the joint learner](traced-learning-changes-of-state.md#a-short-test-and-a-long-reversal-caught-the-false-updates).
  Compare a random old partner, checking both
  orders at both lengths, rechecking both old
  and new symbols with partners on the opposite
  side, and stopping after disambiguation.
  Include copying the old operation without
  disambiguation with and without checks.
  Count all queries including failures.
* Use fresh training streams and the same
  inventory on stack and Python numbers.
  Try ordinary, scaled and irregular alphabets.
  Withhold 12.5% rounded up by random choice
  or at the upper end. Separately withhold
  the upper half and the odd symbols. Use
  the same history budget as a fresh joint
  learner, with four orders. Seed 68154918.
  Measure incremental query and symbol cost
  after the old models exist, against both a
  fresh joint fit and its checks alone.
* Freeze offers before independent stress
  tests through length 32 as in the [mixed
  audit](#matching-local-operations-is-insufficient-on-mixed-inputs).
  Include refusals. On old alphabets at least
  test every ordered repeated pair at block
  widths 1, 3, 8 and 16 and ordinary, constant
  and alternating streams. Separate damage
  inherited from old proposals from failures
  that really require new symbols.
* Expect disambiguation to improve retention
  after a large change. For adoption require
  100% agreement for every installed program
  and at least 95% of the joint learner's
  correct coverage on each machine and
  alphabet, with lower query **and** symbol
  counts than just repeating its checks. Aim
  for a saving of at least 70% on each count
  at small changes. Require strictly better
  results to prefer directed over random
  partners. No time, solve, dev or test claim.
  Prefix `d28pl`. 2026-12-30 Pacific.

### Parity when every symbol is even

The scaled alphabet consists entirely of
multiples of four. For its parity split
withhold the items that were odd before
scaling. For the other alphabets use actual
parity. For the upper half split keep the
lower half rounded down. No runs yet.

## Unfamiliar symbols can break a locally correct update

![Checking new symbols without retraining](../reports/learning-value-20261221/asking-only-about-new-symbols.png)

**Keep the original teacher available.** Testing
only interactions across the old and new sets
with one partner per new symbol retained 100%
of the correct joint installations, at lower
cost than repeating the joint learner's checks.
It admitted incorrect stack rules too. Small
changes cleared the cost target but failed
the accuracy test on scaled inputs.

| Checked extensions | Passed audit | Correct coverage | Small change | Large change | Calls¹ | Symbols¹ |
|---|---:|---:|---:|---:|---:|---:|
| Stack, ordinary | 98.92% | 18.40% | 100.00% | 97.87% | 53.85% | 37.98% |
| Stack, scaled | 98.11% | 20.80% | 99.52% | 96.74% | 49.93% | 35.93% |
| Stack, irregular | 100.00% | 18.40% | 100.00% | 100.00% | 42.65% | 30.41% |
| Python, ordinary | 100.00% | 16.67% | 100.00% | 100.00% | 45.92% | 37.07% |
| Python, scaled | 100.00% | 26.67% | 100.00% | 100.00% | 39.24% | 31.98% |
| Python, irregular | 100.00% | 16.67% | 100.00% | 100.00% | 41.57% | 34.09% |

¹ Relative to extra checks when fresh joint
histories are needed anyway. Relative to
collecting the joint histories as well, the
cost ranged from 3.06% to 4.41% of calls and
3.97% to 5.61% of symbols. For small changes,
the most expensive case took 18.48% of checks
and 13.15% of symbols relative to checks alone.
The old fit is assumed available throughout.

* **New symbols can interact with one another.**
  On ordinary stack inputs, a teacher returned
  the empty list on negative symbols. On
  nonnegative singletons it returned that
  symbol. Concatenating the contributions
  survived every comparison to a negative
  symbol. On [1, 0] the program put zero
  first. The new learner kept the input order.
  A mixed stream could expose the same failure.
  Checking both orientations at both lengths
  missed it too. Copying the old operation
  and checking it instead lost correct rules,
  retaining 85.00% after large changes on
  ordinary Python inputs.
* On scaled stack, 0.24% of accepted rules
  inherited an observed error on old symbols
  and another 1.65% failed on mixed inputs.
  Even with correct old rules on the audit,
  acceptance accuracy was 98.35%. A separate
  failure first appeared in blocks of length
  16. Forcing checks from the old side too
  raised accuracy to 98.81% and took 116.82%
  of joint check calls and 106.69% of symbols.
  Choosing a random partner gave 97.88%
  against 98.11% with directed partners.
  On ordinary stack the contrast was 98.66%
  against 98.92%. These are small differences
  on the same inventory. All fresh joint fits
  passed this panel.
* The extension saw the old operation and its
  table, new singleton results, replies to
  distinguishing pairs and the checks. No
  training on audit replies. Inspected failure
  witnesses after freezing the decisions.
  Audit includes refusals. Finite tests give
  no proof beyond their inputs. No timing or
  solve claim. Registered `7d325d5c`, parity
  clarification `c4d7655d`. In
  `checkpoints/learning-value-20261221/`
  see `d28pl-frozen.json`, `d28pl-results.json`,
  `d28pl-stack-common-review.json`,
  `d28pl-stack-scaled-review.json`, `d28pl.log`,
  `d28plscore.log`, `launch/d28plcore.py`,
  `launch/d28plgrid.py`, `launch/d28plscore.py`
  and `launch/d28otgrid.py`. 2026-12-30 Pacific.

## Before testing pairs from the new range

An [incorrect extension](#unfamiliar-symbols-can-break-a-locally-correct-update)
passed cross checks when every old contribution
was empty. The old symbol in each pair hid
whether the order of two contributions mattered.
Can the proposed program tell us which inputs
will make the check meaningful?

* Use the original training and incremental
  disambiguation. For each new symbol take
  a partner from **either** range. Prefer an
  observable swap. The proposed operation
  gives different answers on (a,b) and
  (b,a). Then prefer different nonempty
  singleton values and a nearby input in
  sorted rank. Prefer the earlier partner in
  a tie. Never pair an item with itself. Test
  the short pair and the long reversed
  blocks. The same query and symbol budget
  as the previous extension. This protocol
  assumes ordered input symbols.
* Compare the original cross checks, a
  uniform partner from either side, a random
  order instead of rank as the final choice,
  and rank alone. Also try the same questions
  with long blocks in **both** orders at
  greater cost. A check of a transferred
  program is still just a test. No use of
  teacher internals or previous failures
  at inference.
* First rerun on the original frozen
  candidate rules and audited panels. Then
  collect new answers with the same teachers
  and fresh orders over multiples of three,
  multiples of five and an irregular draw
  without replacement from [−300,300],
  including zero. Keep the same domain size,
  holdouts, histories and audit. Parity is
  unambiguous on these new domains. Seed
  68157495. Evaluate old and joint rules
  independently and distinguish errors
  already present in the old program.
* Expect interactions within new values to
  account for the largest gain when the
  upper half arrives together. Require 100%
  accuracy among accepted rules on **fresh**
  audits with at least 95% of joint correct
  coverage, and at least 70% saving in
  calls and symbols against the checks of
  a fresh joint fit for small changes. Show
  old errors even on a successful repeat.
  Credit observed swaps only if the method
  beats rank alone and random partners in
  detection with no loss in correct coverage.
  No timing, dev, solve or test claim.
  Prefix `d28po`. 2026-12-30 Pacific.

## An update can preserve an error no new pair reveals

![Checking extensions with different partners](../reports/learning-value-20261221/extending-with-observable-pairs.png)

**Preservation is not enough.** On fresh
alphabets, every tested choice of partner
kept 100% of correct joint fits. Prefer a
partner for which the proposed program
predicts a visible effect of swapping, then
a nearby input. This took at most 18.52% of
teacher calls and 13.28% of symbols for
small expansions, relative to checks after
a new joint fit. It missed errors in every
fresh stack panel. In each small expansion
failure the rule already failed on old inputs.

| Fresh stack alphabets | Joint | Old partner | Any random | Nearest | Swap, near | Swap, random |
|---|---:|---:|---:|---:|---:|---:|
| Multiples of three | 100.00% | 96.97% | 98.21% | 96.24% | 97.71% | 98.71% |
| Multiples of five | 96.00% | 94.12% | 94.58% | 94.12% | 94.12% | 95.05% |
| Irregular with zero | 100.00% | 99.22% | 98.71% | 97.96% | 98.21% | 98.71% |

The table gives accuracy among accepted
programs, all expansion sizes. Python integer
routines gave 100.00% for every column.
Correct coverage across all routines was
19.20% on stack and 16.67% on Python for
the fresh alphabets.

* Allowing a new partner helped sometimes.
  On original stack inputs a random tie break
  after preferring visible swaps reached
  100% against 98.92% for the old checks.
  Choosing the nearest such partner got
  97.87%. Neither choice reached 100%
  consistently. Making the short check as long
  as the other check changed no accuracy in
  the table and raised the symbol bill for
  large expansions on multiples of five from
  60.72% to 112.67% of joint checks.
* **The joint fit can fail too.** A stack
  rule predicted the first item. On a stream
  alternating 5 and 160 for 32 positions,
  the teacher returned 160. Replayed this
  after the audit, along with an extension
  that returned [−250, 5] where the teacher
  gave [5, −250]. At the larger expansion on
  multiples of five, 7.69% of accepted swap
  rules with nearby partners failed on mixed
  inputs despite passing on old symbols.
  A whole-stream check can reveal something
  that checking pairs in blocks cannot.
* Registration `b2c04314`. Reused the audit
  for identical programs on the original
  alphabets after reproducing their old
  decisions and costs. Independently graded
  the fresh alphabets after freezing. These
  are new inputs for the same teachers.
  No measured speed or solve claim. In
  `checkpoints/learning-value-20261221/`
  see `d28po-frozen.json`, `d28po-results.json`,
  `d28po-stack-fifth-review.json`, `d28po.log`,
  `d28poscore.log`, `launch/d28pogrid.py`,
  `launch/d28poscore.py` and
  `launch/d28plgrid.py`. 2026-12-30 Pacific.
