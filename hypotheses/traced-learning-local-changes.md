# Can a learner update a long answer by comparing short ones?

## Before learning updates from overlaps

**Ask an old program about single items and neighboring
pairs.** Can the learner answer for a whole input
without any more help? A program learned through search
can generate this data even when nobody knows whether
it solved its original problem. Learning to compute its
behavior is a separate objective from passing a new
synthesis task.

Suppose the output for the sequence so far is a list,
the last input is `a` and the next input is `b`.
Compare the old program's answers to `[a]` and `[a,b]`.
Cross out their common prefix. If the first remainder
is a suffix of the running answer, delete it and append
the second remainder. Otherwise this model has failed.
Try the reverse direction too, using the other end
of the output. For a scalar, add the answer for the
pair and subtract the answer for the overlap. For
example, a procedure taking consecutive differences
has an empty answer on a singleton and its answer on
a pair tells us exactly what to append.

The motivation comes from
[local string functions](https://www.jeffreyheinz.net/classes/25S/637/materials/Lambert-Heinz-2023-ACISLF.pdf)
and [learning transducers](https://grfia.dlsi.ua.es/repositori/grfia/pubs/107/transducer%20learning.pdf).
For a function whose output is an opening, one
contribution per neighboring pair and a closing, the
opening depends only on the first item, and the closing
only on the last. The short and long computations end
with the same closing. Both replace it by the same
pair contribution followed by the new closing. Any
extra common prefix that gets crossed out leaves the
edit unchanged. This is a sufficient condition.
A test on finite inputs cannot certify this property.

### What to measure

* Use the ungraded [stack inventory](traced-learning-updates.md)
  from 25k practice. Keep its distinct varying list
  outputs as well as integer outputs. List elements
  can themselves be lists. Use the same coverage
  rule and representatives. Compare to first
  submissions from the [Python chains](traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too).
  As in that study, include intermediate steps from
  submissions. Add every prefix returning lists,
  tuples, strings or bytes. Preserve the type of the
  output. Filter and deduplicate within input domain
  on the same practice panel. Keep partial functions
  in the denominator. No hidden checks or reference
  programs during learning.
* Consider literal concatenation of singleton outputs
  in either order or their sum. Include keeping only
  the first or last as trivial controls. Next learn
  an edit per new symbol, from comparing `[b]` to
  `[b,b]`. Finally allow the previous item to matter
  by comparing `[a]` with `[a,b]`. Pick the first
  rule passing its training checks, simplest first.
  Fit without inspecting the instructor's code. Check
  every transition on a small alphabet and train on
  streams over that alphabet. Freeze before evaluation.
  Unsupported results or a failed suffix test reject
  a rule. Separate the value of the larger table and
  of allowing changes at the other end.
* Evaluate on fresh streams on the small alphabet,
  then extend the tables with the **same frozen rule**
  using short queries on a wider alphabet. Include
  all integers from −50 to 50 or the printable
  characters from the earlier evaluation. Make these
  tables before seeing test answers. Check ordinary
  streams of length 16, constant and alternating
  streams of length 32, including every prefix.
  Require full agreement. Count any missing teacher
  answer as failure. Score every procedure, also
  show confirmation among proposals. Record queries
  for table construction separately. Count a distinct
  input only once per teacher. A short table may
  answer the shortest prefixes directly.
* Expect the changes to matter most on sequences.
  Require at least five points beyond direct singleton
  controls on stack list outputs and on one Python
  sequence group after extension, including the
  patterned inputs. Look for at least two points
  beyond using only the new symbol to justify the
  full table. Estimate the cost of the additional
  queries. Only consider adoption after measuring a
  live workload including discovery. No dev or test.

Prefix `wxs` in `checkpoints/learning-value-20261221/`
in the main checkout. 2026-12-27 Pacific.

## Most stack list answers that could be updated needed only singletons

**Neighboring pairs helped on text. They were rarely
needed elsewhere.** Comparing the output on a new
symbol with the output on two copies already captured
every extra confirmed scalar update. That also
accounted for the entire gain on stack lists. Keep
the small table for this workload.

| Original input and output | Direct | Also repeated symbol | All, end edits only | All, either end | Confirmed among final proposals |
|---|---:|---:|---:|---:|---:|
| Stack to list | 41.67% | 44.23% | 39.74% | 44.23% | 97.18% |
| Python numbers to sequence | 4.29% | 7.14% | 2.86% | 8.57% | 100.00% |
| Python text to sequence | 33.33% | 37.59% | 31.91% | 41.84% | 100.00% |
| Stack to integer | 22.58% | 31.45% | 31.45% | 31.45% | 100.00% |
| Python numbers to integer | 6.35% | 17.46% | 17.46% | 17.46% | 100.00% |
| Python text to integer | 21.88% | 39.06% | 39.06% | 39.06% | 100.00% |

* Direct includes first or last alone and concatenation
  in either order, or addition. The end-only comparison
  excludes prepending even in the direct control.
  Every recovery passed **every prefix** in all four
  panels. The lost stack list answers were unavailable
  on patterned sequences at length 32. No disagreement
  on ordinary streams at either alphabet size. Across
  all stack list routines, 26.92% of the teachers had
  unavailable answers on some tests.
* Examples in Python include dropping the first item
  with the repeated-symbol rule, and dropping the
  first item of a reversed list with the pair rule.
  In the latter, prepend the previous input when the
  next one arrives. The text rule for title case
  depends on what preceded the new character.
* The table training panel covered all pairs as well
  as every prefix of practice streams over a small
  alphabet. This is **separate** from identifying
  the eligible procedures. Extending only selected
  tables to the full alphabet raised the question
  cost on sequence outputs by the following amounts.
  The reference bill is distinct test inputs, once
  per original procedure. These are question counts
  expressed as percentages, with no time claim.

| Sequence outputs | Small training panel | Extension without pairs | Extension with pairs |
|---|---:|---:|---:|
| Stack | 10.33% | 0.76% | 1.95% |
| Python numbers | 10.41% | 0.16% | 2.82% |
| Python text | 10.61% | 0.64% | 7.77% |

Stack eligibility and all scalar Python identities
matched the earlier inventories. The Python sequence
comparison treats the outer result type as fixed per
chain and preserves nested item types. See
`launch/wxsbase.py`, `launch/wxs.py`,
`launch/wxscheck.py`, `wxs-frozen.json`,
`wxs-results.json`, `wxs-freeze.log` and
`wxs-validate.log`. 2026-12-27 Pacific.

### Before learning how to extend a table

The number of pairs grows quadratically with the
alphabet. Does the learner actually have to ask
about all of them? Suppose appending a letter
to a word depends on whether the previous symbol
was a letter. The learner could discover **classes
of prior inputs** by comparing what changes when
the next symbol changes.

* For the pair rules selected above, arrange the
  old observations with the previous symbol as row
  and the new one as column. Choose an anchor column.
  Replace each row by its list of edits from the
  anchor answer, reversing sequence outputs for
  front edits. Group identical rows. Use greedily
  chosen additional columns to distinguish every
  pair of classes. Identify a new row by asking
  only the anchor and those columns. Ask about a
  new column for one representative of each class.
  Apply the representative's edits to the new row's
  own anchor. Reject unknown classes or impossible
  edits. Compare to grouping raw answers, and to
  using only one class with edits.
* Evaluate every unseen pair prediction as well as
  all earlier checks with a new seed. Keep the model
  frozen before auditing any unrequested cell.
  Use the original first anchor and two other choices.
  Require 100% agreement on complete extensions and
  at least 75% fewer new queries on the expensive
  rules, charging singles too. Only the pair learners
  need this method. Show the diluted savings including
  earlier eligibility costs where available. No speed
  or representativeness claim for this selected set.
* If it works, test on a more diverse population
  without selecting for pair dependence. Try a table
  of arbitrary input chunks, including scalar answers
  from the [earlier rectangles](traced-learning-analogies.md).
  Seek generalization beyond a single common edit.
  The method needs enough examples to reveal the
  possible classes. Small subsets can miss one.

Prefix `wxt`. 2026-12-27 Pacific.
