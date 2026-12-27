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
