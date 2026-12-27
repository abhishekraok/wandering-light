# Can a learner turn an answer into a rule for updating it?

## Before learning from prefixes, 2026-12-27 Pacific

If a function computes a result on an entire list,
it can make its own lessons. Given the answer so far
and the next item, what should the answer be now?
An update can be cheaper than doing all the work
again. It can also be useful with a different
initial value, on another list or inside another
program.

This follows the question of [synthesizing online
algorithms from batch programs](https://arxiv.org/abs/2404.04743).
Here use only the behavior of algorithms discovered
through search. The output is the only state initially.
We can detect when this is insufficient by seeing
the same state and item lead to different results.
The [earlier elementwise study](traced-solving-inferred-questions.md)
extracted examples for separate items of a requested
list. This question concerns the dependence across
items in a program the learner already has.

* Use all distinct submitted program bodies taking
  one list of integers in order zero of ungraded
  25k practice. Add the final inventions taking a
  list. Use no grades, hidden examples or reference
  programs. Test on randomly generated integer
  streams. Start with the result on the first
  item and learn transitions from then on. Keep
  programs defined over all nonempty prefixes on
  at least eight training streams, with a stable
  state type, varying outputs and no contradictions
  among the examples. Separate ignoring the new
  item or the old state. Report both distinct
  programs and distinct observed behaviors.
* Use 64 streams of length eight with items uniform
  from −6 to 6. Draw independent streams of the
  same length, then length 16 with items from −12
  to 12. Use the original solver to [learn from
  examples](traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
  under 25k per task. Try direct, count and count
  with calls. Present one representative per
  distinct training behavior. No names, code
  inspection or teacher action frequencies in the
  pupil. Check every learned update in a **free
  rollout**, feeding its own answer into the next
  step, on every complete stream, requiring at
  least eight usable streams per panel. Also look
  for a direct call from the original vocabulary,
  allowing arguments in either order or repeated.
  Include returning either argument without a call.
* I expect the output alone to fail on some common
  functions, and single calls to explain many
  successes. Look for at least 10% of distinct
  varying behaviors passing both new panels with
  updates depending on state and item, beyond any
  matching direct call. Check computational cost
  across prefixes if there are such successes.
  An empirical update need not agree everywhere.
* Separately screen potential use in **new** search
  by trying folds with different starting states.
  Include all basic binary calls even if no
  nontrivial update is found. Freeze that check
  separately before searching training tune. No
  dev or test. Prefix `ufx` under
  `checkpoints/learning-value-20261221/`.

## Different answers can use the same update

**Adding one to a sum of absolute values changes
the starting answer. It leaves the learned update
unchanged.** In both cases the discovered program
combines the previous answer `s` and new item `x`
as `s + abs(x)`. Another program filters a list
before summing the positive terms. Its update
is `max(s, s + x)`. No filter is needed.

Across distinct behaviors on the practice panel,
88.12% were defined on enough complete streams and
87.50% also varied. Among the latter, 32.86% had
a contradiction. For example, different prefixes
can have the same result, yet behave differently
on adding the same item. 8.93% had a direct
primitive transition. The submitted programs
included all first fits, good or bad.

| Pupil | Fit | Fresh streams | Uses both arguments | Also beyond a single operation |
|---|---:|---:|---:|---:|
| Direct | 18.21% | 17.86% | 9.29% | 6.79% |
| Count calls | 20.71% | 20.36% | 11.79% | 9.29% |
| Count and call | 18.93% | 18.57% | 10.00% | 7.50% |

All columns use the same varying behaviors as
denominator. The last columns require passing both
fresh panels and witnessing different results when
only the state or only the item changes. The best
9.29% falls short of the 10% prediction. The loss
from fitting to fresh testing in that comparison
was an original computation with no complete
long test stream. The new computation is only
checked against the old program on its valid
domain. No implication about the intended answer
to a request. See `launch/ufx.py`, `learn-to-update.log`
and `ufx-results.json`. 2026-12-27 Pacific.

### Before paying for incremental computation

Test a use case where the caller needs the entire
sequence of answers. Use counting without new calls.
Rebuild all candidates and lessons, and validate the
nontrivial updates on the earlier panels as above.
Time the entire discovery and validation process.
The original answers from 25k practice are available
to both methods. Give both the same previously
installed compiler and warm native code, with fresh
processes including startup and delivery of results.

* Freeze the successful subset. For **each** of
  these routines, start independent streams of length
  16, now uniform on −50 to 50. Call the original
  program on every new prefix, or use it for the
  first item and then only the proposed update. Use
  the same ordinary native probe interface on each
  arrival. Compare every result. Check separately
  on longer, constant and alternating streams.
  Require all outputs on streams where the original
  succeeds throughout. Check agreement with the
  bounded Python implementation on the first batch.
* Report how much repetition it would take to cover
  the full discovery bill on **both** CPU and elapsed.
  Start with a batch of 64 independent streams per
  routine. If both clocks show operating savings,
  measure a complete job at the next power of two
  batches above 1.5 times projected break-even, capped
  at 256. Use fresh streams, rotating the order of
  execution for median costs. Report failures even
  if a route is fast. I expect a win for scalar results
  and less for lists. Require 10% net savings on both
  clocks for the collection to claim a clear gain at
  that reuse level. This cannot show that it pays
  to learn if the caller needs just the final value.
  Prefix `ufc`. 2026-12-27 Pacific.

### A missing answer can look fast

The learned list routine that prepends a positive
item failed on larger integers. The Python interpreter
and the native implementation agreed on **all**
pilot traces, including the failures. On adding
50 to the stream `−30, 17, −14, 35, −24, 24`,
the teacher adds 50 to the front. The proposed
update tries to generate the interval from 50 to
50. It exceeds the probe's execution budget. Only
67.19% of pilot streams completed for this routine.
There were no mismatched defined results in this
pilot. See `launch/ufccheck.py`, `ufc-check.json`
and `ufc-pilot-{direct,next}.json`.

### Before selecting an update

Some updates do more work than the original. Try
a general rule. Time each proposed update and the
original on a calibration panel matching the old
length 16, range −12 to 12 check. Require correct
answers, at least 10% median savings on both clocks
over three repetitions, and fall back to the
original whenever an update returns no answer.
Run the original for any routine that does not
qualify. Charge the full discovery, calibration,
fallback and delivery work. Keep every routine in
the workload. Reuse the batch size chosen by the
previous comparison. Fit once, compare in three
fresh process pairs in alternating order on new
draws, and check length 32 with varied, constant
and alternating items again. Repeat the independent
Python check for both arms on the first deployment
batch. I expect this to clear the same 10% net
bar for prefix workloads with agreement on every
complete reference stream. This includes no remedy
for an update that returns a plausible wrong answer.
Prefix `ufg`.

### Before using the updates for new requests

Can an update first learned on one set of examples
solve a new request by running it over a different
sequence or starting answer? Check the opportunity
on training tune, with the ungraded order zero
learner as the reference at 10k and 100k. No dev.
Score the **union with** correct reference answers,
so the gain assumes perfect choice. Freeze the
proposals before accessing hidden examples. Keep
first matches as a comparison.

* Try each update over a list argument or a list
  obtained in one call to an original operation
  on input arguments. Start with a compatible
  raw argument, zero, one, minus one or an empty
  list. Include starting with the first element
  or a singleton made from it, and scanning the
  tail. Collapse equivalent inputs on the visible
  examples. Require a single final value and
  replay the whole answer.
* Compare the nontrivial updates to reductions
  with binary operations from the original and
  learned libraries. Include swapped inputs. Also
  try an ordinary single application of the update
  where possible. Report unique contributions
  beyond the reference and other proposals. A
  correct answer here need not use a correct
  sequential interpretation of the original
  routine.
* I expect little left for folds. Look for two
  more points overall or three on requests with
  at least four steps to try a live version. Ask
  for half a point attributable to learning the
  update before paying for discovery in a solver.
  Count only programs also accepted by the Python
  grader. Prefix `ufp`. 2026-12-27 Pacific.

### All learned updates together fail the execution test

Median CPU fell by 11.59% and elapsed by 11.55%
including discovery, yet only 96.97% of the list
traces matched. **Reject the speedup.** Every
routine was defined on every primary reference
stream. The same list update failed across all
replicates and all stresses. The first deployment
batch also matched the independent Python
implementation including the failure. Scalar
traces matched throughout and took 44.87% less
CPU during use. The longer stress tests had
91.67% coverage for list routines. Missing
reference streams give no evidence of agreement.

These are independently drawn jobs at the
predeclared cap of 256 batches. The original
programs were already available. Discovering
updates cost 8.41 CPU and 8.65 elapsed seconds.
See `launch/ufcjob.py`, `launch/ufcgrid.py`,
`ufc-results.json`, `launch/ufc0check.py` and
`ufc-first-check.json`. 2026-12-27 Pacific.

### Before learning what to remember

**If different histories with the same answer react
differently to the same item, no deterministic
update of that answer alone can work.** This
suggests finding another program that distinguishes
those histories. The language of hypotheses is
the collection of earlier solutions. This follows
the interest in independent component synthesis in
[AutoLifter](https://arxiv.org/abs/2202.12193)
and online algorithms in
[Opera](https://arxiv.org/abs/2404.04743).
Here all the candidate state computations and
targets come from prior search on ordinary requests.
There is no symbolic proof of equivalence.

* Take every distinct varying **integer** output
  with a contradiction on the original practice
  streams. Restrict the memory to one or two integers.
  Select from every previously tested integer update
  from the counting learner that passed both new
  panels. Initialize each from its program on a
  singleton. Run without looking back and learn
  how to read out the intended result from the
  current state. No teacher syntax, no full history
  after the initial item, no access to later items.
* Choose states defined when the target is defined
  on complete practice streams. Reject candidates
  with any identical states requiring different
  answers. Rank the others by the number of stored
  integers, then by the number of distinct states
  they assign to practice prefixes, preferring
  fewer. Break ties by earlier discovery. Try
  the first three candidates, in order. Learn
  each readout by examples with uniform prices
  and up to 25k attempts. Stop at the first
  complete practice fit. Compare with random order
  among admissible states (three seeds), only one
  integer, and only states with an available
  primitive update. Check how often searching
  for states alone removes the contradiction.
* Freeze before evaluating the resulting programs
  in free rollout. New short and long panels as in
  the first study with fresh seeds, then a wider
  length 16, range −50 to 50 panel. Count an
  insufficient test as unconfirmed. Look for
  at least 20% recovery on both new short and
  long panels among the contradictory scalar
  targets. Ask for five points over primitive
  updates or random ordering to pursue the added
  learning or ranking. Check the total work for
  any useful incremental computations. No claim
  about solves on new requests. Prefix `ufm`.
  2026-12-27 Pacific.
