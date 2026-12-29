# Can competing programs teach a learner how to test a replacement?

## Before asking for an example on which programs disagree

A program discovered by search becomes a teacher
when we try to replace it with a faster procedure.
It may be wrong on the original task. Here the goal
is to preserve what it actually computes, including
missing answers.

[Random tests](traced-learning-orders.md#random-validation-confuses-counting-with-presence)
missed some failures on rare symbols. A learner could
find a useful test by trying other ways to combine
the same evidence. This uses the idea of
[distinguishing inputs](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/10/program_synthesis_now.pdf#page=114).
Can it learn a wider set of replacements at the same
time? In particular let a procedure compete with
another even if the learner rarely uses the latter.

* Take the entire frozen population from
  [programs found in search](traced-learning-local-changes.md).
  Only answers to teacher queries are available.
  Try summarizing an input by combining responses
  to its individual items. Keep the first, keep
  the last, minimize or maximize the input or its
  response, add numbers or concatenate answers in
  either direction. Keep the earlier procedure for
  inferring a hidden priority if simple choices fail
  but an order is possible. Reject missing or
  inconsistent teachers. Include constants but no
  empty streams. Evaluate stack, Python numbers and
  text separately. No reference answers or dev.
* Query all individual symbols and the same initial
  random pairs and reversals as in the priority
  study. Drop contradicted models immediately. Order
  the priority rules before addition. For the
  surviving simple hypotheses, look for a pair
  generating the most disagreement, measured by the
  number of pairs of models that give different
  answers. Ask the teacher, reuse its response for
  all survivors and repeat. Break ties using a
  seeded permutation. Reserve up to eight pair
  queries, falling back to random ones if the
  survivors agree. Include a control with only
  random pairs and another repeating individual
  symbols in random order. All methods keep the
  same further checks on pairs and longer streams.
  Also measure choosing addition before priority.
* Freeze decisions on three shuffles, including the
  earlier seed, before auditing every ordered pair
  and fresh prefixes on ordinary, constant and
  alternating streams. Count any missing answer
  as a failure of an installed rule. Track questions,
  symbols, confirmed fraction of all procedures,
  correctness among replacements and disagreement
  with the original priority proposal. Retain
  unsuccessful teachers in every bill. Show results
  restricted to the old offers as well as all new
  ones. Only the tests on new procedures and fresh
  draws can inform generality. Pooled repetitions
  are sensitivity checks on the same population.
* I expect actively separating alternatives to beat
  random validation on correctness for text without
  losing confirmed coverage, and recovering the
  rejected counters by addition to improve coverage.
  For a live comparison require all installations
  to pass the audit on every draw and at least 10%
  confirmed coverage in a domain. If every method
  passes, prefer random validation. If only
  ordering the rules matters, try learning that
  ordering. If even active queries miss errors,
  investigate whether the class of alternative
  programs included the right behavior. Treat all
  finite checks as empirical. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28ed`. 2026-12-29 Pacific.

## Competing models expose counting errors but share a blind spot

![Testing substitutions on every teacher](../reports/learning-value-20261221/competing-replacements.png)

**Keep the old programs.** Asking about disagreements
raised precision on text from 85.84% to 88.59% and on
stack from 97.55% to 99.08%. Even the latter misses
the criterion for installing these replacements. These
percentages compare procedures found by search with
their proposed replacements. They measure agreement
with the program, irrespective of whether it originally
solved a synthesis task.

| Domain | Active recovery | Random recovery | Repeat recovery | Random with addition preferred | Questions | Symbols |
|---|---:|---:|---:|---:|---:|---:|
| Python text | 36.59% | 35.45% | 35.45% | 35.93% | 2.67% | 3.79% |
| Python numbers | 22.96% | 22.96% | 22.96% | 22.96% | 1.82% | 2.03% |
| Stack | 38.57% | 37.98% | 37.98% | 38.57% | 2.34% | 3.05% |

Recovery includes every teacher. The cost columns
compare active testing with querying every singleton
and pair. Means over shuffles of the same population.
Addition first matched active testing on stack and
closed part of the gap on text. With active testing
changing priority after the checks had no effect.

* On text the learner retained 100% of the previous
  correct replacements and repaired 40.00% of
  previous failures. On stack it retained and
  repaired 100% of the corresponding groups. The
  wider library made additional mistakes. The new
  recoveries outside the old offers were 28.78%
  of text teachers, 5.61% on numbers and 33.57%
  on stack.
* **The test lengths mattered.** The old panel
  used lengths 1, 2 and 16. A procedure counting
  the set bits of its input length returns one on
  every test, then two at length 3. On numbers all
  remaining active failures involved length. On
  text 62.07% of failures first appeared beyond
  pairs. The pair failures included counters plus
  an offset. Neither addition of singleton responses
  nor a priority rule can reproduce these in general.
* On stack all remaining failures included missing
  teacher answers. The audit counts these as
  failures too. No finite panel certifies equivalence.

Rebuilt replacements from frozen decisions and
checked every ordered pair and fresh prefix panels.
See `d28ed-frozen.json`, `d28ed-results.json`,
`launch/d28edgrid.py`, `launch/d28edlaw.py` and
`launch/wxsbase.py`. 2026-12-29 Pacific.

## Before changing the lengths and the competing programs

Two different things went wrong. Some teachers had no
correct replacement in the proposed class. Others
never saw a question that could refute **any** of the
contenders. Test these explanations separately on
the same inventory, then repeat on fresh training
orders and fresh checks. A fix motivated by observed
failures is a diagnostic on this inventory.

* For integer outputs, learn which constant to
  subtract when combining singleton answers. For
  example if combining the responses to x and y
  gives their sum minus c, try adding the responses
  to a whole stream and subtracting c for every
  item after the first. Infer c from the first paid
  pair. Require consistency on all observations.
  Prefer the old rule on a tie. Keep the older
  order learner, including refusals.
* Separately replace the length 16 checks with one
  random sequence at every length from 2 to 32,
  omitting 15 to keep their total symbol budget at
  512. Use the same singletons, random pairs and
  checks for every method up to this point. Compare
  to spending those symbols on independently random
  lengths bounded by 32. Measure actual counts after
  deduplication. Also try using the reserved pair
  queries to repeat items with uncommon singleton
  answers first. Do not choose a test by inspecting
  the teacher's implementation.
* Cross the extra contender with the length change.
  Use the same first training seed to check original
  proposal parity, plus new seeds. Freeze the chosen
  procedures before testing. Retain the earlier audit
  for diagnosis. For confirmation add new random,
  repeated, and alternating sequences, testing all
  prefixes through 32. Test a longer panel through
  64 separately to expose sensitivity to resource
  bounds. Report teacher failures apart from value
  mismatches, keeping both in the denominator.
* Expect length variation to remove the remaining
  numeric errors and the extra model to recover the
  offset counters on text. For a live cost test
  require 100% precision on every draw through 32
  and at least 10% confirmed coverage per domain.
  Prefer the simplest tested rule meeting these
  conditions. Compare active against random and
  repetition before attributing value to disagreement.
  No dev or locked test. Prefix `d28ek`.
  2026-12-29 Pacific.

## Vary lengths and repeat inputs with uncommon responses

![Choosing tests for program replacements](../reports/learning-value-20261221/testing-lengths-and-rare-responses.png)

**A simple testing rule passed on all three
domains.** Ask every input for its answer alone.
Repeat items whose answers are uncommon. Spend
the longer checks on varied lengths. At the same
symbol allowance this gave 100.00% precision on
every training draw through length 32. Drawing
lengths randomly gave the same scores. The
method still needs a comparison that charges for
learning, including all of the rejected proposals.

For example, a procedure that returns one plus
the number of occurrences of a particular symbol
can look like a maximum until that symbol appears
twice. It has an unusual answer alone. The extra
model estimates the constant to subtract on each
addition from a single pair and requires consistency
with the rest. In this example it subtracts one.

| Programs | Fixed length precision | Varied precision | Confirmed coverage | Coverage with offset | Precision with offset through 64 |
|---|---:|---:|---:|---:|---:|
| Python text | 92.59% | 100.00% | 36.59% | 41.95% | 100.00% |
| Python numbers | 86.54% | 100.00% | 22.96% | 30.10% | 100.00% |
| Stack | 99.08% | 100.00% | 38.57% | 42.50% | 97.48% |

* The first four columns stop at length 32.
  Precision is the fraction of replacements
  passing every check. Coverage counts successes
  as a fraction of **all** programs. On longer
  streams some stack procedures stopped answering.
  This affected 1.07% of the whole stack inventory
  among those with replacements. No proposed
  replacement disagreed with an available answer
  in this condition.
* With the offset and spread of lengths, queries
  that maximized disagreement tied repeating inputs
  with rare answers. The latter used 3.05%, 2.24%
  and 2.46% of the questions needed to ask every
  singleton and ordered pair, or 4.59%, 2.89% and
  3.33% of the symbols. Leaving all pairs random
  reduced precision to 94.19% on text and 98.88%
  on stack. Without the offset, disagreement
  achieved only 96.15% on text.
* Reproduced the first training draw of the earlier
  learner, including decisions and query digests.
  The varied lengths omitted 15. Random lengths
  used independent uniform draws conditioned on
  the same total. Actual bills count distinct
  queries after early exits. Checked the frozen
  choices on all pairs, the previous panel and
  fresh prefixes of random, repeated and alternating
  inputs. These are checks on the same procedures
  that motivated the changes. They neither prove
  equivalence nor measure the original synthesis
  solve rate. See `d28ek-frozen.json`,
  `d28ek-results.json`, `launch/d28eklaw.py`
  and `launch/d28ekgrid.py`. 2026-12-29 Pacific.

## Before timing replacements without preselection

Does it pay to identify a simpler computation
when the original program may not admit one?

* Keep the entire frozen population used above.
  Run the same warmed teacher interface as in
  [the earlier timing test](traced-learning-orders.md#learning-pays-for-repeated-prefix-requests).
  Use independently generated width 16 streams
  in batches of 64. Serve every prefix or just the
  last answer. Charge for one or eight batches.
  Include forming prefixes, conversions and
  materializing the outputs. Compare complete
  outputs to direct execution, counting any
  disagreement or change in missingness against
  the learner. Keep direct failures in the bill.
* Compare batched direct calls to varied lengths
  with uncommon repeats and the original choice
  of replacements. Also time the same learner
  with the constant offset and a simpler control
  with neither the offset nor the hidden priority.
  Give that control the same natural input and
  output ordering hypotheses. Fall back to direct
  calls on refusals. No access to implementation
  during identification. Include every query,
  all per-program fitting and all validation.
  Time the teacher and learner with the same
  warmed worker convention, outside caller input
  generation, startup and independent checking.
  Identify afresh in each job, with the first
  training order and fresh shuffles. Verify the
  first draw against the earlier decisions.
* Expect the longer prefix job to save time.
  Require exact agreement across draws, including
  all available responses. Use median elapsed and
  CPU over four rotations. For a useful replacement
  system require at least 10% saving on both clocks
  over direct in a domain. For extra complexity
  require a further 5% over the simpler learner
  at the same accuracy. Show the short jobs and
  final-only requests too. Keep track of the
  fraction of execution time on programs we can
  actually replace. If a useful method emerges
  check transfer to unseen compositions before
  considering deployment. No dev or locked test.
  Prefix `d28en` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
