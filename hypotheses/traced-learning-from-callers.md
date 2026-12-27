# Can the answer of a whole program teach an internal function?

## Before using calls in the programs that invented the function

A learner can [request examples](traced-choosing-demonstrations.md)
of a missing operation. Some evidence may already
be available. When several large programs call
the same function, a wrong implementation can
break any of them. Can feedback at the top select
a better implementation at the bottom?

Take the idea of a [program with a hole](https://people.csail.mit.edu/asolar/papers/Solar-Lezama09.pdf)
and let a search learner supply the programs,
the shared part to hide and the examples at the
top. Recover each part independently. The caller
may discard information, so agreement does not
guarantee local correctness. Only the operation's
signature and the anonymous call sites are visible
to the student. The teacher has access to the
original definition to set up the experiment.

* Start with inventions learned by ungraded search
  on training requests in the first order at 25k,
  `cpr0-25000`. Inline the evolving library in each
  submission. Find occurrences of each final
  invention **below** another operation. Use the
  original shown inputs and answers. Do not use
  grading examples or any dev data. Substitute
  the unknown call at matching occurrences in a
  caller and check the completed program with the
  original implementation. Report lost opportunities
  if that substitution fails. No examples of the
  invention at the root.
* Give the pupil all original operations at common
  prices. Provide the first two defined local
  demonstrations with different outputs from a
  supplied pool, where possible. Let search return
  up to 64 fitting programs in 25k proposals.
  Check the expanded programs directly on those
  examples. Compare the first valid candidate to
  the first one also satisfying every available
  caller. Fall back to the local answer on an
  empty intersection. Keep any unsolved lesson
  in the denominator. Report how often any
  alternative would have worked.
* Use the same training-only argument generator,
  fresh disjoint inputs and independent checks
  as in [the course](traced-teaching-by-example.md),
  seed 61. The primary score is the share of all
  inventions recovered on fresh inputs. Also
  measure recovery conditional on having usable
  callers and check changes in errors. This is an
  information test, with the same candidate bank
  for both policies. It assumes the larger programs
  and answers are already available. No claim
  about deployment or savings.
* I expect a gain of two points over local labels
  alone, five on the eligible inventions. If both
  hold try different orders. If the bank itself
  leaves too little room, study synthesis directly
  through callers before pursuing more ranking.

All paths below are under
`checkpoints/learning-value-20261221/` in the
main checkout. Prefix `cla`, 2026-12-27 Pacific.

## A final answer can correct an internal function

On the first instructor, checking callers raised
recovery from **43.75% to 55.21%** of all inventions.
Wrong submissions fell from 27.08% to 15.62%.
The best possible choice among the same proposals
would give 56.25%. Every changed answer went from
wrong to correct in this run.

The local demonstrations `[4, 33] → [4]` and
`[129] → []` fit dropping the last item. One caller
computed `sum(xs) − sum(f(xs))`. It required 9 on
`[3, 6, 8, 10]`. Dropping the last item would
give 10. The selected function removed multiples
of three. It worked on fresh lists.

* At least one usable caller existed for 93.75%
  of inventions. Recovery on those rose from
  46.67% to 58.89%. Conditioning further on
  finding some local candidate gives 62.69% to
  79.10%. The student could only rerank the
  candidates it had. It found none for 29.17%
  of the inventions. On 13.54% none of the
  available candidates passed every caller, so
  the student kept the original local answer.
* We excluded 0.63% of proposed caller sketches
  because the teacher's own restored program failed
  replay. This is a controlled study with teacher
  structure. The pupil gets a partial program and
  input types. It never sees graded outputs or the
  internal values of the teacher. Fresh assessments,
  first passing choices, ceiling witnesses and
  restored callers were checked in the independent
  interpreter. See `launch/clasketch.py`,
  `launch/clacheck.py`, `cla-frozen.json`,
  `cla-report.json`, `cla-build.log` and
  `cla-check.log`. 2026-12-27 Pacific.

### Before repeating with different teachers

Repeat exactly with the next two instructors,
`cpr1-25000` and `cpr2-25000`, and new local
examples and assessments (seeds 62, 63). Keep
the earlier two and five point thresholds for
each order separately. Compare the result to
the best choice among the actual candidates. The
same inventions can occur in different libraries.
Do not treat these as independent trials.

For all orders compare with the first usable
caller in the original stream alone. Report how
often it already rules out the wrong alternatives.
Isolate the cases where no individual caller selects
a correct function on its own but the intersection
does. Count a caller with no survivors as selecting
the local default. Test joint necessity only on
the frozen candidates, using fresh outcomes after
each choice. I expect a single caller to recover
most of the gain, with a nonzero contribution
from combinations. Prefixes `clb`, `clc` and
`cld`, 2026-12-27 Pacific.

## Much of the information comes from the first caller

| Practice order | Local only | First caller | All callers | Best candidate with hindsight | Gain on inventions with callers |
|---|---:|---:|---:|---:|---:|
| First | 43.75% | 55.21% | 55.21% | 56.25% | +12.22 points |
| Second | 40.62% | 55.21% | 55.21% | 56.25% | +16.28 points |
| Third | 54.17% | 62.50% | 62.50% | 63.54% | +9.30 points |

The advantage replicated. Across orders local
alone gave 46.18%, caller feedback **57.64%**.
Wrong submissions fell from 28.12% to 16.67%.
Every changed grade was a repair. The first caller
ruled out the first local choice for 25.00%, 30.21%
and 20.83% of inventions, including some that
had no surviving candidate. Keeping all callers
changed which program was chosen on 1.04% in each
order and never changed the final assessment. No
repair needed the combination. This is for the
existing proposals after local supervision.

On the new orders the teacher failed its own
reconstructed callers 5.11% and 5.40% of the
time. The earlier filter therefore matters as
a potential source of information. Check this
before interpreting a test without local labels.

See `clb-frozen.json`, `clc-frozen.json`,
`clb-report.json`, `clc-report.json`,
`learning-from-callers.log`, `launch/cld.py`,
`cld-calls.json` and `cld-check.log`.
2026-12-27 Pacific.

### Before searching without local answers

The previous bank misses some solutions entirely.
Can a learner use the caller as its search goal
without any example of the hidden function itself?

* Use the first teacher, first-order local test
  inputs and scoring as before. Supply every
  structurally matching sketch **without** filtering
  by teacher replay. Diagnose the earlier exclusions
  on all orders and check that reranking without
  the filter still helps. No hidden answers in the
  new search except in the explicit local control.
* Use a caller with a single marked invocation.
  Execute the known prefix to obtain the arguments
  of the missing function. For each proposed value,
  run the rest of the program on it and check the
  final answer. Search can cache this test by
  value. Verify the completed program end to end.
  Use the first such caller with at most eight
  of its examples. Also spread the same allowance
  across distinct callers in round-robin order.
  For a stronger control, replace the checks on
  final answers with the actual intermediate
  answers on the same arguments.
* Keep the 25k and 64 candidate limits. Report the
  first valid submission for each rule. Also test
  using all the other available callers as filters
  on those candidates, still without exposing the
  intermediate answers. Fall back to the first
  submission if none passes all. Measure recovery
  over all inventions, including omissions. Verify
  the recorded programs and grade on disjoint
  inputs in Python.
* I expect at least 40% recovery with mixed callers
  before the extra filtering, within 15 points of
  the matched intermediate labels. To check a
  second teacher require both. Give credit to the
  mix only if it adds at least two points over
  the first caller. The information being compared
  is supervision of internal operations. Providing
  a partial program makes this a different task
  from ordinary synthesis.
  Prefixes `cle`, `clf`, 2026-12-27 Pacific.

## The search can follow a call through to the answer

With no observations of the function itself,
search recovered **53.12%** of all inventions.
Using the actual internal answers on the same
arguments recovered 57.29%. The teacher supplies
the location, signature and uses of the missing
component. The pupil has the same basic operations
as the teacher. This is a test of credit assignment
given the surrounding programs.

| Check during search | Before other checks | Wrong | After checking all callers | Wrong |
|---|---:|---:|---:|---:|
| First caller | 48.96% | 25.00% | 58.33% | 15.62% |
| Spread across callers | 53.12% | 13.54% | 57.29% | 9.38% |
| Reveal intermediate answers on spread inputs | 57.29% | 11.46% | 59.38% | 9.38% |

* For a caller with one marked invocation, split
  execution into a prefix, a call and a continuation.
  Run the prefix once. Test each candidate value
  by resuming the continuation and comparing the
  result with the shown answer. Cache that yes/no
  decision per example and proposed value. Still
  check the whole program, since running the parts
  separately changes the fuel budget.
* Spreading the same example allowance over
  callers added 4.17 points and avoided many
  wrong submissions. Checking all remaining callers
  erased the advantage. The restored program must
  fit the selected examples to be eligible. Later
  checks only choose between eligible programs.
  The first two choices were saved before reading
  the reference implementation. The independent
  interpreter checked the selected programs,
  filtering choices and fresh grades.
* The local assessment pool was disjoint from
  the direct teaching pool. Some inputs also
  occurred inside the larger programs. Remove
  **all** observed calls from each assessment,
  including those in other callers. This removed
  0.77% of the panel on average and affected
  47.92% of the inventions. Check whether this
  changes the earlier comparison.

### Including every caller reduces the earlier advantage

In the two-demonstration study, drop the initial
requirement that reconstructed callers pass with
the teacher's own program. The result goes from
57.64% to **55.21%**, against 46.18% locally.
Recovery by order becomes 53.12%, 52.08% and
60.42%. Across the original exclusions, every
failure involved a missing output. Of those
failures the original submission already failed
whole-program execution in 100.00%, 65.62% and
96.97% by order. The remainder failed after
rewriting. See [the difference in fuel charges](../AGENTS.md#measurement-traps).

Evidence in `launch/cle.py`, `launch/clecheck.py`,
`clea-only.json`, `cleb-only.json`, `clec-only.json`,
`cle-build.log`, `cle-check.log`, `launch/clfnative.cpp`,
`launch/clfnative.py`, `launch/clfgoal.py`,
`launch/clfcheck.py`, `clf-blind.json`,
`clf-frozen.json`, `clf-report.json`,
`clf-build.log` and `clf-check.log`.
2026-12-27 Pacific.

### Before evaluating the other two libraries

Repeat without local answers on both other orders
using the same first and mixed rule, cap and
assessment as above. Require the original absolute
40% recovery and 15 point gap to direct supervision
in each order. Compare against the first caller
before and after checking all callers. If the
information transfers, test whether the resulting
programs help new, independently sourced callers.
Before that, recompute both earlier comparisons
with the observed internal arguments excluded
from their fresh assessments. Prefixes `clg`,
`clh` and `cli`, 2026-12-27 Pacific.

## Matching average recovery without intermediate answers

![What the final answer teaches an internal function](../reports/learning-value-20261221/learning-from-callers.png)

**With only final answers, the first caller
followed by checking all the available callers
recovered 55.90% of inventions on fresh inputs.**
The control with direct answers and the same final
checks also reached 55.90%. These policies can
choose different functions. This comparison assumes
given program structure. There is no observed timing
advantage in these results.

| Check during search | Recovery | Wrong | After all checks | Wrong |
|---|---:|---:|---:|---:|
| First caller | 48.61% | 22.57% | 55.90% | 15.28% |
| Spread across callers | 50.00% | 18.75% | 54.51% | 14.24% |
| Intermediate answers on spread inputs | 52.08% | 17.36% | 55.90% | 13.54% |

* The new orders gave 46.88% and 50.00% when
  spreading examples across callers, against
  48.96% and 50.00% with the internal answers
  revealed. Both cleared the thresholds. Spreading
  did not improve on the first caller in either
  new order before other checks. The first caller
  with other checks will be the transfer rule.
* There was a caller with a single marked invocation
  for 90.28% of inventions. The average fraction of
  the fresh panel excluded for overlap with actual
  calls was 0.89%. Recomputing the earlier local,
  first caller, all callers with and without the
  replay filter, and best-candidate assessments
  changed 0.00% of grades.
* See `clg-blind.json`, `clh-blind.json`,
  `clg-frozen.json`, `clh-frozen.json`,
  `clg-report.json`, `clh-report.json`,
  `new-libraries-hidden-functions.log`,
  `launch/cli.py`, `cli-disjoint.json`,
  `cli-check.log` and `launch/plot-learning-from-callers.py`.
  2026-12-27 Pacific.

## Before solving new requests with no program provided

Does a recovered function help someone synthesize
a new solution from scratch? Use the first order
of the [ungraded practice learners](traced-refining-examples.md#the-public-command-also-pays-for-125k)
with a separate teacher on the complement of each
training fold. Use exactly the same 25k practice,
price advice, action names, types, base operations
and 125k deployment. The pupil sees no partial
program, hidden answer or internal call on a new
request. Use the normal evaluator after submission.

* Transfer price advice alone. Restore each named
  function independently from the first single-use
  caller on its practice fold, use the remaining
  callers as checks and fall back to the first
  candidate as before. Do not test an answer against
  the real function. The teacher strips definitions
  from the price model before transfer. Give the
  pupil the names, signatures, caller sketches and
  visible pairs, including failed sketches.
* Also transfer the true definitions of just the
  recovered names, and repeat the full original
  teacher to check exact parity. Recheck all
  programs against the ordinary grader. Report
  solves and errors on **all** excluded questions
  and solves on 4+. Pair by generating source.
  Record use of the new calls in larger programs.
  Compare equal attempts first. Time preparation,
  learning, and deployment separately. No
  recommendation on fixed compute from this screen.
* Predict half a point improvement on prices
  alone and at least half the full transfer gain
  when it is positive. Require both, a positive
  gain on 4+ and no increase in wrong submissions
  to pursue the comparison at covered cost and on
  different orders. No dev or locked test.
  Prefix `clj`, 2026-12-27 Pacific.
