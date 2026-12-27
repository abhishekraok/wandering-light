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
