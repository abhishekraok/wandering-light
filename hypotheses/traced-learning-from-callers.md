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
