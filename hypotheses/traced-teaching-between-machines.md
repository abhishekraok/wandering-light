# Can a program teach another machine by example?

## Before testing transfer between languages

The [first pupil](traced-teaching-by-example.md)
could call its own reconstructions of earlier lessons.
It had lost some of the teacher's actions but both
still used the same machine. The [typed Python
learner](search-learning-across-machines.md#can-the-same-learner-invent-actions-on-the-second-machine)
found useful sequences of calls on a different
machine. Can those computations help a stack solver
understand new lessons without seeing Python code,
operation names or even the boundaries of steps?

* Take the final sequences learned by the typed
  learner with inherited frequencies on each of the
  two training workloads in `tg1r0b1024-inherit`
  and `tg2r0b1024-inherit`. Each teaches a separate
  course. Use the common domain of integers and
  integer lists, requiring every operation to take
  and return one of those types. Include the
  compatible original actions as separate lessons.
  Every program and intermediate result must obey
  the normal numeric limits of both interpreters.
  Record availability and keep unteachable lessons
  in the denominator.
* For new questions, use every distinct submitted
  chain of at least three operations from ordinary
  typed search on the **other** workload. Keep the
  same type restriction. Remove exact duplicates
  of teaching chains. This tests translating a
  program that worked elsewhere, on other data.
  The teacher is never asked to run a student's code.
* First estimate the opportunity. On common
  demonstrations, how many target chains implement
  something different from every lesson? Among
  these, how often does an invented lesson occur
  as an internal sequence? Contrast the other
  workload's lessons with an equal-size draw of
  recurring sequences from the teaching workload
  matched by type and length where possible.
  Use only demonstrated behavior to group similar
  requests, before seeing any assessment answers.
  Report both unique chains and distinct outcomes.
* Generate small integers and lists for teaching,
  including empty and repeated inputs. Ignore
  undefined teacher results on the domain of a
  partial function. Require varying results and
  sufficient valid inputs to use a lesson. Freeze
  a wider range and different examples for separate
  validation. If at least 15% of distinct new
  behaviors have a chain using an invented lesson
  on either workload, try transferring what the
  pupil learns. Compare with skipping the course,
  original lessons alone, and practicing without
  making new actions available. Charge for teaching
  before any claim of cheaper translation.
* This asks what changed languages can teach about
  learning. It does not measure solving the original
  typed or stack questions. Neither dev nor locked
  test is involved. Under `checkpoints/learning-value-20261221/`,
  prefix `xca`. 2026-12-27 Pacific.

## Frequent sequences recur on new workloads

| Teaching workload | Compatible inventions | Compatible target chains | Contain an invention | Matched recurring sequence |
|---|---:|---:|---:|---:|
| First | 45.83% | 4.88% | 88.46% | 81.04% |
| Second | 30.21% | 7.19% | 65.85% | 58.15% |

Compatible inventions are a share of learned
sequences. The target denominator starts with
distinct submissions of at least three actions on
the **other** workload. Only a small share stays
entirely in the common language. Original actions
were 17.80% compatible. All compatible lessons
varied on enough inputs. After removing identical
chains, 100% of compatible questions varied and
were distinct from lessons on the demonstrations.
Requiring a proper contiguous sequence, rates are
identical for distinct behaviors, particular
chains and choosing the first chain for each
behavior. Both pass the 15% threshold.

The control draws without replacement from
sequences used in at least two successful searches
during teaching. Size, signature and length match
exactly. Over seeds 0 through 99, the draws already
share 70.05% and 63.59% with the respective
invented sets. Repeated sequences alone offer most
of the opportunity. See `launch/xca.py`,
`xca-opportunity.json` and `xca-run.log`.
2026-12-27 Pacific.

### Before teaching a stack solver from Python

I expect the lessons to help at short search
budgets by packaging chains. Test whether adding
the inventions beats the original actions alone
and counting without calling. Check whether a
matched draw works as well. Finding improvement
over skipping the course alone would support
transfer, with no special credit for inventions.

* Freeze the first chain for each distinct new
  behavior and its demonstrations above for every
  comparison. Keep the questions independent. No
  feedback on their solutions. The stack pupil
  receives anonymous input and output panels for
  the lessons, in shuffled order, with the ordinary
  lifted vocabulary intact. Fit in cumulative
  rounds at 2k, 7k and 25k proposals per lesson,
  learning prices from accepted programs.
* Compare no course, original actions only, the
  whole course with counts only, the whole course
  with callable reconstructions, and originals plus
  the matched draw with callable reconstructions.
  Use seeds 0, 1, 2 for order and the draw. Also
  disable the calls **after** learning to isolate
  their contribution at deployment. Replay a fresh
  one-shot search at 2k and 25k per question.
  The matched draw may contain the target chain.
  Report that overlap on the common cohort.
* Assess on disjoint integers through ±125 and
  new lists up to length 14. Require agreement on
  every defined output and successful independent
  replay. Report percentages by workload and the
  equal-weight mean, including failures. Discovery
  pilot only. Further cost measurement needs enough
  gain to repay the course. Prefix `xcb`, training
  only, 2026-12-27 Pacific.
