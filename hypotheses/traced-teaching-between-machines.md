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
