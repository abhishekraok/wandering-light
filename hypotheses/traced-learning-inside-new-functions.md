# Can a learner discover the contents of an unknown function?

[Recognizing anonymous calls](traced-learning-from-call-counts.md)
assumed that each mystery function was
already in the candidate set. Now give the
instructor functions it invented through
search. Their implementations are missing
from the student's language. Can a learner
discover how to implement them from the
ordinary work they do for other programs?

## Before counting work at two levels

Consider a profiler that can count both
library calls and the operations they
invoke. The lower counter gives **totals**
over a batch. It cannot say which program,
let alone which function, used an operation.
Each call to a given function does a fixed
amount of each kind of work. That assumption
is plausible for a straight-line expression
at the level of primitive calls. It need not
hold for instruction counts inside a loop.

For example, one batch reports two calls
to A and one to B. Another reports one to
A and two to B. Each batch counts three
additions, and only the second counts two
reversals where the first counted one.
These totals require A to add once and B
to add and reverse once each. They leave
open which order B used and what it read.

* Use the [verified practice and learned
  libraries](traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation)
  separately outside each training source
  fold. Reproduce the instructor, compress
  the paths and count the calls. Omit input
  copies. Inside an invention count its
  primitive operations, with a reused
  argument computed by the caller only
  once. At the upper level give every name
  a stable opaque ID. At the lower level
  identify primitive names. Neither channel
  gives values, order, wiring, signatures,
  definitions or an indication of which
  names are inventions.
* Remove all programs with just one call
  after compression. Aggregate both sets of
  counters over batches of eight programs.
  Keep the last partial batch. Compare
  individual programs, batches of 32 and
  one grand total. Also test keeping simple
  programs. Shuffle with 894205, 894206 and
  894207. Measure the effect of observing
  just one kind of work by counting all
  primitive calls together.
* Infer the nonnegative integer count for
  each operation and function. Compare
  direct division where a batch isolates a
  function, repeated subtraction when a
  function becomes known, and propagating
  lower and upper bounds in every sum.
  A single function can be settled even
  when the rest remain unknown. Check
  against enumeration on small systems.
  Verify after freezing that every bound
  contains the true count. Count names
  absent from the data as unresolved.
* Seek exact contents for 75% of the
  inventions, covering 85% of the calls to
  inventions in the instructor's correct
  100k solutions on excluded sources.
  Seek ten points over repeated subtraction
  in this last measure. If coverage holds,
  test constructing executable functions
  using only the possible ingredients, call
  interfaces and the visible answers to
  whole programs. The instructor gets
  charged for finding its own solutions.
  This stage measures identifiability alone.
  No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`
in the main checkout, prefix `d28kg`.
2026-12-29 Pacific.
