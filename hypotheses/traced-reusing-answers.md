# When can the solution to one request become an input to another?

## Before looking for shared work

A common workload is a table with several questions
about its columns. Answering a question discovers
a program. If the next question is about the same table,
the previous answer is a new input that comes with a
recipe for computing it on **new** data. It could make
another difficult question easy. It could also be a
misleading coincidence. Can such local discoveries add
anything to a learner that already [grows a library](traced-practice-horizon.md)?

Unlike the [reference trace experiment](oracle-waypoints.md)
the solver must discover the intermediate program for a
separate visible request first. Unlike [whole answer
retrieval](traced-episodic-memory.md) it has to do more
work after retrieving it. Compare with simply reusing
the raw results of individual operations as in
[search memory](traced-unfinished-requests.md). This
is a study of multi-goal workloads. Separate any
benefit from generalization to unrelated requests.

* Start on the [excluded training groups](traced-practice-horizon.md)
  with 25k visible practice, learned inverses, functions and
  prices. Take the 100k independent submissions in each
  order and fold. Shuffle service order by that same seed.
  An exact match on the ordered shown input stacks gives
  access to earlier **submitted programs** in this stream,
  whether or not they generalize. No grouping by generator,
  labels, identities, or hidden cases. Keep orders separate
  and never borrow a program from a different fold.
* Measure exposure, especially on incorrect answers or
  misses. Compare earlier programs to proper subexpressions
  of later successful submissions, expanding the learned
  calls as well. Ignore raw reads and literals. Measure
  how often at least two operations can be replaced by a
  read. Contrast with a bank of the same size drawn from
  prior submissions on **other** inputs of the same types.
  Also check access in both directions as an opportunity
  estimate. Read generator labels only in the analysis to
  see how often matching inputs cross source boundaries.
* Expect repeated contexts on the stack. Proceed if
  there is a submitted donor available to at least 3%
  of all requests currently unsolved, measured against
  the full stream, or a saving of two operations on
  3% of all requests. Otherwise stop. Before a live test
  require a separate comparison to an ordinary longer
  search. The typed list workload, where goals can be
  changed independently for the same starting state,
  offers a check outside the traced distribution. No
  dev or locked test. Prefix `ghx` in
  `checkpoints/learning-value-20261221/`. 2026-12-26 Pacific.
