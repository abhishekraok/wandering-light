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

## Previous solutions occur inside later answers

Earlier work on the same visible inputs exposes a program
to **23.15%** of all requests. **5.88%** of requests have
one available but are unsolved. Most of the latter already
have a wrong submission (5.00% of all requests). The
opportunity clears the screen, but in almost all cases the
programs are related. Only 0.08% of requests have an
available answer from another generating program.

| Eligible programs | Available | Available on unsolved | Inside correct | Saves at least two operations | Saves two at 4+ |
|---|---:|---:|---:|---:|---:|
| Earlier, same inputs | 23.15% | 5.88% | 3.36% | 2.29% | 3.56% |
| Earlier, different inputs | 22.91% | 5.78% | 0.15% | 0.00% | 0.00% |
| Either direction, same inputs | 39.91% | 10.23% | 6.97% | 4.72% | 7.44% |

Rates use the whole stream, restricting to 4+ only in
the final column. Count each match once. Compare operation
trees after expanding the learned calls and normalizing
the order of commutative arguments. Treat a read as free.
Keeping the calls intact reduces the two-operation
opportunity in the first row to 1.33% overall and
2.34% on 4+. The other-input control used a smaller
bank for 0.62% of requests when too few earlier programs
had the right input types. It tests syntactic coincidence.

All donors had at least one input read and one computation.
Their own correctness was hidden during selection. The
policies from visible practice on the complementary
training groups solve 75.13% without sharing. See
`launch/ghx.py`, `ghx-screen.log` and `ghx-opportunity.json`.
2026-12-26 Pacific.

## Before supplying previous answers as local variables

Use the same independent practice fits, deployment order
and exact input matching. Test **local variables** for the
most recent three eligible submissions in the same context.
An extra read gets the same price as an ordinary argument.
The solver receives the shown output of a submitted program.
Compile every read of it into the actual earlier path,
including any previous substitutions. Grade on the original
inputs. A wrong previous program can propagate a mistake.
Use the original request alone for action prices.

* Compare with the same grouping and no transfer, and
  with extra reads duplicating an input. Also measure
  reuse of individual evaluations on consecutive pairs
  of requests in a group, using separate caches per pair.
  The latter must leave all answers unchanged. For cost
  also compare with the original solver with no grouping.
* Charge the full training and deployment job including
  dispatch and grading. Interleave conditions, run one
  process per condition, audit every grade and check
  each archived first answer and expanded path. Reject
  timeouts or incomplete jobs. Report CPU, elapsed, solve
  rate, errors and 4+ at 100k. Split gains into repairs
  and new submissions. Resample generating programs,
  keeping folds and shuffles paired.
* Expect some benefit on longer problems. Require at
  least 0.5 points overall or a full point on 4+ with
  both ahead before confirmation. In that case raise
  the cheaper independent control through 110k, 125k,
  150k, 200k then double to cover median CPU and elapsed,
  checking each order too. Require the same gain with
  positive paired 95% lower bound at covered cost.
  Also test if raw evaluations save at least 10% on
  both clocks with identical answers. No dev, tuning on
  these groups, or use of locked test. Prefix `ghv`.
  2026-12-26 Pacific.
