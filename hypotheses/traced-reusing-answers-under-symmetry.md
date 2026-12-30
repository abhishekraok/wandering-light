# Can one stored answer serve inputs it has never seen?

## Before learning how an answer changes under renaming

[Guessing that numbers act like names](traced-learning-when-values-are-names.md)
lost many solutions. Once search has produced a
working procedure, ask it. A cache can then remember
an answer on a **representative** input and translate
the answer to a new request. For example a call on
distinct labels returns the last label first. On
a hit the decoder may need to return the last value
of this particular request, even if that value has
never appeared in the cache.

This adapts [equivariant canonicalization](https://proceedings.mlr.press/v202/kaba23a.html)
to black-box procedures, and extends
[learning a cache key](traced-learning-cache-keys.md)
to answers that are different on nearly every input.
[Discovering positions](traced-learning-positions.md)
learned an output layout and tried to extrapolate
to other lengths. Here a novel length may need a
new call. We can also reuse an answer when the
distinguishing information is equality or order.

### Candidate transformations

Use a fixed palette of distinct symbols for
each domain. Compare the following encodings.
When the answer is a scalar or sequence, try
keeping it unchanged or mapping every item
from its representative name back to the
corresponding symbol. Refuse a translation
if any name is unknown. Keep exact value types.
Allow fixed, untranslatable answers through
the unchanged option.

| Representative | Symbols used to read back |
|---|---|
| Distinct names by position | Original sequence, including duplicates |
| Same, forgetting input order | Sorted sequence, including duplicates |
| Names in order of first use | Distinct symbols by first occurrence |
| Increasing names for distinct values | Sorted distinct symbols |
| Sorted increasing names, retaining multiplicity | Sorted distinct symbols |
| Original input sorted | Unchanged answer only |

A candidate is eligible only if it recovers all
discovery answers with no refusals and at least
one nontrivial hit. Choose the one involving the
fewest distinct representatives, preferring an
unchanged answer, then table order. A miss runs
the original procedure on the representative.
Fall back to the original if translation fails.
Do not look at reference answers before deciding
whether to reuse a proposal. Count a fallback as
an additional call. With no learned rule, use
ordinary exact memoization.

### Comparison

* Use the [same programs](traced-learning-changes-of-state.md)
  from stack, Python numeric sequences and text,
  separate earlier and later collections. The
  learner can only see queries and answers.
  Allow lengths up to 16 for discovery. Use
  ordinary, constant, alternating and repeated
  symbols drawn from one half of a shuffled
  alphabet. Reserve the other half for an
  unseen-symbol panel. Freeze decisions before
  checking these symbols, independent streams
  over the full alphabet and lengths up to 32.
  Include length 64 separately as stress. Test
  transformations on synthetic functions first.
* Begin every assessment with empty caches. Use
  distinct inputs. Compare actual calls avoided
  with an exact cache, with the same candidates
  limited to unchanged answers and with position
  alone. Compare actual answers, refusals and
  equality with the teacher separately. Keep
  failures of the teacher visible. Report both
  naive savings and savings counting only
  procedures with perfect agreement with the
  teacher. Distinguish a novel returned value
  from an answer already observed on another
  input.
* Expect at least 10% error-free calls saved
  on the new stack procedures on unseen symbols
  and at least five points over unchanged
  answers. For a timing test require this and
  no wrong returned values through length 32.
  Separate representational errors from resource
  failures at longer lengths. Any timing must
  charge learning including all representative
  queries, lookups and decoding. No new synthesis
  grades, tune, dev or locked test. Seed 894205,
  prefix `d28jl`. 2026-12-29 Pacific.

## Translation saves calls but misses exceptions

![Savings by domain](../reports/learning-value-20261221/translating-cached-answers.png)

**Skip timing this version.** On later stack
procedures the potential saving rose from
4.65% to 12.36% on unseen symbols, after
removing all credit for procedures with errors.
But a rare exception is easy to miss during
discovery. Even on this panel, 0.073% of later
stack requests got the wrong answer. All the
observed errors came from assuming the answer
would stay unchanged.

* On later stack 16.00% of procedures passed
  discovery. Unseen requests saved 12.88%
  of calls before removing errors. On hits,
  38.40% of answers had never been returned
  earlier in the stream. Exact memoization
  saved 0.00%. Discovery alone cost 75.95%
  extra calls over answering its queries directly.
  The original teacher refused 8.14% of unseen
  requests and the cache agreed on those.
* Over the full alphabet the error rate was
  0.036% on later stack, plus 0.002% where a
  teacher refusal became an answer. The procedure
  uses a count of the literal 1. The learner
  found an apparent dependence on multiplicities
  that omitted the value being counted. On
  earlier Python text, 0.009% got a different
  answer. A case-insensitive palindrome test
  treats `W5w` as a palindrome. Distinct
  symbols at either end need not be equivalent
  in the representative string. Both failures
  survive restricting the cache to unchanged
  answers. Position alone made neither mistake.
* At length 64, returned values agreed but
  0.18% of earlier stack requests got an
  answer where the teacher refused. The later
  stack teacher refused 37.98%. Call savings
  there fell to 5.74%. The bounded interface
  does not distinguish why a request failed.
  The later Python panels are narrow. They
  showed no incremental gain from translation.
* Registration `c16ee696`. See
  `d28jl-frozen.json`, `d28jl-results.json`,
  `launch/d28jlorbit.py`, `launch/d28jltoy.py`,
  `d28jltoy.log`, `launch/d28jlgrid.py` and
  `d28jl.log` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Before restricting what can be reused

A cacheable answer can be **a function of
length** or **an instruction to copy particular
symbols**. Drop every other rule. This is a
response to the observed errors. The new
question is whether the restriction transfers
across requests, including cases chosen to
expose dependence on particular values.

* Keep the same teacher collections and
  encodings. Vary the discovery palette and
  requests using seed 145396. Accept an unchanged
  answer only for the distinct-names-by-position
  encoding. Drop exact sorting. Fit a separate
  length-only control. Compare with all the
  original options on the same data. Freeze
  choices before querying the test streams.
* Check disjoint and mixed symbols through
  length 32, then every symbol alone and every
  ordered pair including duplicates. Add an
  independent stream with a different mixture
  of lengths, repeated patterns and near misses.
  Keep length 64 separate. Test on all teachers.
* Require at least 10% calls saved on later
  stack unseen symbols, at least five points
  over length alone and **no** disagreement
  including refusals across domains through
  length 32. Then time a repeated service
  using the bounded teacher and a cold cache
  including discovery, against direct batched
  calls. Otherwise analyze the failures first.
  Prefix `d28jm`. No synthesis grades.
  2026-12-29 Pacific.

## Changing the palette exposes other exceptions

![Errors with fresh discovery inputs](../reports/learning-value-20261221/rare-symbol-exceptions.png)

**The restriction fails.** Keeping only answers
that depend on length or can be reconstructed
by copying symbols saves 10.83% on unseen
requests to later stack programs after
excluding every mismatched procedure.
Length alone saves 3.13%. But 0.064% of
the requests got a wrong answer, and that
includes the simplest form of copying by
position.

* On earlier stack, a count of the literal
  2 looked constant and a procedure that
  subtracts such a count looked like copying.
  On later stack, a filter deletes the literal
  3. Another procedure depends on the square
  of a minimum and failed on a pair including
  −1. Both had passed the check for copying
  by position. The teacher received symbols
  during testing that were absent from the
  discovery palette.
* Testing every singleton and ordered pair
  exposed the later failures but missed an
  earlier one. The mixture with perturbed
  sequences exposed them all. No differences
  on Python procedures. The restricted rule
  preserved all refusals, also at length 64.
  The unrestricted one gave an answer on
  0.057% of later stack requests in the
  perturbed mixture where the teacher refused.
* Registration `a24e7ece`. See
  `launch/d28jmgrid.py`, `d28jm-frozen.json`,
  `d28jm-results.json` and `d28jm.log`
  in the same directory. Same collections,
  new probes. No timing. 2026-12-29 Pacific.

## Before choosing challenge inputs from earlier procedures

What another program spontaneously **produces**
may be just the value the next program **tests**.
Try to learn which symbols the language treats
specially. The procedure to be accelerated still
supplies no code or traces.

* Use ordinary calls to earlier procedures
  on each domain to count the share of output
  symbols absent from their input, by symbol.
  Give each procedure with such outputs equal
  weight. Retain the eight most common. Fix
  tie order randomly and freeze before learning
  any cache rules. Results on earlier procedures
  are descriptive. Later procedures test transfer.
* Start from the restricted cache rule. Challenge
  it on short inputs that contain these symbols
  in several positions, with repeats, among
  themselves and with a symbol from discovery.
  If any answer or refusal disagrees, abstain
  on the entire procedure. Compare no extra
  check, random symbols, the middle of the
  alphabet, and every symbol. Compare direct
  calls needed for challenges. Keep the larger
  check independent of the ranking.
* Use the last discovery seeds, then fresh
  ones (317112, 528654, 913848). Check
  disjoint-from-initial and full alphabets,
  short inputs and perturbed patterns through
  length 32. Challenges can touch symbols
  outside initial discovery. Report any exact
  input overlap. Evaluate the same requests
  for every method. Keep length 64 separate.
  Save challenges and decisions before testing.
* I expect a reduction of at least 80% in
  wrong values for later stack relative to
  random, with under 10% relative loss of
  error-free savings. Also check whether the
  simpler middle works just as well. Time
  only an error-free rule, counting all costs.
  Use the cheaper rule if both work. This is
  a test of learning a shared prior about
  possible exceptions. No new synthesis data.
  Prefix `d28jn`. 2026-12-29 Pacific.

## Earlier programs anticipate numeric exceptions and miss spaces

![Which symbols to challenge](../reports/learning-value-20261221/symbols-to-challenge.png)

**Learned challenges succeed on stack and fail
to travel.** Testing symbols often produced by
other programs reduced later stack value errors
by 100% relative to random challenges. The
middle of the alphabet did just as well.
The learned test missed spaces, leaving
0.1861% wrong on later text versus 0.1239%
with random challenges. Only testing every
symbol caught all observed exceptions across
domains, including refusals and length 64.

* Earlier stack searches often produced
  0, 1, 4, 9, 2, 6, 3 and 8 without the
  input containing them. The extra checks on
  these values cost 3.92% of initial discovery
  calls on later stack, excluding learning
  the ranking itself. Full coverage cost 46.55%
  extra. On later Python text that rose to
  226.17%. Functions like stripping spaces
  looked like identity on the discovery
  palette when it omitted space.
* Counting only procedures correct on all
  checks through length 32, savings on symbols
  outside initial discovery held at 10.83%
  for later stack. Additional checks can see
  the test alphabet. At most 3.44% of those
  stack requests also appeared as challenges.
  The highest exact overlap anywhere was
  5.15% on short text. No test stream
  contributed answers to the cache.
* Equal weight per discovery seed. Short
  requests dominate the pooled value errors.
  On the mixture without that panel, random
  challenges left 0.0392% wrong on later stack.
  These are selected procedures on bounded
  inputs. Passing finite challenges gives
  no guarantee of equivalence.
* Registration `faba7ac3`. See
  `d28jn-prior.json`, `d28jn-results.json`,
  `launch/d28jnprior.py`, `launch/d28jngrid.py`
  and `d28jn.log` in the same directory.
  Each seed's frozen decisions and results
  use its seed after the prefix.
  2026-12-29 Pacific.

## Before timing learning and reuse on a service stream

Use the full alphabet challenge from the
previous comparison. Can a black-box learner
repay the teacher and decoder on ordinary
requests? This measures repeated use of
solutions independent of the cost to synthesize
them in the first place.

* Freeze the discovery configuration at seed
  317112, which exposed both numeric and text
  errors. Relearn from scratch in each cell.
  Reproduce all decisions before interpreting
  timings. Allow short-circuiting only when it
  reproduces the registered choices.
* Use fresh distinct requests of lengths 3
  through 32, ordinary, repeating, perturbed
  and from small subsets of the full alphabet.
  Remove discovery and challenge inputs. Use
  seed 598652. Start every procedure with an
  empty cache. Measure cumulative cost through
  1k and 4k requests per procedure. Continue
  to 16k for later stack if it still costs
  more at 4k, but execution alone saved at
  least 5% on both clocks and the observed
  rate predicts repayment by then. No
  continuation on a disagreement.
* Compare directly calling the same bounded
  teacher on batches with learning, setting
  up the cache and serving identical batches.
  Use each procedure once in each collection,
  including those without a rule. Count setup,
  all probes and fallbacks, lookup and decoding.
  Exclude process startup, input generation
  and external checks including answer digests.
  Compare CPU and elapsed, rotating order
  across fresh processes. Check values and
  refusals against the direct teacher.
* Look for 5% savings net of learning on later
  stack with agreement everywhere. Report
  earlier stack and both Python collections
  separately, even if slower. No use inside
  synthesis. Prefix `d28jo`, 2026-12-29 Pacific.

## Learning eats most of the saving

![Payment for discovery and execution](../reports/learning-value-20261221/paying-to-translate-answers.png)

**Stop here.** Later stack saved 5.53% CPU
during service, falling to 1.32% including
learning. Elapsed fell 1.30%. Both timings
missed the target. The full job cost more
on every Python collection despite the
much larger potential call savings.

* CPU savings after learning costs on
  later stack ranged from 1.03% to 1.61%
  across orders. Earlier stack saved 4.35%
  CPU and 4.33% elapsed overall. At the
  first checkpoint every method had cost
  more than direct execution. Full cost on
  later stack was already below direct at
  the end, so the registered continuation
  for an unpaid learner did not apply.
* Computed discovery probes in stages to
  eliminate losing rules early. Charged
  preparation of questions, challenge
  queries on all symbols, calling the teacher
  for representatives, compiling a decoder
  for each answer and translating it on
  demand. Every chosen rule matched the
  frozen choices and all answer digests
  and refusal counts matched direct calls.
* Equal demand per procedure. The teacher
  includes conversion costs at the Python
  boundary. This result says little about
  a different mix of requests or a cache
  inside the interpreter. No synthesis change.
  Documentation work and compilation of an
  independent check overlapped part of
  the second timing order. The small net
  differences deserve caution.
* Registration `ce684710`. See
  `d28jo-first.json`, `d28jo-results.json`,
  `launch/d28jocache.py`, `launch/d28jocell.py`,
  `launch/d28jogrid.py` and `d28jo.log`
  in the same directory. 2026-12-29 Pacific.
