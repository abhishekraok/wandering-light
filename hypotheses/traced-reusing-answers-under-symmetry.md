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
