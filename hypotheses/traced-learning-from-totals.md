# Can a solver discover a rule for each item from totals?

## Before searching over a hidden computation

[Learning from aggregate observations](https://arxiv.org/abs/2004.06316)
asks how to learn a rule for individuals when
only groups are labeled. Here a group is a
sequence and its label is the requested result.
A function learned elsewhere might solve part
of the problem even if we can never tell the
learner what that function should return.

The [indexed solver](traced-solving-inferred-questions.md)
can assign a target to each item. For a total,
evaluate local expressions in the contexts of
the items and keep their **whole columns**.
A distinction between two columns with the
same total can matter to the next operation.
Check a candidate's totals only when testing
for a solution. The problem of evaluating
expressions with local bindings also arises
in [bottom-up synthesis](https://web.eecs.umich.edu/~xwangsd/pubs/popl24.pdf).

* Start with the one-pass policy after ordinary
  100k search on tune and on excluded training
  sources. On the latter also start from the
  10% indexed reserve. Only attempt blanks with
  an integer answer and a list argument. Group
  items by the example they belong to. Try each
  distinct pattern of argument lengths. Give
  the local rule the scalar parameters, position
  and items aligned by position. Do not supply
  the answer, original list or a prefix of the
  target as an argument. Assemble an ordinary
  map and reduction at the end.
* Try sum, minimum, maximum and product in a
  shared forward search. Include empty example
  constraints. If a computation does not fit in
  the native panel, search on complete groups
  within the panel, then require exact agreement
  on every shown example. Require variation and
  a read of a local item or position. Report
  separately where an item was used. Check
  synthetic examples with hidden contributions,
  including an empty group, repeats, different
  partitions, varying parameters and an aligned
  second input. Compare with a direct evaluation
  of totals on the returned paths.
* Use 10k and 100k forward attempts per
  alignment. Transfer the action prices for the
  original question into the body. Compare fixed
  prices with and without the learned functions.
  Freeze visible candidates before independent
  replay. Retain up to eight matches per search,
  ordered by expression price, then encounter,
  with sum before other reductions. Score the
  first complete visible fit as well as perfect
  choice. Keep errors, absences and unsupported
  cases in the denominator. Incomplete runs
  remain unscored.
* Expect gains from a different search space
  even at fixed prices. Seek 0.25 points more
  solved overall or 0.75 points on 4+ over
  the indexed reserve, with at most 0.50 points
  more wrong overall, before a live timing
  comparison. For a learning benefit require
  improvement over the fixed primitive menu.
  If perfect selection alone adds at least 0.50
  points, test which information helps choose.
  These are opportunity screens. No dev or
  test. Artifacts in the main checkout under
  `checkpoints/learning-value-20261221/`,
  prefix `d28fe`. 2026-12-29 Pacific.

## A sum of squared differences is recoverable but rare

![An inferred rule for aligned inputs and the coverage limit](../reports/learning-value-20261221/learning-from-totals.png)

**The change in search space worked on a
narrow set. Learning added nothing here.** The
solver paired two lists by position, subtracted
their items, squared the differences and summed.
It saw only the lists and the total. The same
local program won in every comparison, including
the primitive menu at 10k.

| Start from | Blank | Eligible | Added correct | Added wrong | Perfect choice |
|---|---:|---:|---:|---:|---:|
| Ordinary on tune | 7.22% | 0.34% | 0.00% | 0.00% | 0.00% |
| Ordinary on excluded sources | 6.97% | 0.39% | 0.05% | 0.00% | 0.05% |
| Reserve on excluded sources | 5.94% | 0.39% | 0.05% | 0.00% | 0.05% |

* Eligible here requires varying displayed
  totals, an input list with a nontrivial length
  and at least two nonempty groups. The solver
  keeps the item columns distinct through the
  chart and compares the reductions with all
  group labels. Only the goal test can read the
  group identifiers and totals. The item rule
  gets the scalar parameters, index and items
  from lists with equal displayed lengths.
* On 4+ after the reserve the gain was 0.14
  points on 0.70% eligible. Going from 10k to
  100k with the learned prices raised extra
  attempts from 0.21% to 1.94% overall.
  Every actual panel fit. The native trial
  discards reductions overflowing a signed
  64-bit intermediate. Verified emitted programs
  separately with ordinary execution. The
  timing and selection thresholds were missed.
* Checked synthetic changes to group boundaries,
  repeated items, empty and long lists, aligned
  parameters and reducers. Recomputed every
  returned candidate's aggregate from its item
  outputs. Replayed frozen answers independently.
  See `d28fetoy.log`, `d28fe-frozen.json`,
  `d28fe-checked.json`, `d28fe-results.json`,
  `launch/d28fecreate.py`, `launch/d28fetotals.py`,
  `launch/d28fegrid.py` and `launch/d28fesum.py`.
  Registration `4f01d4ac`. 2026-12-29 Pacific.

## Before inferring a sequence without its boundaries

A total can also be a concatenated sequence.
Here every item emits a possibly empty list.
The learner sees the final sequence but no
segmentation. Can it learn to write the output
in pieces? [The error audit](traced-where-search-can-help.md#errors-arrive-early-and-blanks-cost-the-most-per-request)
shows substantially more unanswered lists than
there were eligible questions about totals.

* Keep the previous forward procedure with
  grouped supervision. Use the same training
  exclusions and tune. For a displayed flat
  list as the target, use each distinct input
  list length pattern as before. Also try
  iterating to a nonnegative scalar input,
  bounded by the interpreter's list limit.
  Allow equal-length aligned items, position
  and scalar inputs. Retain previously submitted
  answers. Try each alignment separately and
  report their overlap.
* Keep all complete observations that fit up
  to the same panel size, never dropping part
  of a group. An empty group must have empty
  output. Search a function returning a list
  for each context, without using the original
  lists. Compare the concatenation of all
  outputs against each group target. A list of
  exactly one item per step can also be
  produced with an ordinary map. Report how
  often a solution needs another length and
  whether lengths vary. Count the special case
  of deleting some of the input items.
* Use the same 10k and 100k budgets, menu
  comparisons, ordering and ordinary final
  grading. Check visible fits by running the
  program with map and flatten, then verify
  unseen answers for the frozen programs.
  Include synthetic examples with empty items,
  repetitions, changing group boundaries and
  unequal emission lengths. Track work including
  alignments tried.
* Expect output segments of varying length
  to contribute more than recovering ordinary
  maps. For a live cost test require 0.25
  points added overall or 0.75 on 4+, at
  most 0.50 more wrong, and a positive gain
  beyond unit emissions on excluded sources
  with the 10% reserve. For credit to a learned
  component require a gain over the primitive
  menu. Compare the gain possible with perfect
  choice. No dev or test. Evidence prefix
  `d28fh`. 2026-12-29 Pacific.

## No recovered answer needs a hidden boundary

![Headroom from learning where one output ends](../reports/learning-value-20261221/inferring-boundaries.png)

**Every recovered program emitted exactly one
value per item on the displayed inputs.** Allowing
empty and multiple emissions added 0.00 points
to the achievable solve rate. On excluded sources
after the 10% reserve, 100k search with learned
prices recovered 0.05% of all requests, 0.14%
within 4+, and added 0.00% wrong. It spent
21.38% extra attempts. The other settings
recovered nothing after the reserve.

| Start | Eligible | Input lists | Integer ranges | Either |
|---|---:|---:|---:|---:|
| Ordinary on tune | 4.12% | 0.69% | 0.34% | 1.03% |
| Ordinary on excluded | 3.65% | 0.19% | 0.05% | 0.24% |
| Reserve on excluded | 2.83% | 0.05% | 0.00% | 0.05% |

* Each gain is the share of the whole group
  accessible with perfect selection across
  menus and budgets. No overlap between the
  two origins of positions on recovered requests.
  With the reserve, the successful proposal
  used the learned prices but no learned
  function. No timing trial warranted.
* Searched on varying flat outputs with at
  least two nonempty input groups, no
  incompatible empty group and a nontrivial
  length. All searched groups fit in the panel.
  Tested placement of boundaries, repetitions,
  ranges and empty and multiple emissions,
  rechecked each local prediction against
  complete concatenations, then independently
  replayed the frozen programs. A program that
  emits one item on every observed input may
  do something else elsewhere.
* See `d28fhtoy.log`, `d28fh-frozen.json`,
  `d28fh-checked.json`, `d28fh-results.json`,
  `launch/d28fhcreate.py`, `launch/d28fhemit.py`,
  `launch/d28fhgrid.py` and `launch/d28fhsum.py`.
  Registration `c8be02e7`. 2026-12-29 Pacific.
