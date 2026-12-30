# Can separately learned updates handle mixtures neither learner saw?

## Before combining two local programs

[Learning an incremental rule from requested answers](traced-learning-changes-of-state.md#replaying-the-reusable-prefix-learner)
allows a program to handle new sequences over
a familiar alphabet. Suppose two installations
learned from different sets of symbols. Can we
merge their programs for sequences that cross
the boundary, **without replaying their data**?
[Combining search policies](traced-merging-skills.md)
does not have this requirement. Here each new
sequence may exercise a new interaction.

* Split the original ordered alphabet, integers
  from −50 to 50, into disjoint parts. Compare
  division by sign, parity and a matched random
  split. Repeat for the [irregular alphabet](traced-learning-changes-of-state.md#all-pairs-pass-on-a-range-where-longer-requests-fail)
  by rank, parity and a matched random split.
  Train on each side from scratch, using the
  public learner and the same [workload](traced-learning-changes-of-state.md#before-learning-directly-from-answers-that-were-requested)
  as before. Match the trained rules by teacher,
  with no access to the teacher code. Include
  the same full inventories of stack and Python
  number programs and fresh orders. Seed 68149265.
* Merge rules of the same operation by taking
  the union of their tables. A different operation
  or a refusal on either side precludes a merge.
  Keep the original specialists unchanged for
  unmixed inputs. Compare leaving mixed requests
  to the original program, and a joint learner
  starting from actual mixed answers at equal
  total initial histories. Verify local as well
  as combined rules. Report compatibility,
  correct coverage and any loss relative to
  joint practice.
* Test the merge alone and with new cross-checks.
  For every symbol choose a partner from the
  other part. Prefer a different nonempty
  contribution, then one that differs, then any
  partner. Ask the ordinary short and long
  reversed probes. Also test equal-cost random
  partners, and short checks alone. Compare
  calls and symbols **after** the two learners
  exist against the cost of a joint fit with
  fresh replies, and show the cost when the
  joint histories are needed anyway. Do not
  charge mixed validation to old specialists.
* Freeze all proposals before the independent
  stress audit. Check every ordered pair of
  symbols, including repeats in blocks of
  length 3, 8 and 16. Include random, constant,
  alternating and forced cross-boundary sequences
  through length 32. Require complete agreement
  including unavailability for any claim of a
  correct replacement on this panel. This is
  a test of a finite population, without a
  guarantee on arbitrary sequences.
* Expect sign and parity to expose more false
  mergers than a random split, with fewer errors
  after crossing the boundary deliberately.
  Seek 100% audited accuracy, at least 90% of
  the joint learner's correct coverage on each
  machine and lower cost in both queries and
  symbols than collecting fresh responses.
  Credit deliberate partners over random ones
  only on an actual difference. No timing, dev
  or solve claim. Prefix `d28ot`, evidence in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
