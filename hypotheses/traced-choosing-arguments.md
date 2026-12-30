# Can the learner simplify a problem by removing irrelevant inputs?

## Before searching over smaller sets of arguments

A program that uses only some inputs must give
identical answers on examples that agree on all
of those inputs. An extra argument could restore
a [lost distinction](traced-preserving-distinctions.md)
inside a stack program. Here the solver **chooses**
to solve a smaller problem first and can check
that it still contains every required distinction.
Dropping an input affects every possible path,
including paths that would never read it. The
question presented to the learner also changes.

* On `stack_pbe_traced_v1` training, exclude each
  scored source group from practice. Rebuild the
  [20k learner](traced-sampling-deep-practice.md)
  and reproduce its forward programs at 10k and
  50k. Keep ordinary search as a candidate.
  Try every nonempty proper subset that retains
  all required distinctions. Use only shown
  examples. Predict new action prices from that
  projection. Also try the original prices.
  Lift each program to the original input positions
  and replay it. Save choices before grading.
* Learn to rank projections using only earlier
  verified solutions. Use the [input model](traced-learning-input-dependencies.md#variable-use-is-predictable-on-the-saved-archive)
  to estimate each argument's chance of being read.
  Prefer the feasible subset with largest product
  of inclusion and exclusion probabilities. Compare
  to taking the smallest eligible subset and the
  original settings. Test taking the preferred
  proper subset only on a blank and trying it
  first only if it outranks the full set. Fall
  back when the chosen search fails. Show the
  separate gains and losses including incorrect
  submissions. Intervals pair by generating group.
* This first screen gives each problem view
  the entire limit. Charge all their attempts,
  including failed searches. Also show an oracle
  allowed to select the answer after grading to
  measure how much the ranking could help. I
  expect at least one extra point of solve rate
  to be available from these views at 10k.
  Continue to the combined solver if a choice
  gains at least 0.50 points with a positive
  change at 4+ at either limit or the oracle
  recovers at least 1.00 point at both. Require
  a further comparison with all practice, fitting,
  extra search and verification charged against an
  equally expensive direct solver before deployment.
  No dev or test. Prefix `d28qq` in the main
  checkout's `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
