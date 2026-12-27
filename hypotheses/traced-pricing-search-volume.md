# Can the number of competing programs teach search prices?

## Before optimizing the size of the search, 2026-12-26 Pacific

**Try predicting the cost of discovery.** Predicting
[the words used in a solution](traced-fragment-search.md)
rewards making its operations cheap. It can also
make a very large family of other programs cheap.
[Training against sampled competitors](traced-learning-progress.md)
had this problem. Try charging for the entire searchable
family. The motivation is [Levin Tree Search with Context Models](https://arxiv.org/abs/2305.16945),
which uses a bound on search effort as a loss. The
following proxy is for bottom-up enumeration.

Give each word unrounded price −2 log p, and each
read price 3 as in the solver. At a positive t, weight
each symbol by exp(−t × price). Write V, U, B for
the sums of these weights over leaves (including one
read per input), unary and binary words. The sum of
the products over all finite, ordered, untyped trees
is the least nonnegative solution of

    Z = V + U Z + B Z².

At the unique t with U + 2√(BV) = 1, this is √(V/B).
If the known solution costs C, every tree that is as
cheap or cheaper contributes at least exp(−t C). Thus
**t C + log Z** bounds the log of their number from
above. Take gradients through t. An extra cheap binary
choice can increase the cost of finding many solutions.

This is a bound for the simplified grammar only.
The real chart rounds and clips prices, checks types,
drops invalid executions, merges equal values and
sometimes works backwards. A second conjecture is that
the expensive branch of a solution can dominate the
search when the solver can join both operands at the
end. For the handwritten inverse menu approximate C
in that case by the **larger** of the two subtree
costs, with no charge for the last word. This is a
heuristic even for unrounded costs.

* Use the [unchanged paths](traced-learning-from-program-variations.md)
  that trained the corrected student. Restore the
  same prior, normalization, label weights, regularizer
  and fitting budget. Compare ordinary likelihood,
  the volume loss, an equal blend, and replacing
  the total with the larger branch in each of the
  two pure objectives. Ignore read-only targets.
  Confirm the unchanged fit and tree reconstruction.
  Use no extra practice, new features or new search
  code. Report CPU and elapsed for fitting separately.
* Test **tune** at 10k and 50k with the same calls,
  prices derived from the new weights, lazy execution,
  cache and 10% handwritten joins. Compare solve,
  4+, wrong answers and both clocks. Regrade. Predict
  an improvement especially at 4+ for the blend or
  the combined change. Require a point of solve gain
  with improved 4+ at one budget and at most half a
  point lost at the other, or 10% lower search CPU
  with equal or better solve at both limits.
* A survivor must then pay the full training bill,
  including all earlier searches, on excluded training
  groups. Give the cheaper alternative more search at
  10%, 25%, 50%, 100% and doubling to cover CPU and
  elapsed. Require a positive paired 95% lower bound
  on the improvement at covered cost by generating
  program, better 4+ and agreement across timing orders
  before considering dev. No locked test. Private
  evidence prefix `rk` in `checkpoints/learning-value-20261221/`.

## Lowering the syntactic bound barely moves solves

**Keep fitting the action probabilities.** The volume
fit lowered its penalized training loss by 1.08% from
the original solution. Counting only the larger branch
in that loss improved its own objective by 2.58%.
The latter gained 0.34 points at 50k without improving
4+ and lost 0.34 points at 10k. None meets either the
solve or efficiency threshold. No excluded-group run.

| Fit | Tune 10k | 4+ | Wrong | Tune 50k | 4+ | Wrong | Fit CPU / elapsed, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original objective | 71.48% | 59.29% | 15.81% | 73.88% | 64.60% | 16.15% | 4.13 / 4.32 |
| Volume | 71.82% | 59.29% | 15.46% | 73.54% | 62.83% | 16.49% | 7.05 / 7.30 |
| Equal blend | 71.13% | 59.29% | 15.81% | 73.20% | 62.83% | 16.84% | 7.16 / 7.41 |
| Larger branch | 71.13% | 58.41% | 16.15% | 73.88% | 64.60% | 16.49% | 4.88 / 5.10 |
| Volume and larger branch | 71.13% | 57.52% | 16.49% | 74.23% | 64.60% | 16.49% | 7.74 / 8.00 |

The last-step approximation applied to 18.18% of
the training expressions. The volume fit's largest
absolute error in the root equation was below 10⁻¹⁴.
Synthetic checks covered derivatives and the bound on
explicitly enumerated trees. The ordinary refit recovered
the original programs and attempts exactly, and all
grades replayed. Search CPU on the new fits rose
3.5% to 6.1% at 10k. At 50k the best saving was 5.4%
with the branch change alone. Single timings.

See `launch/rankfit.py`, `launch/rankfit_test.py`,
`launch/rank-loss.sh`, `play0-moves.npz`, `rank-loss.log`,
`rk-*.npz` with diagnostic metadata, `rk10-proof.json`,
`rk50-proof.json` and `audit-rk{10,50}.json` in the
same directory. No dev or test. 2026-12-26 Pacific.
