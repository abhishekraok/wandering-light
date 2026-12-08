# Does verified solver usage identify removable primitives?

**Conclusion.** Usage measured one solver's demand on one distribution. It did not establish semantic redundancy. The exploratory 116-word basis was never promoted, and its exploratory retraining artifacts were deleted.

An 84k unique TypedList-walk corpus balanced 12 input types and nominal lengths 1–5, with identities, constants and duplicates filtered. On the 72k discovery/validation tasks, the legacy solver verified roughly 31k solutions (43%) using about 62k calls. The old narrow benchmark gave roughly 85%, or 77% under comparable filters. The difference reflects a changed input distribution. Even with filtering, subsequences shortened roughly 22/50/71/84% of walks of nominal length 2/3/4/5. Inspection identified two no-ops, an alias of `repeat`, and a frequent two-call macro candidate. Two primitives had zero successful calls, which also could reflect solver failures.

Sources [basis usage and retained run links](../reports/basis-library-20260815/README.md) · [basis identities](../wandering_light/basis_sets) · [basis growth experiment](basis-growth-mdl.md).
