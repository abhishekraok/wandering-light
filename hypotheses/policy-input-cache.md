# Do exact encoder inputs recur often enough during search to justify caching them?

A simulated 4,096-entry least-recently-used cache counted repeated padded encoder positions within each task. Three repeats of a fixed checkpoint on 24 training skeletons put the hit fraction at about 8.1% each, below the 25% threshold for building a cache.

The profile includes instrumentation overhead and never served cached results. It rules out this proposed implementation under its reuse criterion. The fraction of total solver time a cache would save remains unmeasured.

[Archived evidence](https://github.com/abhishekraok/wandering-light/blob/d8cb60578854197fe1e1f0a5646d1b3b06a91fff/reports/policy-item-reuse-screen-20261015/RESULT.md) · [policy-item-reuse-screen (#184)](https://github.com/abhishekraok/wandering-light/issues/184)
