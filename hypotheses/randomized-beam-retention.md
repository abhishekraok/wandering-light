# Does adding noise to beam retention recover verified training behaviours?

The experiment added one nat of Gumbel noise to retention scores and compared against ordinary width-64 beam search on 24 hash-selected v4 training skeletons. Both used the same trained checkpoint with library replay off. The target was at least two additional verified behaviours at the median and no paired coverage loss.

Every one of three paired searches verified 7/24 against 8/24 for the control. The candidate lost `running_minima` and gained nothing. Its median solve-time ratio was 1.005. Park this noise setting. The repeats vary the search, not the trained policy.

[Archived evidence](https://github.com/abhishekraok/wandering-light/blob/d8cb60578854197fe1e1f0a5646d1b3b06a91fff/reports/gumbel-retention-screen-20261015/RESULT.md) · [gumbel-retention-screen (#183)](https://github.com/abhishekraok/wandering-light/issues/183)
