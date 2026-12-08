# Are top-level operations harder for the policy to predict than operations inside quotations?

Six checkpoints trained on short-segment programs were scored on matched operations in the training data. The prediction required both an excess of 0.25 nats and positive differences on at least 27 of 45 behaviours at the median seed for each encoder.

Top-level operations cost 0.32–0.79 extra nats across all six checkpoints. The two encoders had median excesses of 0.64 and 0.48 nats, but each reached only 26 of 45 behaviours at the median. The registered breadth prediction missed. The average excess is real on the measured examples. The comparison excluded operations at segment boundaries and did not measure search coverage.

[Archived evidence](https://github.com/abhishekraok/wandering-light/blob/d8cb60578854197fe1e1f0a5646d1b3b06a91fff/reports/capped-glue-loss-20261003/RESULT.md) · [capped-policy-glue-loss (#178)](https://github.com/abhishekraok/wandering-light/issues/178)
