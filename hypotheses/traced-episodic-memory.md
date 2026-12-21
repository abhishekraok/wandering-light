# Can remembering which decisions worked replace refitting?

## Before the memory pilots, 2026-12-21 Pacific

**Prediction.** Similar problems often need similar building
blocks even when their complete programs differ. A memory of
decisions should improve on the global model by predicting rare
operations or approximate it at much lower training cost. Use
the [episodic control](https://arxiv.org/abs/1703.01988) idea
of keeping accessible traces of previous decisions. Mix a
neighbor prediction with a fitted distribution as in
[nearest-neighbor language models](https://arxiv.org/abs/1911.00172).
Here each memory stores a shown problem representation and the
operations used by the search. No whole answer is replayed or
added to the search.

1. Start with the same archive, vocabulary and [counterexample
   student](traced-counterexample-teacher.md). Index its
   training problems by the existing normalized feature vector.
   Use squared Euclidean distance, also try cosine similarity
   or distances between the student's predictions. Each value
   is a distribution of words used in that solution. Combine
   the closest matches, weighted inversely by distance or via
   a local exponential kernel. Try neighborhoods of 4, 16 and
   64, averaging with a global distribution at memory weights
   25%, 50% and 80%. Try distance-dependent trust if appropriate.
   Compare to the unmodified student and marginal frequencies.
   Remove any need to fit weights by backing off directly to
   the marginal. Also check a shuffled association between
   questions and programs and information limited to types
   and argument counts. Keep the same marginal, label mass,
   features, search and library wherever applicable.
2. Compare on tune, then on the existing held-out training
   folds, retraining only on the allowed groups. Try transfer
   after training only on KodCode. Use the standard delayed
   search, lifted words, 10% joins, 10k and 50k proposals
   and 20 ms with 50k ceiling. Count all lookup time. Compare
   cheaper controls with more search (12.5k, 15k, 20k or
   60k, 75k, 100k as needed). Repeat promising deadlines in
   both orders. Report memory footprint and preparation cost.
3. Require a gain of 1.5 points on tune at a matched budget,
   positive on 4+ steps and no more than half a point lost at
   the other attempt cap, or 15% less solver CPU and wall with
   no solve loss. A simple memory alone also merits a check if
   within a point on average and it cuts the cost of preparing
   the policy after mining by at least half. For that case,
   also compare the [learner on a stream](traced-stream-learning.md)
   at full cost, starting with the first shuffle. Require the
   sign of any solve improvement to hold overall and at 4+
   both on the pooled groups and beyond whole-program replay
   for a claim of transfer. Treat the latter as a check on
   the overall rate in that subset. Do not tune on dev. No
   training on tune or evaluation problems, no locked test.

Keep the pilot code, metadata, costs and regrades in
`checkpoints/traced-open-20261220/` in the main checkout.
