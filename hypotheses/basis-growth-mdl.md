# Does a corpus description-length criterion find a useful macro basis?

**Conclusion.** Accepting every reusable word that reduces corpus description length did not converge and made certification much dearer. The criterion prices a fixed corpus encoding while leaving search branching unpriced.

Sequitur proposed repeated substrings of `deep-corpus-v1` witnesses. Named substrings preserve execution fuel, so the tested minimum-description-length rule only changes program bits. It admitted 120 of 7,369 rules in round one and hit its 400-round cap with 118→518 words, 137,140→87,190 corpus ops (36.4% less), and effective branching 17.84→105.42. The implied depth-6 search cost was 42,631× the base. Even three words traded 2.7% compression for 1.49× search cost. Sixty-eight accepted words were flagged as repetitions or digest projections. The acceptance threshold falls as the basis grows.

Sources [expand-basis-under-derivability (#41)](https://github.com/abhishekraok/wandering-light/issues/41) · [macro-mining report](../reports/basis-growth-20260824/README.md) · [candidate table](../reports/basis-growth-20260824/tables.md) · [candidate data](../reports/basis-growth-20260824/candidates.json).
