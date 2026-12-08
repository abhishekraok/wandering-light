# Does pricing execution fuel change shortest-path labels?

**Conclusion.** Zero labels changed in the historical loop subset. The broader question remains open on tasks where the program builds its own quotation and runs it on varied inputs.

The weighted verifier ordered programs by `length + log2(fuel)` and compared them against the unit-step certificates in the retired v2 stack corpus. All 101 tested labels were unchanged (maximum cost difference 0 bits). Selection was by witness containing `map`, `fold` or `filter` across eight input tuples. Ninety-five witnesses came from three families that supplied quotations, and six were outside those families. The verifier charged one bit per op, requiring more than a 2× fuel reduction to justify one extra op. Pricing each token as a choice among 26 ops would instead require more than 26×. The lists were short in either interpretation. The original scope claim of a general test of loop programs was withdrawn.

Sources [weight-paths-computation-cost (#45)](https://github.com/abhishekraok/wandering-light/issues/45) · [fuel recertification report](../reports/stack-machine-basis/cost-recertification.md) · [scope correction](../docs/STATUS.md#superseded).
