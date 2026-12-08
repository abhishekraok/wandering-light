# Would an online text stream provide a better objective for learning reusable programs?

**Status.** Design discussion. The proposal replaced fixed independent PBE tasks with an ordered stream and measured bits per byte at a compute budget. The aim was to price reuse directly and remove the synthetic task generator. Guards, fuel and structural identity could carry over. Text-native actions and a bridge from deterministic programs to predictive distributions remained open design choices. No text-compression experiment using this stack search was run here. The v4 clearance metric instead priced reuse over an episodic task set.

Sources [moving-arena-induce-text (#88)](https://github.com/abhishekraok/wandering-light/issues/88) · [stack-machines-against-register (#52)](https://github.com/abhishekraok/wandering-light/issues/52) · [clearance metric](../docs/metrics.md#cost-to-clear).
