# Can a score threshold retain more known successful paths than the top 32?

The planned comparison used the same width-64 training frontiers for both retention rules, with mean retained slots capped at the top-32 rule’s cost. It would have measured reference-path survival before committing to a full search experiment.

**Incomplete.** The verifier-authoring job timed out before the corpus measurement. The design and synthetic checks survive on the archived branch. Neither rule has an observed advantage in this study.

[Archived evidence](https://github.com/abhishekraok/wandering-light/blob/b2e03994c0ad7ef2f69df6a546fab4784f6017de/reports/score-gap-feasibility-20261003/DESIGN.md) · [score-gap-feasibility (#180)](https://github.com/abhishekraok/wandering-light/issues/180)
