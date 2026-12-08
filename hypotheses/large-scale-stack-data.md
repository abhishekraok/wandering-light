# Does scaling synthetic stack-program training data improve verified solver coverage?

The generator produced 68,499 reference-checked behaviours and 1,095,984 task views. Most rows recombined 23 transformations or drew on 39 named algorithms. In a finite shared test bank, 31.2% of programs had a neighbour matching at least 95% of outputs. That measures similarity on the sampled inputs.

On the frozen 1,800-task v4 set, the old-data control verified 15 behaviours and 584 tasks. Mixing in new programs verified 17 behaviours and 586 tasks, gaining 77 tasks and losing 75. Raw held-out grading alone instead favoured the control, 640 to 605. The mixed arm took 16.45× more optimizer updates at the same epoch, one seed. Attribution to data volume remains open, as does generalization to longer programs under a search deeper than 48. The diversity audit ran; a matched-update training comparison and second seed did not run in this campaign.

The study and release manifest are preserved on a separate branch.

[Pinned report and measurements](https://github.com/abhishekraok/wandering-light/blob/22f47a7bc3b1472d93e01a32ffbded146e2a6c39/reports/pbe-scale-20261024/README.md) · [large-scale-stack-pbe (#188)](https://github.com/abhishekraok/wandering-light/issues/188)
