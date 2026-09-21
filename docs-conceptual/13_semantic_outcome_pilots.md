# Matched semantic-outcome pilots

The next study tests whether bounded candidate-validator risk improves the historical-fidelity versus evidence-preserving-repair frontier, and whether factor A1 improves that frontier over passive B0 under the same objective and decoder.

Both architectures retain the completed 400-wide, configured four-layer, dropout-0.17 backbone. Each is fine-tuned from its own selected full-data checkpoint with fresh optimizer at learning rate 1e-5. The first wave has four validator-risk weights (0, 0.1, 0.3, 1.0), with three full-data epochs each. Current factor auxiliary supervision stays unchanged. Risk weights inside each positive-weight run are primary failure 1, conditional secondary regression 0.5, and post-edit base disappearance 1. Candidate score temperature is 6; candidate caps are identical. Zero-weight runs continue the original objective without computing the unused safety branch.

Before training, label-blind validation candidate oracles must show safe, preserving alternatives missed by model selection, and the validator-risk gradient must reach model parameters. Argmax and candidate-score decoding are both reported. Candidate-only gains must not be attributed to learning.

Validation diagnostics use a frozen sample of 128 rows per family, seed 91427. Counts are weighted by inverse inclusion probability for population estimates; per-family results and raw rows are retained. These estimates screen pilots and are not full-validation or test results. Model choice retains the nondominated fidelity/EPPF points among configurations with PFR no more than one percentage point below the corresponding parent's candidate-decoded validation estimate, SRR no more than 0.0002 above it, and checkability loss no more than 0.005 above it. These fixed screening tolerances are exploratory, not safety guarantees. Full validation must confirm any proposed promotion before test evaluation.

Every epoch is preserved. Combined validation loss is retained for monitoring and legacy checkpoint artifacts but does not select the scientific winner. No test evaluation or new data filtering occurs in this wave. Further ablations, full-validation promotion and independent-seed replication follow review of these pilots, rather than automatic expansion of the grid.

See the [execution guide](../docs-technical/18_semantic_outcome_pilots.md).
