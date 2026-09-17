# Final v2 configuration and real-graph model smoke

Status: **passed**. This is a CPU integration check with fresh random weights, not a trained-model experiment.

Generation: `bounded_identity_v2_minocc100`. Elapsed time: 12.49 seconds.

| System | Instantiated parameters | Entity / predicate head classes |
|---|---:|---:|
| Direct-Passive | 27,336,412 | 3,045 / 483 |
| Direct-Factor | 48,587,863 | 3,045 / 483 |
| Candidate-DP | 48,587,863 | 3,045 / 483 |
| Candidate-C | 89,093,464 | 3,045 / 483 |
| Candidate-SR | 41,291,886 | 3,045 / 483 |

Candidate-DP shares the checked Direct-Factor architecture; its objective has separate unit coverage. Candidate-SR totals include its own configured graph encoder and scoring modules, but exclude the separate proposal model.

The first two actual core training graphs pass single/batch forward parity, legal output-mask checks, and ordinary post-gold versus target-free edit-logit parity. Candidate-C and Candidate-SR pass packed versus independent candidate scoring. The ordered post-gold projection distinguishes action swaps.

One actual `val_unexpressible` graph contains negative historical-output targets. Each inference backbone produces identical legal logits with those targets present or removed, without running the post-gold branch. Candidate-SR's actual graph-encoding path also produces identical embeddings with targets present or absent.

No optimizer steps, parameter updates, checkpoint loading, or checkpoint writes occurred. These counts describe the instantiated final configurations and do not establish parameter matching or model quality.

Full checks, source indices, configuration/model-code hashes and graph provenance: [model_config_smoke.json](model_config_smoke.json).
