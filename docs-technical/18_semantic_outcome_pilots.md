# Semantic pilot execution

Research choices are in [the pilot protocol](../docs-conceptual/13_semantic_outcome_pilots.md).

`scripts/evaluate_semantic_pilot.py` reads only validation data. It verifies sampled row identities and shard checksums, runs deterministic BF16 at batch 32, accumulates candidate scores in FP32, and writes raw row predictions/events plus population-weighted summaries. `--oracle` evaluates the complete label-blind candidate pool and checks that gradients of validator risk reach real model parameters. It never updates model parameters or BatchNorm buffers. Candidate generation is passed contexts and proposal logits, with `include_gold=False` and without a graph or gold slots.

`09_eval.py --decoder argmax|candidates --evaluation-tag TAG` controls full-cohort decoding independently of saved training configuration. Decoder overrides reject incompatible chooser/policy/H2/replay modes. Both direct-safety training and candidate evaluation accumulate scores in FP32; model forward remains BF16. Existing finalized worktrees are preserved.

`scripts/run_semantic_pilots.py a30|h100` consumes a frozen `.runtime/semantic-pilots-v1/<host>-plan.json`. Each host has an exclusive queue lock. H100 waits for its earlier H2/transfer queue to finish. Source hashes and the parent checkpoint are verified. The script runs the parent oracle, then one epoch per weight in rounds.

Training uses the existing `--stop-after-epoch` and `--resume` recovery API. Exit 75 is expected only at the requested epoch boundary; saved optimizer, scheduler and RNG are restored for continuation. The runner exports every epoch into `models/<pilot>/epochs/epoch-NNN/` with its own checkpoint/config/provenance before running the shared validation diagnostic. After epoch three, a final resume writes standard completion artifacts without additional training. The standard minimum-loss checkpoint is not relabelled a semantic winner.

Logs and state are under `.runtime/semantic-pilots-v1/`. H100 exports checkpoints, configs, histories, diagnostics and logs directly to A30 `incoming/semantic-pilots-v1/h100/`, with a SHA256 manifest transferred last. Partial transfers do not delete remote evidence. Collection verification is required before treating incoming artifacts as consolidated results. Jobs run in remote tmux and do not depend on laptop uptime.

The fixed sample's raw rows and event numerators/denominators allow recomputation and paired comparison. The common inference protocol and sample seed must not change after inspecting pilot outcomes. Full validation, semantic frontier selection and later confirmations are separate from successful queue execution.
