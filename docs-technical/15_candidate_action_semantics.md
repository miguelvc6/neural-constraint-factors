# Candidate actions and slot-sensitive scoring

The 2026-09-16 semantic corrections remove an action-space restriction and a
representation ambiguity found by the [pipeline audit](../reports/semantic_audit_2026-09-16/training_findings.md).
These changes affect the model interface to the validators; they do not change
the candidate loss equations. Existing learned results require new training and
evaluation before comparison with this implementation.

## Shared bounded proposal space

`modules.candidates.build_candidates` is shared by Candidate-C, Candidate-DP,
and Candidate-SR during training and inference. Its `bounded_paired_v2` policy is:

1. Build bounded addition and deletion triple pools from proposal top-k and
   local, pre-edit heuristic patterns. Defaults remain 20 top proposal triples
   per operation, top 5 choices per slot, 30 heuristic triples per operation,
   and at most 3 values per heuristic position.
2. Project semantic heuristic triples into the frozen V1 role/constant
   vocabulary. Reject unexpressible triples, invalid slot classes, and duplicate
   output tuples. A small allowed-class set never falls back to the full
   vocabulary. Alternate proposal and heuristic triples within each pool.
3. Pair complete additions with complete deletions. Rank pairs by the sum of
   their six proposal logits. A best-first traversal of the two ranked pools
   returns at most the total candidate limit without materializing their full
   Cartesian product. Partial requested edits remain available in the atomic
   pools and preserve the existing symbolic unknown-handling policy.
4. Alternate add-only, delete-only, and paired requests, skipping duplicates,
   until reaching the shared `max_candidates_total` cap (80 by default).
   Exhausted pools yield their unused capacity to the remaining pools. Thus
   additions, deletions and replacements all have access to the same bounded
   search used by each candidate system.
5. With `include_gold=True`, supervised training may insert a missing target,
   replacing the final generated entry if the cap is already full. A target
   already present consumes no additional budget. Gold never changes atomic
   pools, pair rankings, or the generated inference set. Evaluation requires
   `include_gold=False`.

Keeping a total cap does not guarantee that any specific target or any valid
repair appears under learned logits. Complete single and paired targets are
structurally reachable: if the six proposal maxima equal a complete target,
that target appears within the first three candidates under the ordinary
positive source budgets. The regression suite tests this ideal-proposal
capacity separately from observed proposal recall.

## Ordered action representations

Candidate-C concatenates its six ID embeddings in the order
`ADD(subject, predicate, object), DELETE(subject, predicate, object)`, then
concatenates the graph representation before its chooser MLP. Its first linear
layer therefore consumes `7H` features. Direction reversals and exchanges of
addition with deletion can now receive different learned scores. Individual
and packed scoring use the same representation.

The post-gold auxiliary factor branch had the same permutation invariance. It
now concatenates the six gold-slot embeddings and projects `6H` features back
to `H` before the per-type post-edit heads. This branch remains training-only;
`forward_for_evaluation` does not read target slots. Candidate-SR already used
ordered concatenation and retains its scorer.

The semantic contract records `neural_action_encoding_version=2` and
`candidate_action_space_version=2`. Old chooser/post-gold checkpoints must be
retrained; silently loading their averaged representations is unsupported.

## Parameter-count implications

At unchanged output vocabulary and hidden width `H`, Candidate-C's first scorer
layer grows from `2H -> H` to `7H -> H`, adding `5H²` weights. The new post-gold
projection adds `6H² + H` parameters to each factorized model that allocates
that branch. With the canonical `H=400`, these increments are 800,000 and
960,400 respectively: Candidate-C adds 1,760,400 in total, while Direct--Factor
and Candidate--DP add 960,400. The post-gold branch remains unused during ordinary
prediction. Vocabulary changes can independently change embedding and output-head
counts, so these increments are not final whole-model totals.

The five canonical configurations do not impose parameter matching. Identity
configuration generation removes historical `expected_trainable_parameters`
constants, and training logs count the actual instantiated parameters after
enabling the chooser. The optional `--include-experimental` configuration named
`b0_parameter_matched` still uses an archived numerical gate comparing
50,110,102 with 50,072,465; it does not instantiate or retune corrected models.
That optional name and gate must not be cited as evidence of v2 parameter
matching. Any such comparison requires fresh counts with the final vocabulary
and architectures, followed by an explicitly matched configuration.

The final v2 configurations have now been instantiated on actual generated
graphs. Their [measured parameter counts and CPU integration checks](../reports/semantic_fixes_2026-09-16/model_config_smoke.md)
record the resulting sizes. Candidate-SR's count excludes its separate proposal
model. These measurements do not establish parameter matching or model quality.

## Coverage reporting and validation

`CandidateCoverage` observes an inference candidate set after its label-blind
construction. It reports exact output-slot target membership, candidate counts,
the presence of complete paired proposals, and target-action strata. Negative
target IDs identify unexpressible rows and are excluded from the expressible
exact-target denominator; their count is retained separately. This is exact
canonical output-tuple recall, not a symbolic repair oracle or a count of
semantically equivalent alternative role/constant tuples. No labels are fed
back into candidate construction.

`09_eval.py` and reranker inference persist this diagnostic alongside their
normal evaluation outputs. It must not be computed on training candidate sets
that include injected gold. Full V1 expressibility of the selected dataset and
actual candidate recall are distinct checks: a target can be representable
but absent from a finite learned proposal set.

Focused regressions in `tests/test_candidate_action_semantics.py` cover paired
inference without target access, equal train/inference generation before gold
insertion, caps, deduplication, pair rank correctness, slot-vocabulary bounds,
partial requests, coverage denominators, ordered scoring, and post-gold
encoding. Existing batched top-k and compact/full representation parity tests
also exercise the changed paths.
