# Identity-preserving bounded generation

The [decision record](../reports/bounded_validator_identity_and_dataset_decisions.md)
defines the research contract. This page describes the implementation; the
[execution log](../reports/implementation_and_validation_log.md) records its
current verification and completion status. The [completion report](../reports/identity_generation_summary.md)
contains the verified full-generation counts, label balance, and artifact links. Old manuscript results and graphs
are not corrected-generation evidence.

## Provenance and regeneration

All outputs stay in this checkout. The original repository is read-only.
Run the importer before any generation:

```bash
.venv/bin/python scripts/import_identity_provenance.py
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py \
  --stage pilot --output data/interim/identity_pilot_minocc100 --rows-per-family 4
```

The importer authenticates the coverage and V1 manifests against commits
`8582c5418965690eb8cfdeb454ca43cef00c662a` and
`3f256b68efbaad7b905644240e2aa78ffed9983f`. It hashes every consumed artifact and
working raw shard, and reconciles all source keys, parent rows, split assignments,
and old-sample flags. `data/provenance/identity_v1/import_manifest.json` contains
portable destination paths and original provenance. Absolute paths embedded in
copied historical manifests are evidence, never output instructions. The
documented historical aggregate-manifest mismatch is retained and that file is
not an input. No old graph topology or secondary labels are reused.

The builder exposes `prepare`, `label`, `materialize`, and `graphs` stages in addition to
the small pilot. Full generation is gated on the regression suite and a resource
pilot; consult the execution log before treating any directory as complete.
Chunk manifests bind their inputs to encoder, registry, hierarchy, vocabulary,
and code fingerprints. Existing incompatible chunks cannot be silently resumed.

Use `--stage pilot --sample-size 1024` with a separate output directory for a
uniform resource sample (seed 20260916). Production `graphs` writes gzip-compressed
torch shards. The ordinary graph loader recognizes `.pt.gz` and manifest-ordered
shards. Core and unexpressible held-out graphs are stored once; broader verified
views list those shards in the same order as their row files. Each manifest
records full-file checksums, counts, and build contracts. Both flattened and
non-flattened edge views are retained because the configured models use the
latter. `IdentityGraphData` offsets predicate-node edge attributes correctly
when PyG batches graphs.

Use the identity driver for this generation; the legacy `src/06_graph.py` CLI
rejects identity datasets instead of emitting incomplete provenance. Its shared
`create_graph` implementation is still used by the driver. Reproduce the full
run in a fresh generation directory with the commands below. For an already
completed directory, use the verification commands. A changed driver cannot
resume completed chunks under their older code hash; use a new generation
directory rather than editing manifests. The execution log identifies the exact
saved driver used for this generation's labels.

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py --stage prepare --output data/interim/bounded_identity_v1_minocc100
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py --stage label --output data/interim/bounded_identity_v1_minocc100 --workers 8
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py --stage materialize --output data/interim/bounded_identity_v1_minocc100
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --stage rows
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py --stage graphs --output data/interim/bounded_identity_v1_minocc100 --workers 16
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py --stage graphs --workers 8
```

Row verification also installs byte-verified copies of the pinned registry and
hierarchy at the runtime paths used by training and evaluation. It fails if
different artifacts already occupy those paths. `--stage runtime` performs that
installation alone. Full row verification reconciles every parent and split,
checks selected semantic fields against authenticated raw sidecars, resolves
all expressible targets, and recomputes support and primary/secondary balance.
Graph verification hashes and reloads every shard and checks row/label alignment.
It also checks exact row-group coverage, unique stored shards, ordered broader
views, and the executed graph-code fingerprints. `--workers` controls parallel
source-record checks as well as graph reloading; it never changes the population.
The verification reports bind the dataset/generation manifests and verifier
source by SHA-256.

## Representation

`modules/semantic_identity.py` preserves the audited lossless parser. Canonical
strings distinguish entity/property terms, other IRIs, complete RDF literal
spellings, and scoped blank nodes. Literal language/datatype information is not
stripped. Blank-node spelling does not establish snak semantics.

`modules/identity_encoding.py` implements representation version 1 and grounding
version 1. Its semantic interner uses compact integers; its feature table is
frozen at the audited 98,873 entries. Interning a new semantic term does not add
an embedding. Distinct semantic terms can share the trainable UNK feature while
remaining different graph nodes and symbolic values. Padding and absent
operations use zero; UNK has its separate retained feature ID. No UNK reference
is legal in V1.

V1's original output numbers, six heads, roles, constants, and per-slot masks
remain frozen. Raw pre-edit roles ground output references. Historical raw
semantic targets are stored separately from decoder targets. An unexpressible
held-out component is marked `-1` in target metadata; it cannot be treated as a
supervised NONE/UNK target. Only core rows enter training.

`modules/identity_pipeline.py` constructs rows and labels. Supplied outgoing fact
maps and explicit witness subjects define represented subjects. A term appearing
only as an object does not acquire an empty complete fact map. Within represented
maps the agreed bounded closed-world policy still applies. The immutable
fixed-cutoff hierarchy stays symbolic background, outside neural node inputs.

The existing graph builder now receives semantic IDs and obtains embeddings
through the separate feature mapping. Predicate occurrences remain separate
nodes. True aliases share term nodes. Primary and secondary factor IDs remain
semantic metadata, never compressed feature IDs.

An independent graph audit runs on every constructed graph. It checks endpoint
identity, separate predicate occurrences, true aliases, all parameter branches,
node-feature mappings, reverse wiring, source alignment, and complete node
accounting. Historical target identity is metadata and never supplies input nodes.

## Evaluation boundary

`CandidateConstraintEvaluator` shares the same pre-state and historical
application code used for labels. Historical operations bypass output coverage;
model outputs pass the frozen V1 resolver. It preserves raw slots, grounded
slots, and per-slot statuses. A requested operation with no groundable component
is unresolved, rather than an absent operation. Existing delete-before-add
replay and dependency relevance remain authoritative.

Identity-aware fidelity compares grounded operations with raw historical
operations. Role/constant aliases count as the same edit. Every requested
malformed or ungrounded operation contributes one false positive and cannot
produce a true positive; an unreproduced historical operation contributes a false
negative. Such cases also have separate diagnostics. This counting convention is
an implementation specification, not a new action language or prediction filter.
Primary-fix denominators retain pre-violated examples whose prediction is unknown.

Semantic fidelity also applies to H2 reports. Factor probes separate primary and
secondary results and show positive-label prevalence; a trivial core primary
label distribution cannot establish constraint discrimination. Base preservation
uses definite presence after ordered operations and reports uncertain presence
separately. Predictions persist grounding and preservation status.

Heuristic candidate templates describe semantic terms and are projected through
the same frozen V1 resolver, using raw pre-edit roles. Their existing budgets are
unchanged. Unexpressible templates do not become UNK candidates. Inference keeps
gold candidates disabled; supervised candidate construction retains its existing
training-only gold inclusion.

Legacy checkpoints and artifacts lack the identity/grounding versions. The
semantic contract checks now include both versions so a nominal validator-v3
stamp alone is insufficient for compatibility. Corrected model training and
empirical result replacement require separate authorization.

Training initialization, proposal loading, scheduler checks, and direct evaluation
also compare the checkpoint's identity/interner/input/output contract against the
dataset. This prevents an old passive checkpoint from being accepted merely
because its tensor shapes fit. Index-only legacy prediction import is rejected
for identity datasets; replay requires the new source identity manifest.

After separately authorized training, `src/09_eval.py --split` accepts `val`,
`test`, `val_verified`, `test_verified`, `val_unexpressible`, and
`test_unexpressible`. Core test results keep their existing directory; other
views go under `evaluations/splits/<split>/`, including H2 reports. The same
checkpoint is used across views. Reranker inference uses `--predict-only
--prediction-split <split>` and writes replayable predictions to
`reranker_predictions/<split>/predictions.parquet`; pass that file to
`src/09_eval.py --split <split> --predictions <path>` for reporting.

Rule baselines use the same fixed output domain. A raw inverse-property reference
is converted to an available pre-edit role or retained constant; an operation
that cannot be represented is omitted, rather than extending the decoder. Their
input bookkeeping IDs do not set logit-table dimensions. Baseline fitting and
model experiments have not been run as part of this implementation.

The existing configuration generator recognizes compressed identity shards and
embeds the frozen masks/identity contract in all five comparison configurations.
Identity configurations use the entire core validation split, avoiding a
25,000-row prefix biased by source-ordered shards. Other existing architecture,
candidate-budget, seed, and optimizer settings remain templates for future
authorized experiments. Old parameter-count constants are omitted because V1
changes head dimensions. Test and broader-held-out outcomes do not select
checkpoints or change vocabularies.

## Semantic references and limitations

Consulted 2026-09-16:

- [Wikidata property-constraint portal, revision 2492345978](https://www.wikidata.org/w/index.php?title=Help:Property_constraints_portal&oldid=2492345978): constraint families and the global Wikidata scope of distinct-values. This project retains bounded-local uniqueness.
- [Inverse help, revision 944878160](https://www.wikidata.org/w/index.php?title=Help:Property_constraints_portal/Inverse&oldid=944878160): singular P2306 inverse property and reverse-statement evidence.
- [Item-requires-statement help](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Item) and [value-requires-statement help](https://www.wikidata.org/wiki/Help:Property_constraints_portal/Target_required_claim): required property P2306 and optional allowed-value P2305. Retrieved through search; revision IDs were not returned.
- [P2309](https://www.wikidata.org/wiki/Property:P2309) and [its documented selector values](https://www.wikidata.org/wiki/Property_talk:P2309): instance, subclass, or their union. Retrieved through search; revision IDs were not returned.

These references describe Wikidata behavior, not a reconstruction of each 2018
checker invocation. The existing pinned reference-implementation discussion in
[validator semantics v3](12_validator_semantics_revision.md) remains provenance;
an attempted independent retrieval of that PHP revision failed with a cache miss.
Special snaks, separator-dependent definitions, ranks, qualifiers, multiplicity,
per-edit temporal hierarchy, and global uniqueness remain outside the declared
evidence contract. Unsupported definitions remain conservative unknowns.
