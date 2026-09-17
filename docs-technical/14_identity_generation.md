# Identity-preserving bounded generation

The current generation is `bounded_identity_v2_minocc100`, with validator
semantics version 4 and semantic identity representation version 2. The previous
v1 generation and [decision record](../reports/bounded_validator_identity_and_dataset_decisions.md)
remain historical provenance. The [semantic audit](../reports/semantic_audit_2026-09-16/README.md),
[execution log](../reports/implementation_and_validation_log.md), and
[generation report](../reports/identity_generation_summary.md) distinguish
implemented corrections from completed artifact verification. Older manuscript
numbers are not corrected-generation model results.

## Authenticated inputs

Outputs stay in this checkout; the original reference checkout is read-only.
The importer authenticates coverage and old vocabulary manifests against commits
`8582c5418965690eb8cfdeb454ca43cef00c662a` and
`3f256b68efbaad7b905644240e2aa78ffed9983f`. It hashes consumed artifacts and working
raw archives and reconciles source keys, parent rows, split assignments and old
sample membership. The imported directory retains its historical name,
`data/provenance/identity_v1/`; new outputs use representation version 2.

Historical absolute paths are evidence, never output instructions. The known
historical aggregate-manifest mismatch is retained as provenance and is not an
input. No old graph topology or secondary labels are reused.

The source stage verifies every local raw archive's size and SHA-256 against the
imported manifest before processing. It reparses blank-bearing records from their
actual TSV records and copies unaffected semantic records losslessly. A repeated
blank-node label has one identity throughout a source record, including roles,
descriptions and historical edits. Different records remain scoped apart.
Blank-node spelling does not establish special-snak semantics.

## Stages and commands

Run the stages in order in a fresh generation directory. `--workers` controls
concurrency; it does not change the production population or split assignments.

| Stage | Result |
|---|---|
| `sources` | Corrected `semantic_sources/` records and authenticated source/parser fingerprints. |
| `intern` | `bootstrap/` interner over the complete parent population, using the fixed input-feature table and an empty bootstrap output domain. |
| `primary` | Every parent's primary pre/post outcomes from raw historical edits, independently of decoder coverage; writes `primary_chunks/` and `primary_manifest.json`. |
| `prepare` | V1 output-policy fit on corrected verified parent **training** rows; final interner, vocabulary and identity contract. |
| `label` | Recomputed primary agreement with the preliminary pass, verified/core membership, complete parent ledger, and selected primary/secondary labels. |
| `materialize` | Core train/validation/test, held-out unexpressible splits and broader verified views. |
| `pilot` | Graph construction, batching and historical/no-op evaluation/replay with a completed generation's frozen vocabulary; separate pilot output directory. |
| `graphs` | Audited passive and factorized graph suites, compressed shards and ordered manifests. |

```bash
.venv/bin/python scripts/import_identity_provenance.py
export TMPDIR="$PWD/data/tmp"
export PYTHONPATH=src
.venv/bin/python scripts/build_identity_dataset.py --stage sources --output data/interim/bounded_identity_v2_minocc100 --workers 8
.venv/bin/python scripts/build_identity_dataset.py --stage intern --output data/interim/bounded_identity_v2_minocc100
.venv/bin/python scripts/build_identity_dataset.py --stage primary --output data/interim/bounded_identity_v2_minocc100 --workers 8
.venv/bin/python scripts/build_identity_dataset.py --stage prepare --output data/interim/bounded_identity_v2_minocc100
.venv/bin/python scripts/build_identity_dataset.py --stage label --output data/interim/bounded_identity_v2_minocc100 --workers 8
.venv/bin/python scripts/build_identity_dataset.py --stage materialize --output data/interim/bounded_identity_v2_minocc100
.venv/bin/python scripts/verify_identity_dataset.py --dataset data/interim/bounded_identity_v2_minocc100 --stage rows --workers 8
```

The verified population has a primary `violated -> satisfied` transition. Core
rows additionally require exact expressibility of the historical action under
the frozen output domain. Only core training rows enter neural training. Broader
validation/test views retain verified rows outside that domain. Old audit
outcomes and old vocabulary membership are comparisons, not acceptance criteria.

Resume an interrupted stage with unchanged inputs and code. Chunk contracts
bind sources, encoder, registry, hierarchy, vocabulary and code fingerprints;
incompatible chunks fail. Use verification commands for a completed generation:
rerunning completed upstream stages can rewrite aggregate manifests and
invalidate downstream checksums. Changed code requires a new generation or an
explicitly documented rebuild; never edit manifests to manufacture compatibility.

## Vocabulary and representation

The neural input table remains the audited threshold-100 table with 98,873
entries. Interning a semantic term does not add an embedding. Different terms
may share the neural UNK feature while retaining different graph nodes and
symbolic values. Padding and absent operations use zero; UNK has a separate
feature ID and is not a legal output reference. Canonical identity retains
entity/property terms, other IRIs, complete RDF literal spellings and scoped
blank nodes.

**V1 names the output policy, not an unchanged copy of the old class list.**
`identity_vocabulary.fit_output_vocabulary` refits retained classes after the
corrected primary pass, using only verified parent training targets. Each target
first uses the lowest-index true pre-edit role alias; otherwise it may use an
existing nonzero concrete feature ID. There is no target-frequency threshold
refit or copy mechanism. Validation/test targets do not contribute. Entity and
predicate slot groups retain their shared class sets; after fitting, all six
slot masks, roles and retained constants remain frozen.

Raw historical semantic targets are stored separately from output targets. An
unexpressible held-out component is marked `-1`, not supervised as NONE or UNK.
The final identity contract binds the interner, output vocabulary, semantic
sources and primary verification used to fit the domain.

Compatibility versions are validator semantics **4**, identity representation
**2**, output grounding **1**, candidate objective **2**, neural action encoding
**2**, candidate action space **2**, and effective hierarchy policy **1**. See
[candidate actions and scoring](15_candidate_action_semantics.md) for ordered
six-slot representations and bounded paired proposals. Old checkpoints require
new training; matching tensor dimensions alone are insufficient.

## Full-population acceptance, pilot and graphs

Row verification reconciles every parent and split, checks selected semantic
fields against authenticated corrected records, resolves expressible targets,
and recomputes support and label balance. It installs authenticated copies of
the pinned registry and hierarchy at runtime paths, rejecting different existing
files. `--stage runtime` performs only that installation.

The acceptance tests independently evaluate every core row in train, validation
and test. They require a checkable primary violation before the historical edit,
checkable satisfaction afterward, complete and fully applicable operations,
legal V1 slots, and exact grounding to the raw historical action. Stored labels
and membership flags must agree with recomputation.

```bash
IDENTITY_ACCEPTANCE_DATASET=$PWD/data/interim/bounded_identity_v2_minocc100 \
IDENTITY_ACCEPTANCE_WORKERS=8 TMPDIR=$PWD/data/tmp PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/test_identity_dataset_acceptance.py
```

Without `IDENTITY_ACCEPTANCE_DATASET`, only small positive/adversarial fixtures
run; the three population tests skip. An explicitly requested missing dataset
is an error. The complete run writes dataset-local acceptance results and
`reports/identity_acceptance_tests.json`. Broader unexpressible cohorts are
outside this core-domain acceptance, because their targets cannot satisfy its
output-domain requirement.

After materialization, use separate directories for semantic and resource pilots:

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py \
  --stage pilot --source-dataset data/interim/bounded_identity_v2_minocc100 \
  --output data/interim/identity_v2_semantic_pilot_minocc100 --rows-per-family 4
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py \
  --stage pilot --source-dataset data/interim/bounded_identity_v2_minocc100 \
  --output data/interim/identity_v2_resource_pilot_minocc100 --sample-size 1024
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/build_identity_dataset.py \
  --stage graphs --output data/interim/bounded_identity_v2_minocc100 --workers 16
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/verify_identity_dataset.py \
  --dataset data/interim/bounded_identity_v2_minocc100 --stage graphs --workers 8
```

The resource pilot uses seed 20260916 and samples execution work only. The
ordinary loader reads `.pt.gz` graph shards in manifest order. Core and
unexpressible held-out graphs are stored once; broader verified views reuse
those shards in the same core-then-unexpressible order as their row files.

The identity driver calls shared `src/06_graph.py:create_graph`; the legacy CLI
rejects identity datasets because it cannot produce their complete provenance.
Semantic IDs determine nodes, while feature mapping selects embeddings.
Predicate occurrences remain separate nodes, true aliases share term nodes, and
historical targets never create input nodes. The fixed-cutoff hierarchy stays
symbolic background outside neural inputs. Represented subjects come from
supplied outgoing maps and explicit witness subjects; appearing only as an
object does not create a complete empty outgoing map.

Every constructed graph receives an independent topology/identity audit.
Graph verification additionally hashes and reloads every shard, checks exact
row-group coverage and row/label alignment, and validates ordered broader views
and code fingerprints. `IdentityGraphData` preserves predicate-node offsets
through PyG batching; both edge views required by existing models are retained.

## Configuration and evaluation

After row verification and actual graph artifact creation, generate the five
canonical configurations with the exact variant filter:

```bash
TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python scripts/make_experiment_configs.py \
  --variant bounded_identity_v2_minocc100 --encoding node_id
```

The generator requires graph artifacts and materialized train/validation/test
factor fields, not just a vocabulary file. It embeds the final identity contract
and masks, uses the entire core validation split, and omits old parameter counts
tied to different heads. The five systems are Direct--Passive, Direct--Factor,
Candidate--C, Candidate--DP and Candidate--SR. Canonical mode overwrites matching
config paths, so the exact v2 filter preserves earlier templates. Configuration
generation does not train models.

The final v2 bundle has been generated and checked against the actual contract:
all five configs use 3,045 entity-head classes and 483 predicate-head classes,
and all five v1 config files retain their previous hashes. The
[configuration evidence](../reports/semantic_fixes_2026-09-16/config_generation.json)
records those checks. The subsequent
[real-graph CPU smoke](../reports/semantic_fixes_2026-09-16/model_config_smoke.md)
instantiates the configured architectures, verifies output masks and batching,
and checks an actual `val_unexpressible` row with negative targets both present
and removed. It performs no optimization or checkpoint writes.

The canonical five-model suite does not enforce parameter matching. The optional
`--include-experimental` template named `b0_parameter_matched` uses archived
counts and does not establish matching for the corrected slot-sensitive
architectures or refitted vocabulary. See the
[parameter-count implications](15_candidate_action_semantics.md#parameter-count-implications)
before making model-size claims.

Training, proposal/checkpoint loading and evaluation bind the actual runtime
registry to the dataset contract. Prediction provenance records registry,
interner, hierarchy, split and row identity. Reranker output is assembled by
stable context index, independently of loader arrival order. See
[evaluation artifacts](09_corrected_evaluation.md) for these checks and inference
candidate-coverage reporting.

Labels and evaluation share evidence construction and historical edit semantics.
Historical actions bypass output coverage; model and heuristic requests use the
frozen resolver with raw pre-edit roles. Raw slots, grounded slots and per-slot
statuses persist. Partial or ungrounded requests remain unresolved operations;
delete-before-add ordering and dependency relevance determine their symbolic
effect. Fidelity compares grounded actions with raw historical actions, including
true role/constant aliases. Ungrounded requested operations contribute false
positives and cannot score true positives; unreproduced historical actions
contribute false negatives. Primary-fix denominators retain pre-violated examples
whose prediction becomes unknown.

`src/09_eval.py --split` accepts `val`, `test`, `val_verified`, `test_verified`,
`val_unexpressible` and `test_unexpressible`. Core test uses the existing evaluation
directory; other views use `evaluations/splits/<split>/`, including H2 reports.
The checkpoint is shared across views. Candidate--SR uses
`--predict-only --prediction-split <split>` and writes
`reranker_predictions/<split>/predictions.parquet`; pass it to
`src/09_eval.py --split <split> --predictions <path>`. Index-only legacy prediction
imports cannot enter an identity generation. Rule baselines use the same fixed
output domain and do not turn unrepresentable templates into UNK actions.

The declared evidence projection remains the paper's bound. Detailed validator
rules and the independently retrieved Wikidata reference implementation are
recorded in the [validator semantics guide](12_validator_semantics_revision.md).
Completed data and graph checks do not replace new trained-model experiments.
