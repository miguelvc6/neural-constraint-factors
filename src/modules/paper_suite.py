"""Shared paths and input gates for the corrected paper experiment suite."""
from __future__ import annotations

import json
from pathlib import Path

from modules.class_hierarchy import sha256_file
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.semantics_provenance import expected_semantic_contracts, load_dataset_identity_contract, validate_runtime_registry

DEFAULT_VARIANT = 'bounded_identity_v2_minocc100'
DEFAULT_ENCODING = 'node_id'
EVALUATION_SPLITS = ('test', 'test_verified')
RUN_PREFIXES = {
    'B0': 'b0_eswc_reproduction',
    'A1': 'a1_factorized_imitation_compact_grouped',
    'M1C': 'm1c_safe_factor_chooser_compact_grouped',
    'M1D': 'm1d_safe_factor_direct_compact_grouped',
    'G0': 'g0_globalfix_reference_v2',
}
BASELINES = {'DFB': 'DeleteFocusBaseline', 'AMB': 'AddMirrorBaseline',
             'CFM': 'ConstraintFamilyMajorityBaseline', 'CDM': 'ConstraintDefinitionMajorityBaseline'}


def run_names(variant=DEFAULT_VARIANT, encoding=DEFAULT_ENCODING):
    if Path(variant).name != variant or variant in ('', '.', '..'):
        raise ValueError('Dataset variant must be a directory name')
    return {name: f'{prefix}__{variant}__{encoding}' for name, prefix in RUN_PREFIXES.items()}


def evaluation_dir(run: Path, split='test') -> Path:
    base = run / 'evaluations'
    return base if split == 'test' else base / 'splits' / split


def baseline_dir(root: Path, variant: str, split='test') -> Path:
    base = root / 'models/baselines' / variant / 'parquet'
    return base if split == 'test' else base / 'splits' / split


def diagnostic_dir(root: Path, variant: str) -> Path:
    return root / 'models/paper_diagnostics' / variant


def validate_training_inputs(root: Path, provenance: dict, model_config: dict):
    """Bind training to the cohort as well as the shared semantic vocabulary."""
    from modules.data_encoders import graph_dataset_filename
    recorded = {item['split']: item for item in provenance.get('graph_manifests', [])}
    for split, field in (('train', 'train_graph'), ('val', 'validation_graph')):
        base = root / 'data/processed' / model_config['dataset_variant'] / graph_dataset_filename(
            split, model_config['encoding'],
            constraint_representation=model_config.get('constraint_representation', 'factorized'))
        expected = base.with_suffix(base.suffix + '.manifest.json')
        entry = recorded.get(split, {})
        if (root / provenance.get(field, '')).resolve() != base.resolve():
            raise ValueError(f'Checkpoint/history used another {split} cohort')
        if (root / entry.get('path', '')).resolve() != expected.resolve() or entry.get('sha256') != sha256_file(expected):
            raise ValueError(f'Training {split} graph manifest changed')


def read_json(path):
    return json.loads(Path(path).read_text())


def dataset_manifest(root: Path, variant: str) -> dict:
    run_names(variant)  # validate the path component
    directory = root / 'data/interim' / variant
    contract = load_dataset_identity_contract(directory)
    manifest = read_json(directory / 'dataset_manifest.json')
    if contract is None or manifest['contract']['identity'] != contract:
        raise ValueError('Paper suite requires a matching identity dataset')
    if contract.get('validator_semantics_version') != VALIDATOR_SEMANTICS_VERSION:
        raise ValueError('Paper dataset uses stale validator semantics')
    if manifest['contract']['semantic_contracts'] != expected_semantic_contracts():
        raise ValueError('Paper dataset uses stale semantic contracts')
    for relative, checksum in manifest['contract']['code'].items():
        if sha256_file(root / relative) != checksum:
            raise ValueError(f'Label-generation implementation changed; revalidate the generation: {relative}')
    if sha256_file(directory / 'target_vocabs.json') != contract['output_vocabulary_sha256']:
        raise ValueError('Paper output vocabulary differs from its contract')
    validate_runtime_registry(root / 'data/interim' / f'constraint_registry_{variant}.parquet', contract)
    if sha256_file(root / 'data/static/wikidata-p279-2018-07-01.v2.json') != contract['hierarchy_sha256']:
        raise ValueError('Paper hierarchy differs from its contract')
    return manifest


def validate_input_reports(root: Path, variant: str, *, verify_files=False) -> dict:
    """Require successful generation audits bound to the exact current files."""
    manifest = dataset_manifest(root, variant)
    directory = root / 'data/interim' / variant
    processed = root / 'data/processed' / variant
    manifest_sha = sha256_file(directory / 'dataset_manifest.json')
    rows = read_json(directory / 'row_verification.json')
    graphs = read_json(processed / 'verification.json')
    acceptance = read_json(directory / 'identity_acceptance_tests.json')
    for name, report in (('rows', rows), ('graphs', graphs), ('acceptance', acceptance)):
        if report.get('status') != 'passed':
            raise ValueError(f'Paper input {name} verification has not passed')
    if rows['dataset_manifest_sha256'] != manifest_sha or graphs['dataset_manifest_sha256'] != manifest_sha:
        raise ValueError('Paper row/graph verification belongs to another dataset manifest')
    if graphs['generation_manifest_sha256'] != sha256_file(processed / 'generation_manifest.json'):
        raise ValueError('Paper graph generation changed after verification')
    for shard in read_json(processed / 'generation_manifest.json')['shards']:
        path = root / shard['path']
        if path.stat().st_size != shard['size_bytes'] or (verify_files and sha256_file(path) != shard['sha256']):
            raise ValueError(f'Paper graph shard changed: {path}')
    if acceptance['identity_contract'] != manifest['contract']['identity']:
        raise ValueError('Paper acceptance belongs to another identity contract')
    if acceptance['acceptance_code_sha256'] != sha256_file(root / 'src/modules/identity_acceptance.py'):
        raise ValueError('Paper acceptance implementation changed; rerun acceptance tests')
    for split, item in manifest['splits'].items():
        path = root / item['path']
        if path.stat().st_size != item['size_bytes'] or (verify_files and sha256_file(path) != item['sha256']):
            raise ValueError(f'Paper input changed: {split}')
        if split in ('train', 'val', 'test'):
            from modules.identity_acceptance import CHECKS
            result = acceptance['splits'][split]
            if result['sha256'] != item['sha256'] or result['counts']['rows'] != item['rows'] or result['counts']['failed_rows']:
                raise ValueError(f'Incomplete core acceptance: {split}')
            if any(result['counts'].get(check) != item['rows'] for check in CHECKS):
                raise ValueError(f'Not every core acceptance condition passed: {split}')
    return manifest


def require_cuda() -> dict:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this run. Run with NVIDIA device access; the Codex filesystem sandbox hides /dev/nvidia*. Use --allow-cpu only for explicit CPU diagnostics.')
    device = torch.cuda.current_device()
    x = torch.ones((16, 16), device=device)
    if float((x @ x)[0, 0]) != 16:
        raise RuntimeError('CUDA compute probe failed')
    torch.cuda.synchronize()
    return {'device': torch.cuda.get_device_name(device), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'capability': list(torch.cuda.get_device_capability(device)),
            'memory_bytes': torch.cuda.get_device_properties(device).total_memory,
            'bf16': torch.cuda.is_bf16_supported()}
