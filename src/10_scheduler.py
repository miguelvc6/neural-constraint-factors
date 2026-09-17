#!/usr/bin/env python3
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional

from modules.model_store import sanitize_fragment
from modules.class_hierarchy import load_hierarchy_artifact
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.data_encoders import graph_dataset_filename, dataset_variant_name
from modules.semantics_provenance import (
    DEFAULT_HIERARCHY_PATH,
    expected_semantic_contracts,
    validate_graph_semantics,
)

LOG_DIR = Path("logs")
RAW_LOG_DIR = LOG_DIR / "runs"
HISTORY_PATH = LOG_DIR / "scheduler_history.jsonl"
MODELS_ROOT = Path("models")
CONFIG_FILENAME = "config.json"
CHECKPOINT_FILENAME = "checkpoint.pth"
from modules.paper_suite import (DEFAULT_VARIANT, EVALUATION_SPLITS, run_names,
    diagnostic_dir, validate_input_reports, validate_training_inputs, require_cuda)

PAPER_RUN_DIRECTORIES = tuple(run_names().values())



class ExperimentError(Exception):
    """Raised when an experiment cannot be prepared or executed."""


def _paper_graph_paths(config: dict[str, Any]) -> list[Path]:
    model = config["model_config"]
    dataset_variant = str(model["dataset_variant"])
    representation = str(model.get("constraint_representation", "factorized"))
    encoding = str(model["encoding"])
    root = Path("data/processed") / dataset_variant
    return [
        root / graph_dataset_filename(split, encoding, constraint_representation=representation)
        for split in ("train", "val", *EVALUATION_SPLITS)
    ]


def _validate_checkpoint_semantics(
    checkpoint_path: Path,
    *,
    allow_archived_passive: bool,
    expected_config: dict[str, Any] | None = None,
) -> None:
    import torch

    if expected_config is not None:
        from modules.config import ModelConfig
        from modules.semantics_provenance import validate_checkpoint_identity
        config = ModelConfig.from_mapping(expected_config.get("model_config") or {})
        dataset_path = Path("data/interim") / dataset_variant_name(config.dataset_variant, config.min_occurrence)
        if (dataset_path / "identity_contract.json").exists():
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
            validate_checkpoint_identity(payload, dataset_path)
            validate_training_inputs(Path('.'), payload.get('training_provenance') or {}, expected_config['model_config'])
            return

    if allow_archived_passive:
        raise ExperimentError("Archived passive checkpoints cannot enter the corrected paper suite")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    provenance = payload.get("training_provenance") or {}
    if int(provenance.get("validator_semantics_version", -1)) != VALIDATOR_SEMANTICS_VERSION:
        raise ExperimentError(f"Checkpoint has incompatible validator semantics: {checkpoint_path}")
    if provenance.get("semantic_contracts") != expected_semantic_contracts():
        raise ExperimentError(f"Checkpoint has incompatible semantic contracts: {checkpoint_path}")
    _hierarchy_payload, hierarchy = load_hierarchy_artifact(DEFAULT_HIERARCHY_PATH)
    checkpoint_hierarchy = provenance.get("hierarchy") or {}
    if checkpoint_hierarchy.get("content_sha256") != hierarchy.content_sha256:
        raise ExperimentError(f"Checkpoint has incompatible hierarchy: {checkpoint_path}")


def configure_logging(verbose: bool = False) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / "scheduler.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def discover_model_directories(root: Path) -> List[Path]:
    configs = sorted(root.rglob(CONFIG_FILENAME))
    return sorted({cfg.parent for cfg in configs})


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "training_config" not in data or "model_config" not in data:
        raise FileNotFoundError(f"Configuration at {path} missing required sections.")
    return data


def infer_model_field(config: dict[str, Any], field: str) -> str:
    value = config.get("model_config", {}).get(field)
    if isinstance(value, str) and value:
        return value
    raise ValueError(f"Configuration missing required field '{field}'.")


def sanitize_run_name(model_dir: Path) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{sanitize_fragment(model_dir.name)}"


def write_history(record: dict[str, Any]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True))
        fh.write("\n")


def run_command(cmd: List[str], log_path: Path) -> int:
    RAW_LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("runner")
    logger.debug("Executing command: %s", " ".join(cmd))
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("# Command: " + " ".join(cmd) + "\n")
        log_file.write("# Started: " + datetime.now(UTC).isoformat() + "Z\n")
        log_file.flush()
        env = os.environ.copy()

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,  # capture logs
            stderr=None,  # inherit parent's stderr -> shows bars in terminal
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\n")
            timestamp = datetime.now(UTC).isoformat() + "Z"
            log_file.write(f"{timestamp} {line}\n")
            log_file.flush()
        return_code = process.wait()
        elapsed = time.monotonic() - start
        log_file.write(f"# Finished: {datetime.now(UTC).isoformat()}Z\n")
        log_file.write(f"# DurationSeconds: {elapsed:.2f}\n")
    logger.debug("Command finished with return code %s", return_code)
    return return_code


def run_evaluation(
    run_directory: Path,
    run_name: str,
    logger: logging.Logger,
    *,
    extra_flags: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Execute the evaluation script for the completed run."""
    eval_log_path = RAW_LOG_DIR / f"{run_name}_eval.log"
    command = [
        sys.executable,
        "src/09_eval.py",
        "--run-directory",
        str(run_directory),
    ]
    if extra_flags:
        command.extend(list(extra_flags))
    logger.info("Launching evaluation for run directory %s", run_directory)
    return_code = run_command(command, eval_log_path)
    if return_code == 0:
        logger.info("Evaluation completed for %s", run_directory.name)
    else:
        logger.error("Evaluation failed for %s with return code %s", run_directory.name, return_code)
    return {
        "status": "completed" if return_code == 0 else "failed",
        "command": command,
        "log_file": str(eval_log_path),
        "return_code": return_code,
    }


def run_paper_diagnostic(
    name: str,
    command: list[str],
    logger: logging.Logger,
) -> int:
    """Run one mandatory paper sidecar with a durable scheduler record."""
    run_name = datetime.now(UTC).strftime(f"%Y%m%dT%H%M%SZ_{name}")
    log_path = RAW_LOG_DIR / f"{run_name}.log"
    logger.info("Launching paper diagnostic %s", name)
    return_code = run_command(command, log_path)
    write_history(
        {
            "model_dir": "models/paper_diagnostics",
            "step": name,
            "command": command,
            "log_file": str(log_path),
            "status": "completed" if return_code == 0 else "failed",
            "return_code": return_code,
            "timestamp": datetime.now(UTC).isoformat() + "Z",
        }
    )
    return return_code


def _infer_experiment_kind(config: dict[str, Any]) -> str:
    model_name = str(config.get('model_config', {}).get('model', '')).upper()
    return 'reranker' if 'reranker_config' in config or 'proposal_config' in config or model_name == 'RERANKER' else 'proposal'


def _build_train_command(kind: str, experiment_config: Path) -> List[str]:
    script = 'src/08_train_reranker.py' if kind == 'reranker' else 'src/07_train.py'
    return [sys.executable, script, '--experiment-config', str(experiment_config)]


def paper_diagnostics(variant: str) -> list[tuple[str, list[str]]]:
    names = run_names(variant)
    runs = {name: MODELS_ROOT / directory for name, directory in names.items()}
    output = diagnostic_dir(Path('.'), variant)
    commands = []
    for system in ('A1', 'M1C', 'M1D'):
        flags = ['--use-chooser'] if system == 'M1C' else []
        commands.append((f'h2_{system}', [sys.executable, 'src/09_eval.py', '--run-directory', str(runs[system]),
            '--strict-global-metrics', '--per-constraint-csv', '--h2-eval', '--h2-batch-size', '32', '--batch-size', '32', *flags]))
        commands.append((f'oracle_{system}', [sys.executable, 'scripts/analyze_candidate_oracle.py',
            '--run-directory', str(runs[system]), '--strict-global-metrics', '--batch-size', '32']))
    commands.extend([
        ('candidate_membership_G0', [sys.executable, 'scripts/audit_prediction_candidate_membership.py',
            '--run-directory', str(runs['G0']), '--proposal-run-directory', str(runs['A1']),
            '--predictions', str(runs['G0'] / 'evaluations/predictions.parquet'),
            '--output', str(runs['G0'] / 'evaluations/candidate_membership_audit.json'), '--batch-size', '32']),
        ('deletion_degeneracy_G0', [sys.executable, 'scripts/analyze_deletion_degeneracy.py',
            '--g0-run-directory', str(runs['G0']), '--predictions', str(runs['G0'] / 'evaluations/predictions.parquet'),
            '--strict-global-metrics']),
        ('label_semantics', [sys.executable, 'scripts/audit_label_semantics.py', '--dataset', variant,
            '--registry-dataset', variant, '--labeled-dir', str(Path('data/interim') / variant),
            '--output', str(output / 'label_semantics_audit.json')]),
        ('benchmark', [sys.executable, 'scripts/regenerate_benchmark_diagnostics.py', '--variant', variant,
            '--output', str(output / 'benchmark_provenance_and_statistics.json')]),
        ('paper_readiness', [sys.executable, 'scripts/check_corrected_paper_readiness.py', '--variant', variant,
            '--output', str(output / 'corrected_paper_readiness.json')]),
        ('suite_acceptance', [sys.executable, 'scripts/validate_regenerated_suite.py', '--variant', variant]),
    ])
    return commands


def evaluation_steps(model_dir: Path, config: dict, splits, *, strict: bool, batch_size: int):
    kind = _infer_experiment_kind(config)
    flags = ['--strict-global-metrics'] if strict else []
    if config.get('training_config', {}).get('chooser', {}).get('enabled'):
        flags.append('--use-chooser')
    if config.get('model_config', {}).get('enable_policy_choice'):
        flags.append('--use-policy-choice')
    for split in splits:
        extra = []
        if kind == 'reranker':
            # Regenerate with the current checkpoint. The evaluator authenticates
            # the Parquet sidecar, split, registry, graph order and dataset.
            yield (f'{model_dir.name}:{split}', 'predict', [sys.executable, 'src/08_train_reranker.py',
                '--experiment-config', str(model_dir / CONFIG_FILENAME), '--predict-only', '--prediction-split', split])
            extra = ['--predictions', str(model_dir / 'reranker_predictions' / split / 'predictions.parquet')]
        yield (f'{model_dir.name}:{split}', 'evaluate', [sys.executable, 'src/09_eval.py',
            '--run-directory', str(model_dir), '--split', split, '--batch-size', str(batch_size),
            '--per-constraint-csv', *flags, *extra])


def build_plan(model_dirs, *, paper_suite: bool, variant: str, splits, batch_size: int, strict: bool):
    steps = []
    for directory in model_dirs:
        config = load_config(directory / CONFIG_FILENAME)
        if config.get('disabled'):
            if paper_suite:
                raise ExperimentError(f'Paper system is disabled: {directory}')
            continue
        if not (directory / CHECKPOINT_FILENAME).exists():
            steps.append((directory.name, 'train', _build_train_command(_infer_experiment_kind(config), directory / CONFIG_FILENAME)))
        steps.extend(evaluation_steps(directory, config, splits, strict=strict, batch_size=batch_size))
    if paper_suite:
        for split in splits:
            steps.append((f'baselines:{split}', 'evaluate', [sys.executable, 'src/09_eval.py', '--run-baselines',
                '--dataset', variant, '--registry-dataset', variant, '--split', split,
                '--strict-global-metrics', '--per-constraint-csv']))
        steps.extend((name, 'diagnostic', command) for name, command in paper_diagnostics(variant))
    return steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train and evaluate the corrected paper model suite.')
    parser.add_argument('--only', help='Substring filter for individual runs outside --paper-suite.')
    parser.add_argument('--keep-going', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--eval-global-metrics', action='store_true')
    parser.add_argument('--eval-per-constraint-csv', action='store_true')
    parser.add_argument('--paper-suite', action='store_true')
    parser.add_argument('--variant', default=DEFAULT_VARIANT)
    parser.add_argument('--batch-size', type=int, default=32, help='Evaluation batch size; training uses each config.')
    parser.add_argument('--dry-run', action='store_true', help='Print the complete plan without logs, training or CUDA initialization.')
    parser.add_argument('--preflight-only', action='store_true', help='Check data, configs, checkpoints and CUDA without training.')
    parser.add_argument('--allow-cpu', action='store_true', help='Explicit CPU diagnostics; paper runs otherwise require CUDA.')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.paper_suite and args.only:
        raise ValueError('--paper-suite is the complete five-model comparison; use --only without it for partial work')
    if args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    names = run_names(args.variant)
    if args.paper_suite:
        directories = [MODELS_ROOT / name for name in names.values()]
    else:
        directories = sorted(discover_model_directories(MODELS_ROOT), key=lambda p: (_infer_experiment_kind(load_config(p / CONFIG_FILENAME)) == 'reranker', p.name))
        if args.only:
            directories = [p for p in directories if args.only in p.name]
    if not directories:
        raise ExperimentError('No matching model configurations')
    for directory in directories:
        if not (directory / CONFIG_FILENAME).is_file():
            raise FileNotFoundError(f'Missing paper configuration: {directory / CONFIG_FILENAME}')
    splits = EVALUATION_SPLITS if args.paper_suite else ('test',)
    plan = build_plan(directories, paper_suite=args.paper_suite, variant=args.variant, splits=splits,
                      batch_size=args.batch_size, strict=args.paper_suite or args.eval_global_metrics)
    if args.dry_run:
        for name, action, command in plan:
            print(f'{name}\t{action}\t' + ' '.join(command))
        return 0
    # No logs or training artifacts until every input/checkpoint and GPU gate passes.
    if args.paper_suite:
        manifest = validate_input_reports(Path('.'), args.variant, verify_files=True)
        vocabulary = json.loads((Path('data/interim') / args.variant / 'target_vocabs.json').read_text())
        for directory in directories:
            config = load_config(directory / CONFIG_FILENAME)
            model = config['model_config']
            if model.get('dataset_variant') != args.variant or config.get('identity_contract') != manifest['contract']['identity']:
                raise ExperimentError(f'Configuration belongs to another generation: {directory}')
            if config['training_config'].get('validation_subset_size') is not None:
                raise ExperimentError(f'Paper training requires full core validation: {directory}')
            for key in ('entity_class_ids', 'predicate_class_ids'):
                if model.get(key) != vocabulary[key]:
                    raise ExperimentError(f'Configuration output mask differs: {directory}/{key}')
            provenance = validate_graph_semantics(_paper_graph_paths(config))
            if provenance.get('identity') != manifest['contract']['identity']:
                raise ExperimentError(f'Graph/dataset identity mismatch: {directory}')
        proposal = load_config(MODELS_ROOT / names['G0'] / CONFIG_FILENAME)['proposal_config']
        if proposal.get('config_tag') != names['A1']:
            raise ExperimentError('Candidate-SR must use the corrected Direct-Factor proposal')
    for directory in directories:
        checkpoint = directory / CHECKPOINT_FILENAME
        if checkpoint.exists():
            _validate_checkpoint_semantics(checkpoint, allow_archived_passive=False,
                                           expected_config=load_config(directory / CONFIG_FILENAME))
    if not args.allow_cpu:
        print(json.dumps({'cuda': require_cuda()}), flush=True)
    if args.preflight_only:
        print(json.dumps({'status': 'passed', 'variant': args.variant, 'runs': [p.name for p in directories],
                          'evaluation_splits': list(splits), 'training_performed': False}))
        return 0
    configure_logging(verbose=args.verbose)
    logger = logging.getLogger('scheduler')
    failed = False
    for name, action, command in plan:
        # Diagnostics certify the complete suite and must never run after a failed step.
        if action == 'diagnostic' and failed:
            break
        run_name = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ_') + sanitize_fragment(name) + '_' + action
        path = RAW_LOG_DIR / f'{run_name}.log'
        logger.info('%s %s: %s', action, name, ' '.join(command))
        code = run_command(command, path)
        write_history({'model_dir': name, 'step': action, 'command': command, 'log_file': str(path),
                       'return_code': code, 'status': 'completed' if code == 0 else 'failed',
                       'timestamp': datetime.now(UTC).isoformat()})
        if code:
            failed = True
            if not args.keep_going:
                return code
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
