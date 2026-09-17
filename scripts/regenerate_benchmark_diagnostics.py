#!/usr/bin/env python3
"""Publish corrected benchmark statistics from authenticated full-generation audits."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from modules.class_hierarchy import load_hierarchy_artifact  # noqa: E402
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION  # noqa: E402
from modules.data_encoders import graph_dataset_filename  # noqa: E402
from modules.evaluation_artifacts import (  # noqa: E402
    EVALUATION_SCHEMA_VERSION,
    atomic_write_json,
    repository_relative_path,
    sha256_file,
)
from modules.evidence_state import build_pre_state  # noqa: E402
from modules.semantics_provenance import expected_semantic_contracts  # noqa: E402
from modules.training_utils import load_graph_dataset  # noqa: E402




def _summary(values: Iterable[int]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.int64)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty benchmark population")
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "maximum": int(array.max()),
    }


def _identity(path: Path) -> dict[str, str | int]:
    return {
        "path": repository_relative_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def parse_args() -> argparse.Namespace:
    from modules.paper_suite import DEFAULT_VARIANT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default=DEFAULT_VARIANT)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def main() -> None:
    from modules.paper_suite import validate_input_reports, diagnostic_dir
    args = parse_args()
    manifest = validate_input_reports(ROOT, args.variant)
    directory = ROOT / 'data/interim' / args.variant
    processed = ROOT / 'data/processed' / args.variant
    statistics = json.loads((directory / 'row_verification.json').read_text())
    graphs = json.loads((processed / 'verification.json').read_text())
    hierarchy_path = ROOT / 'data/static/wikidata-p279-2018-07-01.v2.json'
    _, hierarchy = load_hierarchy_artifact(hierarchy_path)
    payload = {
        'schema_version': EVALUATION_SCHEMA_VERSION,
        'validator_semantics_version': VALIDATOR_SEMANTICS_VERSION,
        'semantic_contracts': expected_semantic_contracts(),
        'created_at_utc': datetime.now(UTC).isoformat(),
        'dataset': {'variant': args.variant, 'sampling_performed': False,
                    'splits': {name: item['rows'] for name, item in manifest['splits'].items()}},
        'source_row_audit': statistics['parent'],
        'by_family': statistics['by_family'],
        'by_action': statistics['by_action'],
        'by_split': statistics['by_split'],
        'primary_secondary_label_balance': statistics['primary_secondary_label_balance'],
        'output_constant_support': statistics['output_constant_support'],
        'graphs': {'stored': graphs['stored'], 'views': graphs['views'], 'shards': graphs['shards_verified']},
        'identity_contract': manifest['contract']['identity'],
        'input_identity': {
            'dataset_manifest': _identity(directory / 'dataset_manifest.json'),
            'row_verification': _identity(directory / 'row_verification.json'),
            'graph_verification': _identity(processed / 'verification.json'),
            'acceptance': _identity(directory / 'identity_acceptance_tests.json'),
            'constraint_registry': _identity(ROOT / 'data/interim' / f'constraint_registry_{args.variant}.parquet'),
            'hierarchy': {**_identity(hierarchy_path), 'content_sha256': hierarchy.content_sha256},
        },
    }
    output = args.output or diagnostic_dir(ROOT, args.variant) / 'benchmark_provenance_and_statistics.json'
    atomic_write_json(output, payload)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
