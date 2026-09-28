#!/usr/bin/env python3
"""Derive corrected action features from a verified symbolic consequence cache.

The source labels and candidate identities are immutable. A new cache directory
records its source hashes and replaces only the collapsed candidate_edit feature.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch


SLOT_HEADS = (
    ("subject_add_head", "entity_class_ids"),
    ("predicate_add_head", "predicate_class_ids"),
    ("object_add_head", "entity_class_ids"),
    ("subject_del_head", "entity_class_ids"),
    ("predicate_del_head", "predicate_class_ids"),
    ("object_del_head", "entity_class_ids"),
)
PROJECTION_SEED = 20260928
FEATURE_DIM = 412  # 400 projected decoder coordinates + six biases + six slot IDs.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def write_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


class DecoderActionFeatures:
    """Identical frozen action representation for A1 and the supervised B0 control."""

    def __init__(self, checkpoint, *, projection_seed=PROJECTION_SEED):
        state = checkpoint['model_state']
        config = checkpoint['model_cfg']
        rows = [state[f'{head}.weight'].detach().float().cpu() for head, _ in SLOT_HEADS]
        if {tuple(row.shape[1:]) for row in rows} != {(400,)}:
            raise ValueError('Expected 400-dimensional decoder rows')
        generator = torch.Generator(device='cpu').manual_seed(projection_seed)
        matrix = torch.randn((6, 400, 400), generator=generator) / math.sqrt(400)
        self.projection_sha256 = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
        self.lookup = []
        self.features = []
        self.biases = []
        max_id = max(max(config['entity_class_ids']), max(config['predicate_class_ids']))
        for slot, ((head, ids_name), row) in enumerate(zip(SLOT_HEADS, rows)):
            ids = torch.as_tensor(config[ids_name], dtype=torch.long)
            if ids.numel() != row.shape[0] or int(ids.min()) < 0 or len(torch.unique(ids)) != len(ids):
                raise ValueError(f'Decoder class mapping mismatch: {head}')
            lookup = torch.full((max_id + 1,), -1, dtype=torch.long)
            lookup[ids] = torch.arange(len(ids))
            bias = state[f'{head}.bias'].detach().float().cpu()
            if bias.shape != (len(ids),):
                raise ValueError(f'Decoder bias shape mismatch: {head}')
            self.lookup.append(lookup)
            self.features.append(row @ matrix[slot])
            self.biases.append(bias)
        self.max_id = max_id

    def __call__(self, candidates):
        candidates = torch.as_tensor(candidates, dtype=torch.long).cpu()
        if candidates.ndim != 2 or candidates.shape[1] != 6 or candidates.shape[0] < 2:
            raise ValueError('Expected at least two ordered six-slot candidates')
        if int(candidates.min()) < 0 or int(candidates.max()) > self.max_id:
            raise ValueError('Candidate contains an out-of-vocabulary stable ID')
        pooled = torch.zeros((len(candidates), 400), dtype=torch.float32)
        bias_columns = []
        for slot in range(6):
            indices = self.lookup[slot][candidates[:, slot]]
            if bool((indices < 0).any()):
                raise ValueError(f'Candidate ID is invalid for slot {slot}')
            pooled += self.features[slot][indices]
            bias_columns.append(self.biases[slot][indices])
        encoded = torch.cat([pooled, torch.stack(bias_columns, 1), candidates.float() / self.max_id], 1)
        if encoded.shape != (len(candidates), FEATURE_DIM) or not bool(torch.isfinite(encoded).all()):
            raise ValueError('Invalid projected candidate features')
        if len(torch.unique(encoded, dim=0)) != len(torch.unique(candidates, dim=0)):
            raise ValueError('Distinct actions have identical corrected features')
        return encoded


def recode(source, output, split, parent):
    source, output, parent = Path(source).resolve(), Path(output).resolve(), Path(parent).resolve()
    if source == output or output.exists():
        raise FileExistsError(f'Refusing to overwrite a cache: {output}')
    if split not in ('train', 'val'):
        raise ValueError(split)
    source_manifest_path = source/'manifest.json'
    split_manifest_path = source/split/'manifest.json'
    source_summary_path = source/split/'summary.json'
    original = json.loads(source_manifest_path.read_text())
    split_manifest = json.loads(split_manifest_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    if source_summary.get('status') != 'complete' or source_summary.get('split') != split:
        raise ValueError('Source cache is incomplete')
    if split_manifest.get('cache_contract_sha256') != digest_json(original):
        raise ValueError('Source root/split manifest mismatch')
    if source_summary.get('manifest_sha256') != sha256(split_manifest_path):
        raise ValueError('Source split manifest/summary mismatch')
    parent_hash = sha256(parent)
    checkpoint = torch.load(parent, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict) or 'model_state' not in checkpoint:
        raise ValueError('Expected the frozen A1 checkpoint')
    encoder = DecoderActionFeatures(checkpoint)
    root_manifest = {**original, 'features': {**original['features'],
        'candidate_edit': 'Frozen A1 decoder output-row weights, six ordered slots, fixed random projection, six slot biases and six normalized stable IDs'},
        'derived_cache': {'source_root_manifest_sha256': sha256(source_manifest_path),
            'frozen_a1_checkpoint_sha256': parent_hash,
            'recoder_sha256': sha256(__file__), 'projection_seed': PROJECTION_SEED,
            'projection_sha256': encoder.projection_sha256, 'feature_dim': FEATURE_DIM,
            'preserved': ['row identities', 'candidate slots and order', 'symbolic outcomes', 'candidate events and fidelity']}}
    new_split_manifest = {**split_manifest, 'cache_contract_sha256': digest_json(root_manifest),
                          'derived_from_split_manifest_sha256': sha256(split_manifest_path),
                          'derived_from_summary_sha256': sha256(source_summary_path)}
    output.mkdir(parents=True)
    write_json(output/'manifest.json', root_manifest)
    write_json(output/split/'manifest.json', new_split_manifest)
    receipts, total_rows = [], 0
    for item in source_summary['chunks']:
        name = item['path']
        origin_path = source/split/name
        origin_receipt = json.loads(origin_path.with_suffix('.json').read_text())
        if sha256(origin_path) != item['sha256'] or origin_receipt['sha256'] != item['sha256']:
            raise ValueError(f'Source chunk checksum mismatch: {origin_path}')
        payload = torch.load(origin_path, map_location='cpu', weights_only=False)
        rows = payload['rows']
        if len(rows) != item['rows']:
            raise ValueError(f'Source chunk row count mismatch: {origin_path}')
        for row in rows:
            before = (row['candidates'].clone(), row['candidate_outcome'].clone(), row['factor_ids'].clone())
            row['candidate_edit'] = encoder(row['candidates'])
            if not all(torch.equal(x, y) for x, y in zip(before, (row['candidates'], row['candidate_outcome'], row['factor_ids']))):
                raise ValueError('Recoding changed candidate or target identity')
        target = output/split/name
        write_torch(target, payload)
        actual = sha256(target)
        new_receipt = {**origin_receipt, 'split_manifest_sha256': digest_json(new_split_manifest),
                       'sha256': actual, 'bytes': target.stat().st_size,
                       'derived_from_chunk_sha256': item['sha256']}
        write_json(target.with_suffix('.json'), new_receipt)
        receipts.append({'path': name, 'sha256': actual, 'rows': len(rows)})
        total_rows += len(rows)
        print(json.dumps({'stage': 'recode_chunk', 'split': split, 'rows': total_rows,
                          'total': source_summary['rows']}), flush=True)
    if total_rows != source_summary['rows']:
        raise ValueError('Recoded cache row count mismatch')
    completion = {**source_summary, 'completed_at': datetime.now(timezone.utc).isoformat(),
                  'manifest_sha256': sha256(output/split/'manifest.json'), 'chunks': receipts,
                  'derived_from_summary_sha256': sha256(source_summary_path)}
    write_json(output/split/'summary.json', completion)
    print(json.dumps({'status': 'complete', 'split': split, 'rows': total_rows,
                      'output': str(output), 'source_summary_sha256': sha256(source_summary_path)}), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--a1-checkpoint', required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    recode(args.source_cache, args.output_dir, args.split, args.a1_checkpoint)
