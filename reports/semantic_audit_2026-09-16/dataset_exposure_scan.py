"""Read-only corpus exposure scan for independently identified semantic issues."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import pyarrow as pa
import pyarrow.parquet as pq
from modules.identity_pipeline import load_raw_registry
from modules.semantic_identity import canonical_term

pa.set_cpu_count(2)
started = time.monotonic()
audit = ROOT / 'reports/semantic_audit_2026-09-16'
source = ROOT / 'data/provenance/identity_v1/audits/decoder_verified_fix_2026-09-16/semantic_chunks'
registry = load_raw_registry(ROOT / 'data/interim/constraint_registry_bounded_identity_v1_minocc100.parquet')
definitions = {}
for raw_id, definition in registry.items():
    params = defaultdict(list)
    for p, o in zip(definition['param_predicates'], definition['param_objects']):
        params[canonical_term(p)].append(canonical_term(o))
    definitions[canonical_term(raw_id)] = (definition['constraint_family'], params)

columns = ['source_index', 'source_key', 'family', 'constraint_id', 'subject', 'predicate', 'object',
           'other_subject', 'other_predicate', 'other_object', 'subject_predicates', 'subject_objects',
           'add_subject', 'add_predicate', 'add_object', 'del_subject', 'del_predicate', 'del_object']
counts, exposed = Counter(), []
examples = defaultdict(list)
for path in sorted(source.glob('*.parquet')):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        for row in batch.to_pylist():
            family, params = definitions[row['constraint_id']]
            counts['parent'] += 1
            counts['family:' + row['family']] += 1
            if row['object'].startswith('bnode:'):
                counts['bnode_focus:' + row['family']] += 1
                if len(examples['bnode_focus']) < 10:
                    examples['bnode_focus'].append({k: row[k] for k in ('source_index', 'source_key', 'family', 'object')})
            if family in {'inverse', 'symmetric', 'valueType', 'valueRequiresStatement'} and row['object'].startswith(('lit:', 'iri:')):
                counts['non_entity_focus:' + family] += 1
                if len(examples['non_entity_focus']) < 20:
                    examples['non_entity_focus'].append({k: row[k] for k in ('source_index', 'source_key', 'family', 'object')})
            if family not in {'type', 'valueType'} or params['wd:P2309'] not in [['wd:Q21514624'], ['wd:Q30208840']]:
                continue
            allowed = set(params['wd:P2308'])
            if family == 'type':
                candidates = {row['subject']}
            else:
                candidates = {row['object']}
                candidates.update(o for p, o in zip(row['subject_predicates'], row['subject_objects']) if p == row['predicate'])
                if row['other_subject'] == row['subject'] and row['other_predicate'] == row['predicate']:
                    candidates.add(row['other_object'])
                if row['add_subject'] == row['subject'] and row['add_predicate'] == row['predicate']:
                    candidates.add(row['add_object'])
            equals = candidates & allowed
            if equals:
                counts['class_equality_exposure:' + family] += 1
                exposed.append({k: row[k] for k in ('source_index', 'source_key', 'constraint_id', 'family')}
                               | {'equal_classes': sorted(equals), 'selector': params['wd:P2309'][0]})
    print(json.dumps({'scanned': counts['parent'], 'reflexive_exposure': len(exposed)}), flush=True)

report = {'counts': dict(counts), 'examples': dict(examples), 'reflexive_primary_exposures': exposed,
          'runtime_seconds': time.monotonic() - started,
          'note': 'Exposure is not an outcome-change count; alternatives, trigger removal, and other violations can dominate.'}
(audit / 'dataset_exposure_scan.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
print(json.dumps({'counts': dict(counts), 'runtime_seconds': report['runtime_seconds']}), flush=True)
