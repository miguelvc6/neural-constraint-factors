"""Production-path counterexamples; writes fixtures only under this audit directory."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import hashlib
import json
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SLOT_NAMES
from modules.identity_pipeline import intern_record, encode_record, prepare_registry, label_record
from modules.semantic_identity import ROLE_NAMES
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.evaluation_artifacts import load_and_validate_predictions, write_prediction_artifacts

BASE = Path(__file__).resolve().parent / 'evaluation_fixtures'
BASE.mkdir(exist_ok=True)

def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

EVAL = load_script('evaluation_audit_09', 'src/09_eval.py')
GRAPH = load_script('evaluation_audit_06', 'src/06_graph.py')
features = {'': 0, 'P7': 1, 'P8': 2, 'Q9': 3,
            **{role: 10+i for i, role in enumerate(ROLE_NAMES)}, 'unknown': 20}
encoder = IdentityEncoder(features)
vocab_payload = {'fingerprint': 'audit-fixture-v1',
    'role_tokens': [{'encoder_id': 10+i, 'role_index': i} for i in range(6)],
    'entity_constant_classes': [{'encoder_id': 3, 'semantic_term': 'wd:Q9'}],
    'predicate_constant_classes': [{'encoder_id': 1, 'semantic_term': 'wd:P7'}, {'encoder_id': 2, 'semantic_term': 'wd:P8'}],
    'per_slot': [{'class_ids': [0,1,2,11,14] if i in (1,4) else [0,3,10,12,13,15],
                  'role_indices': [1,4] if i in (1,4) else [0,2,3,5]} for i in range(6)]}
encoder.output_vocab_payload = vocab_payload
vocab = OutputVocabulary(vocab_payload, encoder)
cid = 'http://www.wikidata.org/entity/statement/P7-AUDIT'
registry = {cid: {'constraint_family': 'inverse', 'constraint_family_supported': True,
    'constraint_type_index': 0, 'constrained_property': 'P7',
    'param_predicates': ['P2306'], 'param_objects': ['P8']}}
changed = {cid: {**registry[cid], 'param_objects': ['P7']}}
registry_path = BASE / 'registry_expected.parquet'
changed_path = BASE / 'registry_changed.parquet'
for path, value in ((registry_path,registry),(changed_path,changed)):
    pd.DataFrame({'registry_json':[json.dumps(value)]}).to_parquet(path)
encoded_registry = prepare_registry(encoder, registry)
raw = dict(source_index=0, source_key='evaluation-audit:1', family='inverse',
    constraint_id='iri:'+cid, subject='wd:Q100001', predicate='wd:P7', object='wd:Q100002',
    other_subject='', other_predicate='', other_object='',
    subject_predicates=['wd:P7'], subject_objects=['wd:Q100002'],
    object_predicates=[], object_objects=[], other_entity_predicates=[], other_entity_objects=[],
    described_owners=['wd:Q100001','wd:Q100002'], local_constraint_ids=['iri:'+cid],
    add_subject='wd:Q100002', add_predicate='wd:P8', add_object='wd:Q100001',
    del_subject='', del_predicate='', del_object='')
intern_record(encoder,raw)
row = encode_record(raw,encoder,vocab,encoded_registry)
evaluator = CandidateConstraintEvaluator(str(registry_path),encoder=encoder,assume_complete=True,
    constraint_scope='local',use_encoded_ids=True,hierarchy_path=None)
row = label_record(row,evaluator)
row_obj = SimpleNamespace(**row)
encoder.save(BASE/'globalintencoder.txt')
contract = {'representation_version':1, 'registry_sha256':sha(registry_path),
            'semantic_interner_sha256':sha(BASE/'globalintencoder.txt'),
            'output_vocabulary_sha256':'audit-fixture-v1'}
(BASE/'identity_contract.json').write_text(json.dumps(contract))
dataset = BASE/'df_val.parquet'
pd.DataFrame([row]).to_parquet(dataset)
graph = GRAPH.create_graph(row,None,encoder,encoded_registry,encoding='node_id',include_debug_fields=False)
graph_path = BASE/'val_graph-node_id.pt'
torch.save([graph], graph_path)
predictions = torch.tensor([[row[name] for name in SLOT_NAMES]])
support = EVAL.GlobalMetricsSupport(rows=[row_obj],evaluator=evaluator,dataset_path=dataset)
postprocess, state = support.build_postprocess()
output_dir = BASE/'evaluation_val'
metrics = EVAL._run_and_save(None,[graph],torch.device('cpu'),output_dir,
    precomputed_predictions=predictions,postprocess=postprocess,postprocess_state=state,
    prediction_rows=[row_obj],fidelity_support=support,
    artifact_context={'dataset_path':dataset,'graph_paths':[graph_path],'dataset_variant':'audit_fixture',
                      'split':'val','config_path':None,'checkpoint_path':None})
manifest = json.loads((output_dir/'predictions.manifest.json').read_text())
result = {'split_provenance': {'actual_dataset':'df_val.parquet','requested_artifact_context_split':'val',
    'recorded_top_level_split':manifest['split'],'recorded_dataset_split':manifest['dataset']['split'],
    'pfr':metrics['paper_metrics']['pfr'], 'micro_f1':metrics['micro_f1']}}
try:
    load_and_validate_predictions(output_dir/'predictions.parquet',rows=[row_obj],dataset_path=dataset,
        graph_paths=[graph_path],dataset_variant='audit_fixture',split='val')
except ValueError as exc:
    result['split_provenance']['correct_split_replay_error'] = str(exc)
else:
    raise AssertionError('Expected split mismatch')
replayed,_ = load_and_validate_predictions(output_dir/'predictions.parquet',rows=[row_obj],dataset_path=dataset,
    graph_paths=[graph_path],dataset_variant='audit_fixture')
assert torch.equal(replayed,predictions)
result['split_provenance']['default_test_replay_preserves_slots'] = True
changed_evaluator = CandidateConstraintEvaluator(str(changed_path),encoder=encoder,assume_complete=True,
    constraint_scope='local',use_encoded_ids=True,hierarchy_path=None)
changed_support = EVAL.GlobalMetricsSupport(rows=[row_obj],evaluator=changed_evaluator,dataset_path=dataset)
changed_postprocess, changed_state = changed_support.build_postprocess()
changed_metrics = EVAL._run_and_save(None,[graph],torch.device('cpu'),BASE/'evaluation_changed_registry',
    precomputed_predictions=replayed,postprocess=changed_postprocess,postprocess_state=changed_state,
    prediction_rows=[row_obj],fidelity_support=changed_support,
    artifact_context={'dataset_path':dataset,'graph_paths':[graph_path],'dataset_variant':'audit_fixture',
                      'config_path':None,'checkpoint_path':None})
changed_manifest=json.loads((BASE/'evaluation_changed_registry/predictions.manifest.json').read_text())
result['registry_drift'] = {'expected_registry_sha256':sha(registry_path),
    'actual_changed_registry_sha256':sha(changed_path),
    'expected_definition':'P7 inverse property P8','changed_definition':'P7 inverse property P7',
    'same_raw_candidate':predictions.tolist()[0],
    'original_pfr':metrics['paper_metrics']['pfr'],'changed_pfr':changed_metrics['paper_metrics']['pfr'],
    'original_primary_post':state['paper_metric_instances'][0]['post_satisfied'],
    'changed_primary_post':changed_state['paper_metric_instances'][0]['post_satisfied'],
    'changed_manifest_still_claims_expected_registry':changed_manifest['identity_contract']['registry_sha256']==sha(registry_path),
    'changed_manifest_matches_original_identity_contract':changed_manifest['identity_contract']==manifest['identity_contract']}
# Explicit correctly labeled artifacts are rejected by exactly the default replay call used by 09.
frame=pd.read_parquet(output_dir/'predictions.parquet')
proper_path,_,_=write_prediction_artifacts(BASE/'proper_val',frame,config_path=None,checkpoint_path=None,
    dataset_path=dataset,graph_paths=[graph_path],dataset_variant='audit_fixture',split='val')
try:
    load_and_validate_predictions(proper_path,rows=[row_obj],dataset_path=dataset,
        graph_paths=[graph_path],dataset_variant='audit_fixture')
except ValueError as exc:
    result['split_provenance']['proper_val_artifact_default_replay_error']=str(exc)
else:
    raise AssertionError('Expected correctly tagged val artifact to reject default test replay')
assert result['registry_drift']['original_primary_post']==[1]
assert result['registry_drift']['changed_primary_post']==[0]
from modules.repair_eval import evaluate_paper_metric_instance
from modules.identity_metrics import semantic_fidelity
# Independent expected outcomes for this two-node inverse-property graph.
# No reverse edge exists initially. Complete deletion removes its sole trigger;
# a correct reverse addition satisfies it while preserving the base statement.
expected_cases = [
    ('historical_reverse', [12,2,10,0,0,0], 'satisfied', 1, 1, 'preserved', True),
    ('noop', [0,0,0,0,0,0], 'violated', 0, 0, 'preserved', False),
    ('delete_base', [0,0,0,10,11,12], 'satisfied', 1, 0, 'removed', False),
    ('partial_base_deletion', [0,0,0,10,11,0], 'unknown', 0, 0, 'unknown', False),
    ('missing_role', [13,2,10,0,0,0], 'unknown', 0, 0, 'preserved', False),
    ('input_UNK_is_not_output_identity', [20,20,20,0,0,0], 'unknown', 0, 0, 'preserved', False),
    ('wrong_inverse_property', [12,1,10,0,0,0], 'violated', 0, 0, 'preserved', False),
    ('delete_then_reinsert_base', [10,11,12,10,11,12], 'violated', 0, 0, 'preserved', False),
]
result['independent_evaluation_checks'] = []
for name, slots, outcome, pfr, eppf, preservation, exact in expected_cases:
    details = evaluator.evaluate_full(row_obj,candidate_slots=slots)
    event = evaluate_paper_metric_instance(row=row_obj,evaluator=evaluator,candidate_slots=slots,
        constraint_type='inverse',row_index=0,none_class=0)
    fidelity = semantic_fidelity(row_obj,slots,vocab)
    assert details['post_outcomes'] == [outcome], name
    assert event['events']['pfr'] == {'numerator':pfr,'denominator':1}, name
    assert event['events']['eppf'] == {'numerator':eppf,'denominator':1}, name
    assert event['base_preservation_outcome'] == preservation, name
    assert fidelity['exact_semantic_action'] == exact, name
    result['independent_evaluation_checks'].append({'case':name,'slots':slots,'outcome':outcome,
        'pfr':event['events']['pfr'],'eppf':event['events']['eppf'],
        'base_preservation_outcome':preservation,'fidelity':fidelity})
role_deletion=[0,0,0,10,11,12]
constant_deletion=[0,0,0,10,1,12]
assert evaluator.evaluate_full(row_obj,candidate_slots=role_deletion)['resolved_del'] == evaluator.evaluate_full(row_obj,candidate_slots=constant_deletion)['resolved_del']
assert semantic_fidelity(row_obj,role_deletion,vocab)['actions'] == semantic_fidelity(row_obj,constant_deletion,vocab)['actions']
result['role_constant_semantic_parity_passed']=True
path=BASE.parent/'evaluation_counterexamples.json'
path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
