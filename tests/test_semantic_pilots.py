import importlib.util
from pathlib import Path
import sys
import pytest
from modules.inference_policy import candidate_decoder_enabled
from modules.parallel_candidate_metrics import submit_candidate_metrics
from modules.config import TrainingConfig


def test_worker_setting_and_serial_fallback():
    assert TrainingConfig.from_mapping({'direct_safety':{'validator_workers':4}}).direct_safety.validator_workers==4
    with pytest.raises(ValueError,match='non-negative integer'):
        TrainingConfig.from_mapping({'direct_safety':{'validator_workers':-1}})
    class Evaluator:
        def evaluate_candidate_metrics(self,row,*,candidates,primary_factor_index):
            return row,candidates,primary_factor_index
    assert submit_candidate_metrics(Evaluator(),None,'row',[(1,2,3,0,0,0)],2).result()==('row',[(1,2,3,0,0,0)],2)


@pytest.mark.parametrize('trained', [False, True])
def test_decoder_can_be_matched_independently_of_training(trained):
    assert candidate_decoder_enabled('auto',trained)==trained
    assert candidate_decoder_enabled('candidates',trained)
    assert not candidate_decoder_enabled('argmax',trained)


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/evaluate_semantic_pilot.py'
    spec=importlib.util.spec_from_file_location('pilot_test',path)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=obj
    spec.loader.exec_module(obj)
    return obj


def test_unknown_coverage_loss_cannot_count_as_safe_preserving():
    fn=module().safe_preserving
    d={'events':{'eppf':{'numerator':1},'srr':{'numerator':0}},
       'pre_checkable':[True,True],'post_checkable':[True,False]}
    assert not fn(d)
    d['post_checkable']=[True,True]
    assert fn(d)


def test_population_weights_do_not_treat_balanced_sample_as_population():
    records=[]
    for family,tp,fp in [('large',1,0),('small',0,1)]:
        detail={'events':{'pfr':{'numerator':tp,'denominator':1}},
            'fidelity':{'actions':{'add':{'tp':tp,'fp':fp,'fn':fp}},'malformed_operations':0,
                        'ungrounded_operations':0,'exact_semantic_action':bool(tp)},
            'lost_checkable':0,'pre_checkable_count':1}
        records.append({'constraint_type':family,'argmax':detail,'candidates':detail})
    result=module().summarize(records,{'large':90,'small':10})
    assert result['argmax']['micro_f1']==pytest.approx(.9)
    assert result['candidates']['paper_metrics']['pfr']['value']==pytest.approx(.9)


def test_explicit_decoder_requires_separate_output(monkeypatch):
    path=Path(__file__).resolve().parents[1]/'src/09_eval.py'
    spec=importlib.util.spec_from_file_location('decoder_cli_test',path)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=obj
    spec.loader.exec_module(obj)
    monkeypatch.setattr(sys,'argv',[str(path),'--decoder','candidates'])
    with pytest.raises(ValueError,match='evaluation tag'):
        obj.parse_args()
