"""Small separating examples for the actual Table 1 formulas versus current code.

Expected paper values are evaluated directly from the printed formulas, without
calling production constraint functions. Only current-code results use them.
"""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from modules.constraint_checkers import EvidenceState, ConstraintInstance, parse_constraint_instance, evaluate_constraint_detailed
from modules.class_hierarchy import ClassHierarchy
A,B,C,D=1,2,3,4
P,R,P31,P279=7,8,31,279

def state(facts, *, witness=(0,0,0)):
    return EvidenceState(facts_by_entity=facts,predicates_present={s:set(props) for s,props in facts.items()},
        assume_complete=True,missing_edits=set(),focus_subject=A,focus_predicate=P,focus_object=B,
        other_subject=witness[0],other_predicate=witness[1],other_object=witness[2])

def definition(family):
    return ConstraintInstance(constraint_id=100,constraint_type=family,constraint_type_id=0,
        constrained_property=P,required_properties={R},allowed_items={D},allowed_classes={D},
        relation_predicates=[P31],inverse_properties=[R],conflict_properties={R},
        selector='instance',p31_predicate=P31,p279_predicate=P279)

def current(s,c,hierarchy=None):
    return evaluate_constraint_detailed(s,c,{P,R,P31,P279},hierarchy=hierarchy).outcome.value

def truth(condition):
    return 'satisfied' if condition else 'violated'

results=[]
def record(name,paper,actual,expected_paper,expected_code,explanation):
    assert paper==expected_paper,(name,'paper',paper)
    assert actual==expected_code,(name,'code',actual)
    assert paper!=actual,name
    results.append(dict(case=name,paper=paper,current_code=actual,explanation=explanation))

ids={'P7':P,'P8':R,'P31':P31,'P279':P279,'Q4':D,'Q21503252':50}
# Table Inv comes from P1696; current parser requires P2306.
s=state({A:{P:{B}},B:{R:{A}}})
c=parse_constraint_instance(constraint_id=100,constraint_type='inverse',constraint_type_id=0,
    constrained_property_raw='P7',param_predicates_raw=['P1696'],param_objects_raw=['P8'],
    resolve_id=lambda x:ids.get(x,0),p31_predicate=P31,p279_predicate=P279)
record('inverse_parameter_P1696',truth(s.has_statement(B,R,A)),current(s,c),
    'satisfied','unknown','Paper accepts P1696=P8; current definition is invalid without exactly one P2306.')
# Table Rel defaults to P31/P279; code requires selector P2309.
s=state({A:{P:{B},P31:{D}},B:{}})
c=parse_constraint_instance(constraint_id=100,constraint_type='type',constraint_type_id=0,
    constrained_property_raw='P7',param_predicates_raw=['P2308'],param_objects_raw=['Q4'],
    resolve_id=lambda x:ids.get(x,0),p31_predicate=P31,p279_predicate=P279)
paper_classes=s.values_for(A,P31)|s.values_for(A,P279)
record('typing_missing_selector_default',truth(bool(paper_classes&{D})),current(s,c),
    'satisfied','unknown','Paper defaults relations; current parser marks missing P2309 invalid.')
# Removing only the focal triple leaves another constrained value C.
for family in ('inverse','symmetric','valueRequiresStatement'):
    s=state({A:{P:{C}},B:{},C:{}})
    paper=truth(not s.has_statement(A,P,B))
    record(f'{family}_remaining_value_after_focal_deletion',paper,current(s,definition(family)),
        'satisfied','violated','Printed focal-statement absence is sufficient; code checks the remaining A-P7-C occurrence.')
s=state({A:{P:{C}},B:{P31:{D}},C:{}})
paper=truth(not s.has_property(A,P) or bool((s.values_for(B,P31)|s.values_for(B,P279))&{D}))
record('valueType_remaining_value_after_focal_deletion',paper,current(s,definition('valueType')),
    'satisfied','violated','Paper keeps checking focal B, which is typed; code checks current value C, whose complete map has no P31.')
s=state({A:{P:{C}},B:{},C:{},D:{P:{C}}},witness=(D,P,B))
paper=truth(not(s.has_statement(A,P,B) and s.other_predicate==P and s.other_object==B and s.other_subject!=A))
record('distinct_remaining_value_after_focal_deletion',paper,current(s,definition('distinct')),
    'satisfied','violated','Paper sees absent base; code detects that A and D both own current value C.')
s=state({A:{P:{B}},B:{},D:{}},witness=(D,P,B))
paper=truth(not(s.has_statement(A,P,B) and s.other_predicate==P and s.other_object==B and s.other_subject!=A))
record('distinct_deleted_witness_still_matches_metadata',paper,current(s,definition('distinct')),
    'violated','satisfied','Printed condition never tests whether the recorded witness still exists in G; current code uses actual owners.')
# Both a background path and a wholly local P279 path contradict direct-only text.
for kind in ('background','local'):
    facts={A:{P:{B},P31:{C}},B:{}}
    if kind=='local':facts[C]={P279:{D}};facts[D]={}
    s=state(facts)
    hierarchy=ClassHierarchy(parents={C:{D},D:set()} if kind=='background' else {},
        complete={C:True,D:True} if kind=='background' else {})
    paper=truth(bool((s.values_for(A,P31)|s.values_for(A,P279))&{D}))
    record(f'type_transitive_{kind}_path',paper,current(s,definition('type'),hierarchy),
        'violated','satisfied','The direct class C is not allowed class D; code follows C-P279-D.')
s=state({A:{P:{B}},B:{}})
paper='unknown' if not(s.values_for(A,P31)|s.values_for(A,P279)) else 'unreachable'
record('type_empty_complete_map',paper,current(s,definition('type')),
    'unknown','violated','Table requires nonempty typing evidence; current closed-world complete map proves missing P31.')
# dec_G in the paper requires predicate closure; current closed-world maps do not.
s=state({A:{P:{B}},B:{}})
closure={P}
dec=lambda subject,predicate:subject in s.facts_by_entity and predicate in closure
paper='unknown' if not(dec(A,P) and dec(A,R)) else 'unreachable'
record('requires_missing_predicate_from_closure',paper,current(s,definition('itemRequiresStatement')),
    'unknown','violated','Current complete A map makes absent required P8 a definite missing statement even though P8 was not observed anywhere locally.')
s=state({A:{},B:{}})
closure={P}
dec=lambda subject,predicate:subject in s.facts_by_entity and predicate in closure
paper='unknown' if not(dec(A,P) and dec(A,R)) else 'unreachable'
record('conflict_removed_trigger_and_absent_support_predicate',paper,current(s,definition('conflictWith')),
    'unknown','satisfied','Table always gates on conflicting predicate decidability; code recognizes complete removal of the constrained trigger.')
path=Path(__file__).with_name('evaluation_table1_counterexamples.json')
path.write_text(json.dumps({'separating_cases':len(results),'cases':results},indent=2)+'\n')
print(json.dumps({'separating_cases':len(results),'all_expected_differences_reproduced':True}))
