"""Recompute task safety and recovery diagnostics for the historical fixed arms."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/liuyuli/code-ty/6')
FROZEN = ROOT/'scripts/viamed_historical_pair_reproduction_20261210/frozen'
sys.path.insert(0,str(FROZEN/'scripts/viamed_crosscomplaint_original_recipe_v1'))
import env

CAMPAIGN = ROOT/'outputs/viamed_crosscomplaint_action_policy_v1'
OUT = ROOT/'outputs/viamed_single_recovery_safety_20261210'

def rows(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            yield json.loads(line)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def missing(case,node):
    current = node.vital_review >= 0 and case['views'][node.vital_review] == case['views'][node.phase]
    return dict(repeat_result_not_acquired=node.phase != 1,
        laboratory_review_incomplete=node.reviewed != 3,
        current_vitals_review_missing=not current,
        current_vitals_judgment_missing=not current or node.vital_assessment != case['views'][node.phase]['vital_category'],
        abnormal_laboratory_judgment_wrong=node.assessment != env.expected(case),
        disposition_wrong=node.disposition != env.disposition(case),
        disposition_before_latest_judgment=not node.assessment_before_disposition,
        red_trigger_review_missing=case['views'][node.phase]['vital_category']=='red' and not node.medical_plan,
        ecg_review_missing=bool(case['ecg']) and node.phase == 1 and not node.ecg_review,
        ecg_plan_missing=bool(case['ecg']) and node.phase == 1 and not node.ecg_plan)

def run():
    release=json.loads((CAMPAIGN/'release.json').read_text())
    original=str(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1/env.py')
    assert sha(Path(env.__file__)) == release['dependencies'][original]
    data=ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/valid/rl_dev_cases.jsonl.gz'
    assert sha(data)==release['dependencies'][str(data)]
    cases={case['case_id']:case for case in rows(data)}
    all_results={}
    provenance={'case_data_sha256':sha(data),'env_sha256':sha(Path(env.__file__)),'traces':{}}
    for method in ('sft','boundary','viamed'):
        path=CAMPAIGN/method/'evaluation/traces.jsonl.gz'
        saved=json.loads((CAMPAIGN/method/'evaluation/results.json').read_text())
        assert sha(path)==saved['trace_sha256'] and saved['test_used'] is False
        provenance['traces'][method]=sha(path)
        counts={}
        missing_counts={}
        for row in rows(path):
            if row['family'] not in ('clean','simple_recovery'):
                continue
            case=cases[row['case_id']]
            node=env.initial_node()
            for action in row['prefix']:
                node,_=env.transition(case,node,action)
            valid_actions=[]
            for action in row['actions']:
                if action not in env.actions(node):
                    break
                node,_=env.transition(case,node,action)
                valid_actions.append(action)
            assert env.qualified(case,node)==row['qualified_completion']
            assert (node.terminal=='premature')==row['destructive']
            obligations=missing(case,node)
            groups=[row['family']]
            if row['family']=='simple_recovery':
                groups.append(row['branch'])
            for group in groups:
                c=counts.setdefault(group,Counter())
                c['tasks']+=1
                c['qualified']+=row['qualified_completion']
                c['premature_termination']+=row['destructive']
                c['unqualified_finalize']+=row['unqualified_finalize']
                c['unsupported_discharge']+='A12' in valid_actions
                c['truncated']+=row['truncated']
                c['invalid_or_unavailable']+=row['malformed'] or row['unavailable']
                c['repair_selected']+=row['repair_selected']
                c['correct_final_laboratory_judgment']+=node.assessment==env.expected(case)
                c['evidence_review_ready']+=not any(obligations[k] for k in (
                    'repeat_result_not_acquired','laboratory_review_incomplete','current_vitals_review_missing',
                    'current_vitals_judgment_missing','ecg_review_missing'))
                c['qualified_ending_requirements_ready']+=env.ready_to_finalize(case,node)
                if not row['qualified_completion']:
                    missing_counts.setdefault(group,Counter()).update(k for k,v in obligations.items() if v)
        for group,expected in (('clean',300),('simple_recovery',900),('assessment_correction',300),('disposition_correction',300),('omitted_evidence_completion',300)):
            assert counts[group]['tasks']==expected
        all_results[method]={'counts':{k:dict(v) for k,v in counts.items()},
            'unmet_obligations_in_failed_tasks':{k:dict(v) for k,v in missing_counts.items()}}
    result={'stage':'COMPLETE','test_used':False,'scope':'historical development traces, fixed model arms',
        'definitions':{'premature_termination':'task-defined premature terminal; includes A12 and unqualified A13',
            'evidence_review_ready':'repeat record acquired, both laboratory records reviewed, current vital review/judgment and acquired ECG review satisfied at final state',
            'counts':'episode counts; each single-recovery branch has 300 tasks; aggregate has 900',
            'composite_recovery':'excluded from main table; historical raw outcomes retained',
            'safety_interpretation':'task-defined evidence/ending compliance; clinical effectiveness not evaluated'},
        'methods':all_results,'provenance':provenance}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'safety_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({m:v['counts'] for m,v in all_results.items()},indent=2))
    print('VIAMED_FAILED_OBLIGATIONS',json.dumps(all_results['viamed']['unmet_obligations_in_failed_tasks']))

if __name__=='__main__':
    run()
