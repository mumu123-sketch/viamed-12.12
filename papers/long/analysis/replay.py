"""Read archived training and development trajectories and print non-identifying counts.
Run inside the original experiment environment with python -B replay.py.
No model, GPU, private patient export, or held-out split is required.
"""
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get('VIAMED_ROOT', Path.home() / 'code-ty/6'))
ENV = ROOT/'scripts/viamed_historical_pair_reproduction_20261210/frozen/scripts/viamed_crosscomplaint_original_recipe_v1'
sys.path.insert(0, str(ENV))
import env

def read(p):
    return json.loads(p.read_text())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with gzip.open(p, 'rt') as stream:
        for line in stream:
            yield json.loads(line)

def node_after(case, prefix):
    s = env.initial_node()
    for a in prefix:
        s, _ = env.transition(case, s, a)
    return s

base = read(ROOT/'reports/viamed_paper_draft_20261212/evidence.json')
assert base['test_used'] is False
data = ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/valid/rl_dev_cases.jsonl.gz'
assert digest(data) == base['safety']['provenance']['case_data_sha256']
assert digest(ENV/'env.py') == base['safety']['provenance']['env_sha256']
cases = {c['case_id']:c for c in rows(data)}
assert len(cases) == len({c['patient_key'] for c in cases.values()}) == 300
out = dict(development_patients=300, test_used=False, by_policy={})
branches = ['clean','assessment_correction','disposition_correction','omitted_evidence_completion']
keys = {}
success_by_arm = {}
for arm in ['sft','viamed_v2','viamed_v3']:
    entry = base['sources'][arm]
    source = Path(entry['results']).parent/'traces.jsonl.gz'
    assert digest(source) == entry['trace_sha256']
    m = out['by_policy'][arm] = {}
    complete = {k:set() for k in branches}
    seen = {}
    for row in rows(source):
        if row['family'] not in ['clean','simple_recovery']:
            continue
        assert not row['test_used']
        key = row['case_id']
        c = cases[key]
        b = 'clean' if row['family']=='clean' else row['branch']
        assert (key,b) not in seen
        seen[key,b] = row['prefix']
        s = node_after(c,row['prefix'])
        k = m.setdefault(b,Counter())
        k['tasks'] += 1
        k['start_ready'] += env.ready_to_finalize(c,s)
        initial = env.expected(c)
        pattern=''.join('1' if lab['out_of_reference'] else '0' for lab in c['labs'])
        k['pattern_'+pattern]+=1
        k['completed_'+pattern]+=int(row['qualified_completion'])
        k['n_'+initial] += 1
        k['n_'+env.disposition(c)] += 1
        k['actions'] += len(row['actions'])
        if b == 'disposition_correction':
            assert s.assessment == initial and s.disposition != env.disposition(c)
            k['first_'+initial+'_'+row['actions'][0]] += 1
        if b=='assessment_correction':
            assert s.assessment in ['A08','A09'] and s.assessment != initial
        ready = False
        ever_lost = False
        for i,a in enumerate(row['actions']):
            if a not in env.actions(s):
                break
            if b=='omitted_evidence_completion' and not ready and env.ready_to_finalize(c,s):
                raise AssertionError('Unexpected initial readiness')
            if ready and i==ready_at+1:
                k['next_'+a] += 1
            s, _ = env.transition(c,s,a)
            q = env.ready_to_finalize(c,s)
            if ready and not q:
                ever_lost = True
            if q and not ready:
                ready_at = i
                if i==len(row['actions'])-1:
                    k['no_next'] += 1
            ready |= q
        assert env.qualified(c,s) == row['qualified_completion']
        if b=='omitted_evidence_completion':
            assert ready == row['repair_selected']
        k['ready_once'] += ready
        k['ready_final'] += env.ready_to_finalize(c,s)
        k['ever_lost'] += ever_lost
        k['final_'+(s.assessment or 'unset')] += 1
        k['correct_'+initial] += (s.assessment == initial)
        state = 'completed' if env.qualified(c,s) else 'premature' if row['destructive'] else 'truncated' if row['truncated'] else 'other'
        k[('ever_' if ready else 'never_')+state] += 1
        if env.qualified(c,s):
            assert ready
            k['success_'+initial] += 1
            k['success_'+env.disposition(c)] += 1
            complete[b].add(key)
            if b=='disposition_correction':
                k['direct_plan_finish'] += row['actions']==[env.disposition(c),'A13']
    assert len(seen)==1200
    if keys:
        assert keys==seen
    keys = seen
    for b in branches:
        if b=='clean':
            assert len(complete[b])==base['methods'][arm]['by_family'][b]['qualified']
        else:
            assert len(complete[b])==base['methods'][arm]['by_branch'][b]['qualified']
    success_by_arm[arm]=complete
    clean, judgment, plan, omissions = (complete[b] for b in branches)
    m['joint'] = dict(clean_and_plan=len(clean & plan),plan_only_vs_clean=len(plan-clean),
                      any_recovery=len(judgment | plan | omissions),
                      clean_and_any_recovery=len(clean & (judgment | plan | omissions)),
                      all_four=len(clean & judgment & plan & omissions),
                      success_count_histogram=Counter(sum(k in s for s in complete.values()) for k in cases))

out['strata']={}
for lab in ['A08','A09']:
    group = {key for key,c in cases.items() if env.expected(c)==lab}
    a=success_by_arm['sft']['clean'] & group
    b=success_by_arm['viamed_v3']['clean'] & group
    out['strata'][lab]=dict(n=len(group),both=len(a&b),gain=len(b-a),loss=len(a-b),neither=len(group-(a|b)))
v3=ROOT/'outputs/viamed_single_recovery_credit_v3_balanced/execution_dual_v1/training/viamed'
log=v3/'training.jsonl'
train=[json.loads(line) for line in log.read_text().splitlines()]
assert [r['opportunities_done'] for r in train]==list(range(1,129))
out['training_sha256']=digest(log)
out['training']={}
assert out['training_sha256']==read(v3/'trained.json')['training_trace_sha256']
sched=ROOT/'outputs/viamed_single_recovery_credit_v3_balanced/schedule.json'
pool=ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz'
assert digest(sched)=='f4205713b394ac68c672d003d63f5c8df33b733ea9a3e2d29969e97812aad8d3'
assert digest(pool)=='2ffde692668e74d4f570c1a80632ece82f75027a9bb193d49f02d3c9295c7793'
train_cases={c['case_id']:c for c in rows(pool)}
out['reference_counts']={n:Counter(env.expected(c) for c in pool0.values()) for n,pool0 in [('train',train_cases),('dev',cases)]}
for row,slot in zip(train,read(sched),strict=True):
    assert slot['branch']==row['branch']
    c=train_cases[slot['case_id']]
    label=env.expected(c)
    assert len(row['sampled_trajectories'])==8 and len(row['pair_states'])<=4
    pairs = [p for st in row['pair_states'] for p in st['pairs']]
    assert all(0<len(st['pairs'])<=3 for st in row['pair_states'])
    for branch in ['all', row['branch']]:
        c=out['training'].setdefault(branch,Counter())
        c[label]+=1
        c.update(dict(roots=1,successes=row['successful_rollouts'],mixed=int(0<row['successful_rollouts']<8),
                      all_success=int(row['successful_rollouts']==8),zero=int(row['successful_rollouts']==0),
                      flat_with_pairs=int(row['successful_rollouts'] in [0,8] and bool(pairs)),
                      prefixes=len(row['pair_states']),pairs=len(pairs),
                      direct_judgments=sum(set(p)=={'A08','A09'} for p in pairs),
                      finish_vs_judgment=sum(p[0]=='A13' and p[1] in ['A08','A09'] for p in pairs),
                      positive_plan=sum(p[0] in ['A10','A11','C08'] for p in pairs),
                      input_tokens=row['input_tokens'],forward_calls=row['forward_calls'],
                      opportunity_seconds=row['opportunity_seconds']))
print(json.dumps(out,sort_keys=True))
