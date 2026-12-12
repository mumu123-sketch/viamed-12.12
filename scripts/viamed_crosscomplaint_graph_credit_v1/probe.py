"""One paired 32-state update, with the original SFT restored between arms."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

from fast import ROOT, OUT, GraphPolicy, base, engine, env, rows, save, sha, values

TRAIN = ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz'


def assemble():
    patients = list(rows(TRAIN))
    categories = defaultdict(list)
    used = set()
    for category in ('composite', 'single', 'ordinary', 'eligible_end'):
        for case in patients:
            if case['patient_key'] in used:
                continue
            canonical = env.canonical(case)
            if category == 'composite':
                if not case['labs'][0]['out_of_reference']:
                    continue
                prefix = canonical[:canonical.index('A02') + 1] + ['A09']
            elif category == 'single':
                branch = next(x for x in env.branches(case) if x[0] == 'assessment_correction')
                prefix = list(branch[1][:branch[2]])
            elif category == 'ordinary':
                if env.expected(case) != 'A09':
                    continue
                prefix = canonical[:canonical.index('A09')]
            else:
                prefix = canonical[:-1]
            assert case['split'] == 'train'
            used.add(case['patient_key'])
            categories[category].append(dict(case_id=case['case_id'], history=prefix, category=category))
            if len(categories[category]) == 8:
                break
        assert len(categories[category]) == 8
    return [row for group in categories.values() for row in group]


def verify_states(entries):
    from copy import deepcopy
    patients = {c['case_id']:c for c in rows(TRAIN)}
    report = defaultdict(int)
    for entry in entries:
        case = patients[entry['case_id']]
        node = base.replay(case, entry['history'])
        allowed = env.actions(node)
        successors = [env.transition(case,node,a)[0] if a in allowed else None for a in env.CATALOG]
        q = dict(zip(env.CATALOG, values(env,case,node,successors)))
        group = entry['category']
        target = 'A04' if group == 'composite' else 'A13' if group == 'eligible_end' else env.expected(case)
        assert q[target] > 0
        if group != 'eligible_end':
            assert q['A13'] == 0
        if group == 'composite':
            changed = deepcopy(case)
            changed['labs'][1]['out_of_reference'] = not case['labs'][1]['out_of_reference']
            changed['views'][1] = {'held_back':True}
            changed['ecg'] = [] if case['ecg'] else [{'held_back':True}]
            assert env.model_input(changed,node,entry['history']) == env.model_input(case,node,entry['history'])
            changed_successors = [env.transition(changed,node,a)[0] if a in allowed else None for a in env.CATALOG]
            assert dict(zip(env.CATALOG,values(env,changed,node,changed_successors))) == q
        entry['target'] = target
        report[group] += 1
    return dict(report)


def paired():
    import torch
    release = json.loads((OUT/'release.json').read_text())
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p)) == h for p,h in release[section].items())
    model, tokenizer, counts = engine.load(release)
    policy = GraphPolicy(model, tokenizer, counts)
    # FP32 original on host for exact rewind after the baseline update.
    original = [p.detach().cpu().clone() for p in model.parameters()]
    patients = {c['case_id']:c for c in rows(TRAIN)}
    jobs = []
    entries = json.loads((OUT/'probe_states.json').read_text())
    start = time.monotonic()

    def metrics(job, scored):
        probabilities = dict(zip(policy.ids, scored['probabilities']))
        target = probabilities[job['target']]
        competing = probabilities['A13'] if job['target'] != 'A13' else max(p for a,p in probabilities.items() if a != 'A13')
        return dict(p=target, margin=math.log(max(target,1e-300)) - math.log(max(competing,1e-300)))

    for i, entry in enumerate(entries,1):
        case = patients[entry['case_id']]
        history = entry['history']
        node = base.replay(case, history)
        scored = policy.score(case,node,history)
        old, samples = policy.action_values(case,node,history,entry['category'],scored,24,20261091*10**12+i*10**8+50_000_000)
        # A synthetic single-repair state is a mechanism check; the original schedule uses composite starts.
        fallback = entry['category'] in ('composite','single') and not any(old)
        graph = values(env,case,node,scored['successors']) if fallback else old
        jobs.append(dict(entry, case=case, node=node, score=scored, old=old, graph=graph,
                         fallback=fallback, before=metrics(entry,scored), samples=samples))
        policy.cache.clear()
        save(OUT/'probe_progress.json',dict(stage='SCORING_STATES',done=i,total=len(entries),seconds=time.monotonic()-start))

    for arm in ('old','graph'):
        optimizer = engine.UpdateAdam(model)
        for i, job in enumerate(jobs,1):
            score = job['score']
            coeff = base.kernel.action_coefficients(score['probabilities'],job[arm],score['labels'],1/len(jobs),boundary=True)
            policy.backward_catalog(score,coeff)
            save(OUT/'probe_progress.json',dict(stage=f'BACKWARD_{arm.upper()}',done=i,total=len(jobs),seconds=time.monotonic()-start))
        norm = optimizer.step()
        del optimizer
        for job in jobs:
            policy.cache.clear()
            job[arm+'_post'] = metrics(job,policy.score(job['case'],job['node'],job['history']))
        if arm == 'old':
            with torch.no_grad():
                for p,source in zip(model.parameters(),original):
                    p.copy_(source)
    repairs = [j for j in jobs if j['category'] == 'composite' and j['fallback']]
    wins = sum(j['graph_post']['p'] > max(j['before']['p'],j['old_post']['p'])+1e-8
               and j['graph_post']['margin'] > j['old_post']['margin']+1e-4 for j in repairs)
    ending = [j for j in jobs if j['category']=='eligible_end']
    ordinary = [j for j in jobs if j['category']=='ordinary']
    mean_loss = lambda group: sum(j['before']['p']-j['graph_post']['p'] for j in group)/len(group)
    passed = len(repairs) >= 4 and wins > len(repairs)/2 and mean_loss(ending) <= .01 and mean_loss(ordinary) <= .01
    table = [{k:j[k] for k in ('category','target','fallback','samples','before','old_post','graph_post')} for j in jobs]
    result = dict(passed=passed,release_sha256=sha(OUT/'release.json'),composite_fallback=len(repairs),
                  composite_wins=wins,mean_eligible_end_p_drop=mean_loss(ending),mean_ordinary_p_drop=mean_loss(ordinary),
                  seconds=time.monotonic()-start,states=table)
    save(OUT/'probe_result.json',result)


if __name__ == '__main__':
    paired()
