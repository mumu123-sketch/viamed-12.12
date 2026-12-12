"""Three matched curriculum arms and automatic staged development evaluation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event
from pathlib import Path
import fcntl
import gzip
import json
import os
import sys
import time
from train import ROOT,HERE,OUT,MANIFEST,base,env,rows,sha,save,json_read,checked_release
from credit import histories
from resource_queue import execute

PARENT=ROOT/'outputs/viamed_crosscomplaint_state_transition_rl_v1'
SFT=ROOT/'outputs/viamed_crosscomplaint_action_policy_v1/sft/evaluation'


def prepare():
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/'review.json').exists()
    old=json_read(PARENT/'release.json')
    cases={c['case_id']:c for c in rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz')}
    schedule=json_read(PARENT/'schedule.json')
    states=[]; counts={'short':0,'middle':0,'original':0};n=0
    for item in schedule:
        item['original_history']=list(item['history'])
        full=histories(env,cases[item['case_id']],item['history'])
        if item['branch']=='assessment_correction':
            kind=('short','middle','original')[n%3] if n<60 else 'original'
            index=max(0,len(full)-3) if kind=='short' else len(full)//2 if kind=='middle' else 0
            item['history']=full[index];n+=1;counts[kind]+=1
        else:kind='ordinary'
        item['curriculum']=kind
        states.append(histories(env,cases[item['case_id']],item['history']))
    assert n==61 and counts=={'short':20,'middle':20,'original':21}
    assert len(schedule)==128 and len({i['case_id'] for i in schedule})==128
    save(OUT/'schedule.json',schedule);save(OUT/'states.json',states)
    (OUT/'task_manifest.json').write_bytes(MANIFEST.read_bytes())
    deps=dict(old['dependencies'],**old['source'])
    for f in [PARENT/'release.json',OUT/'schedule.json',OUT/'states.json',OUT/'task_manifest.json',SFT/'results.json',SFT/'traces.jsonl.gz']:
        deps[str(f)]=sha(f)
    release={k:old[k] for k in ['checkpoint','checkpoint_files','seed','G','H','learning_rate','weight_decay','clip','kappa','boundary_lambda','precision','requirements']}
    release.update(source={str(p):sha(p) for p in HERE.glob('*.py')},dependencies=deps,
                   methods=['terminal','boundary','viamed'],opportunities=128,stages=[32,128],
                   kl_weight=.02,pair_weight=.1,action_policy='full catalog normalized sequence+EOS',
                   curriculum=counts,kl_scope='one rotating static witness prefix per opportunity, shared by all arms',test_used=False,
                   stage_gate='ViaMed composite > SFT, Terminal, Boundary; ordinary within 2pp of each; no-progress <= Boundary+2pp')
    save(OUT/'release.json',release)
    save(OUT/'status.json',dict(stage='AWAITING_REVIEW',release_sha256=sha(OUT/'release.json')))


def summarize(limit):
    paths={'sft':SFT,**{m:OUT/m/f'evaluation-{limit:03d}' for m in ['terminal','boundary','viamed']}}
    results={};outcomes={}
    for method,path in paths.items():
        d=json_read(path/'results.json')
        assert d['stage']=='COMPLETE' and not d['test_used']
        assert d['release_sha256']==sha(path/'release.json') and d['trace_sha256']==sha(path/'traces.jsonl.gz')
        assert (path/'task_manifest.json').read_bytes()==MANIFEST.read_bytes()
        if method!='sft':assert json_read(path/'release.json')['campaign_release_sha256']==sha(OUT/'release.json')
        results[method]=d['by_family']
        with gzip.open(path/'traces.jsonl.gz','rt') as stream:
            trace=[json.loads(line) for line in stream]
        outcomes[method]={(r['family'],r['case_id'],r['branch']):r['qualified_completion'] for r in trace}
        assert len(outcomes[method])==1439
        for family,stats in d['by_family'].items():
            selected=[r for r in trace if r['family']==family]
            assert len(selected)==stats['tasks'] and sum(r['qualified_completion'] for r in selected)==stats['qualified']
    paired={m:{f:dict(gains=sum(v and not outcomes[m][k] for k,v in outcomes['viamed'].items() if k[0]==f),
                          losses=sum(not v and outcomes[m][k] for k,v in outcomes['viamed'].items() if k[0]==f))
               for f in results['sft']} for m in ['sft','terminal','boundary']}
    v,b,s,t=results['viamed'],results['boundary'],results['sft'],results['terminal']
    passed=(v['composite_recovery']['qualified']>max(b['composite_recovery']['qualified'],s['composite_recovery']['qualified'],t['composite_recovery']['qualified'])
            and v['clean']['qualified']>=max(b['clean']['qualified'],s['clean']['qualified'],t['clean']['qualified'])-6
            and all(v[f]['patient_macro']['no_progress_rate']<=b[f]['patient_macro']['no_progress_rate']+.02 for f in v))
    save(OUT/f'comparison-{limit:03d}.json',dict(methods=results,paired=paired,passed=passed,test_used=False))
    return passed


def run():
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        release,digest=checked_release();stop=Event()
        try:
            save(OUT/'status.json',dict(stage='REFERENCE',pid=os.getpid(),updated=time.time()))
            execute(OUT,'train.py','reference',release['requirements'],'REFERENCE',stop)
            save(OUT/'reference_receipt.json',dict(sha256=sha(OUT/'reference.json')))
            execute(OUT/'smoke','train.py','smoke',release['requirements'],'SMOKE',stop)
            smoke=json_read(OUT/'smoke/result.json')
            assert smoke['passed'] and all(peak+768<=free for peak,free in zip(smoke['peak_reserved_mib'],release['requirements']))
            for limit in [32,128]:
                def arm(method):
                    execute(OUT/method,'train.py',f'{method} {limit}',release['requirements'],'TRAINING',stop)
                    execute(OUT/method,'evaluate.py',f'{method} {limit}',release['requirements'][:1],'EVALUATING',stop)
                save(OUT/'status.json',dict(stage='MATCHED_TRAINING',limit=limit,pid=os.getpid(),updated=time.time()))
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs=[pool.submit(arm,m) for m in release['methods']]
                    for future in as_completed(jobs):
                        if future.exception():stop.set()
                        future.result()
                passed=summarize(limit)
                if not passed:break
            save(OUT/'status.json',dict(stage='DEVELOPMENT_COMPLETE',limit=limit,gate_passed=passed,test_used=False,updated=time.time()))
        except Exception as error:
            save(OUT/'status.json',dict(stage='FAILED',error=str(error),updated=time.time()))
            raise


if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
