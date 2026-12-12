"""Freeze and queue existing SFT/Boundary/ViaMed evaluations; no training."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import json
import os
from pathlib import Path
import sys
from threading import Event
import time
from common import ROOT, HERE, OUT, checked, env, save, sha
from resource_queue import execute


def prepare():
    OUT.mkdir(mode=0o700, exist_ok=True)
    assert not (OUT/'review.json').exists(), 'Approved release is immutable'
    base = ROOT / 'outputs/viamed_crosscomplaint_basic_flow_rl_v1/sft/evaluation'
    parent = ROOT / 'outputs/viamed_crosscomplaint_state_transition_rl_v1'
    models, dependencies = {}, {}
    manifest = (base / 'task_manifest.json').read_bytes()
    training_release = json.loads((parent/'release.json').read_text())
    dependencies[str(parent/'release.json')] = sha(parent/'release.json')
    for method, path in [('sft', base), ('boundary', parent/'boundary/evaluation'), ('viamed', parent/'viamed/evaluation')]:
        old = json.loads((path / 'release.json').read_text())
        result = json.loads((path / 'results.json').read_text())
        assert result['stage'] == 'COMPLETE' and not result['test_used']
        assert result['release_sha256'] == sha(path/'release.json')
        assert (path/'task_manifest.json').read_bytes() == manifest
        if method == 'sft':
            assert old['checkpoint'] == str(ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_v1/shared_sft/checkpoint-0001356')
        else:
            receipt = json.loads((path.parent/'trained.json').read_text())
            assert receipt['method'] == method and receipt['seed'] == 20261091 and receipt['opportunities'] == 128
            assert receipt['release_sha256'] == sha(parent/'release.json')
            assert receipt['training_trace_sha256'] == sha(path.parent/'training.jsonl')
            assert old['training_release_sha256'] == sha(parent/'release.json')
            assert old['final_training_receipt_sha256'] == sha(path.parent/'trained.json')
            assert old['checkpoint'] == receipt['checkpoint']
            assert old['checkpoint_files'] == {str(Path(receipt['checkpoint'])/k):v for k,v in receipt['files'].items()}
            for filename in ['trained.json','training.jsonl']:
                dependencies[str(path.parent/filename)] = sha(path.parent/filename)
        assert all(sha(Path(p)) == h for p,h in old['checkpoint_files'].items())
        dependencies.update(old['source'])
        dependencies.update(old['dependencies'])
        for filename in ['release.json', 'results.json']:
            dependencies[str(path/filename)] = sha(path/filename)
        models[method] = dict(evaluation_release=old)
    (OUT/'task_manifest.json').write_bytes(manifest)
    dependencies[str(OUT/'task_manifest.json')] = sha(OUT/'task_manifest.json')
    tasks = json.loads(manifest)['tasks']
    assert len(tasks) == 1439 and len(env.CATALOG) == 22
    release = dict(models=models, source={str(p):sha(p) for p in HERE.glob('*.py')}, dependencies=dependencies,
                   action_interface='argmax full action+EOS log probability over all 22 actions; no clinical mask',
                   methods=list(models), max_policy_steps=24, max_concurrent=2, required_free_mib=21248,
                   excluded_gpus=['0','6'], seed=20261091, test_used=False, training=False)
    save(OUT/'release.json', release)
    save(OUT/'status.json', dict(stage='AWAITING_REVIEW', release_sha256=sha(OUT/'release.json')))


def summarize():
    results, outcomes = {}, {}
    for method in ('sft','boundary','viamed'):
        path=OUT/method/'evaluation'
        result=json.loads((path/'results.json').read_text())
        assert result['stage']=='COMPLETE' and not result['test_used']
        assert result['trace_sha256']==sha(path/'traces.jsonl.gz')
        assert result['release_sha256']==sha(path/'release.json')
        evaluated = json.loads((path/'release.json').read_text())
        assert evaluated['campaign_release_sha256'] == sha(OUT/'release.json')
        frozen = json.loads((OUT/'release.json').read_text())['models'][method]['evaluation_release']
        assert evaluated['checkpoint'] == frozen['checkpoint'] and evaluated['checkpoint_files'] == frozen['checkpoint_files']
        assert (path/'task_manifest.json').read_bytes()==(OUT/'task_manifest.json').read_bytes()
        results[method]=dict(by_family=result['by_family'],by_branch=result['by_branch'])
        with gzip.open(path/'traces.jsonl.gz','rt') as stream:
            data=[json.loads(line) for line in stream]
        outcomes[method]={(d['family'],d['case_id'],d['branch']):d['qualified_completion'] for d in data}
        assert len(outcomes[method])==1439
        for family,stats in result['by_family'].items():
            values=[d['qualified_completion'] for d in data if d['family']==family]
            assert len(values)==stats['tasks'] and sum(values)==stats['qualified']
    paired={}
    for method in ('sft','boundary'):
        assert outcomes[method].keys()==outcomes['viamed'].keys()
        paired[method]={}
        for family in results['sft']['by_family']:
            keys=[k for k in outcomes['sft'] if k[0]==family]
            paired[method][family]=dict(gains=sum(outcomes['viamed'][k] and not outcomes[method][k] for k in keys),
                                       losses=sum(outcomes[method][k] and not outcomes['viamed'][k] for k in keys))
    save(OUT/'comparison.json', dict(methods=results,paired=paired,test_used=False,
         release_sha256=sha(OUT/'release.json'),training=False))


def run():
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        release=checked()
        stop=Event()
        save(OUT/'status.json',dict(stage='EVALUATING_EXISTING_WEIGHTS',pid=os.getpid(),updated=time.time()))
        try:
            def arm(method):
                execute(OUT/method,'evaluate.py',method,[release['required_free_mib']],'EVALUATING',stop)
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending=[pool.submit(arm,m) for m in release['methods']]
                for future in as_completed(pending):
                    if future.exception():stop.set()
                    future.result()
            summarize()
            save(OUT/'status.json',dict(stage='COMPLETE',updated=time.time(),test_used=False))
        except Exception as error:
            save(OUT/'status.json',dict(stage='FAILED',error=str(error),updated=time.time()))
            raise


if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
