"""Frozen Boundary plus observable graph pairs, one fixed 128-opportunity run."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from fast import ROOT,HERE,OUT,PRIOR,save,sha,load_module

PARENT=ROOT/'outputs/viamed_crosscomplaint_graph_pair_pilot_v1'

def prepare():
    previous=json.loads((PARENT/'release.json').read_text())
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in previous[section].items())
    assert sha(PARENT/'schedule.json')==previous['schedule_sha256']
    OUT.mkdir(mode=0o700)
    (OUT/'schedule.json').write_bytes((PARENT/'schedule.json').read_bytes())
    dependencies=dict(previous['dependencies'],**previous['source'])
    dependencies[str(PARENT/'release.json')]=sha(PARENT/'release.json')
    receipt=PARENT/'placement_check.json'
    resource=json.loads(receipt.read_text())
    assert resource['passed'] and resource['release_sha256']==sha(PARENT/'release.json')
    dependencies[str(receipt)]=sha(receipt)
    release=dict(previous,dependencies=dependencies,source={str(p):sha(p) for p in HERE.glob('*.py')},
        strategy='exact Terminal trajectory loss + exact Boundary hinge + mean visible graph softplus pairs at correction start and sampled first closures',
        pair_scale=1.,opportunities=128,requirements=resource['requirements'],methods=['viamed'],K=0,
        credit='Terminal LOO all sampled decisions + original Boundary hinge + mean graph-selected softplus pairs; no Q continuation estimation',
        control_comparison='reuse frozen Terminal and Boundary128, report additional graph credit compute',test_used=False)
    for obsolete in ('pilot_gate','entry_decision','probe_update_states'):
        release.pop(obsolete,None)
    save(OUT/'release.json',release)
    save(OUT/'status.json',dict(stage='AWAITING_REVIEW'))
    print('PREPARED',sha(OUT/'release.json'),flush=True)

def execute(entry,args,pair,uuids,leases,stage):
    settings=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/(stage.lower()+'.log')).open('a') as log:
        worker=subprocess.Popen([sys.executable,'-B','-u',str(HERE/entry),*args],env=settings,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in leases))
        save(OUT/'status.json',dict(stage=stage,gpus=pair,pid=worker.pid,controller_pid=os.getpid(),updated=time.time()))
        code=worker.wait()
    if code:
        save(OUT/'status.json',dict(stage='FAILED',phase=stage,returncode=code,updated=time.time()))
        raise SystemExit(code)

def run():
    release=json.loads((OUT/'release.json').read_text())
    review=json.loads((OUT/'review.json').read_text())
    assert review['approved'] and review['release_sha256']==sha(OUT/'release.json')
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[section].items())
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatcher=load_module('prior_dispatch',PRIOR/'dispatch.py');dispatcher.OUT=OUT
        save(OUT/'status.json',dict(stage='WAITING_TWO_GPU',controller_pid=os.getpid(),updated=time.time()))
        pair,uuids,leases=dispatcher.reserve(release['requirements'])
        try:
            execute('fast.py',['viamed','128'],pair,uuids,leases,'TRAINING')
            execute('evaluate.py',['viamed'],pair,uuids,leases,'EVALUATING')
            execute('summarize.py',[],pair,uuids,leases,'SUMMARIZING')
        finally:
            for lease in leases:lease.close()
        save(OUT/'status.json',dict(stage='COMPLETE',updated=time.time()))

if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
