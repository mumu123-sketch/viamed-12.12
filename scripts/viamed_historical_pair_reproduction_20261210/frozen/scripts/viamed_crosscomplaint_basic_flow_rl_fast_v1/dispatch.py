"""Serial matched arms on two leased devices; isolated probe uses spare cards."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from fast import ROOT,HERE,OUT,OLD,save,sha


def cards():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    return {i:dict(uuid=u,free=int(f)) for line in text.splitlines() for i,u,f in [[v.strip() for v in line.split(',')]] if i not in ('0','6')}


def prepare():
    OUT.mkdir(mode=0o700)
    release=json.loads((OLD/'release.json').read_text())
    release['dependencies'].update(release['source'])
    release['dependencies'][str(OLD/'release.json')]=sha(OLD/'release.json')
    release['source']={str(p):sha(p) for p in HERE.glob('*.py')}
    release['execution']='two-GPU FP32 parameters and accumulated gradients, CPU AdamW only once per opportunity, decoder checkpointing'
    release['checkpoint_interval']=16
    save(OUT/'release.json',release)
    (OUT/'schedule.json').write_bytes((OLD/'schedule.json').read_bytes())
    with (OLD/'terminal/training.jsonl').open() as f:reference=[json.loads(next(f)) for _ in range(5)]
    assert [r['opportunities_done'] for r in reference]==[1,2,3,4,5]
    assert all(r['gradient_norm']==0 and r['successful_rollouts'] in (0,8) for r in reference[:4])
    save(OUT/'reference_firstfive.json',reference)
    release['dependencies'][str(OUT/'reference_firstfive.json')]=sha(OUT/'reference_firstfive.json')
    save(OUT/'release.json',release)
    save(OUT/'status.json',dict(stage='AWAITING_REVIEW'))
    print('PREPARED',sha(OUT/'release.json'),flush=True)


def reserve(requirements):
    previous={}
    while True:
        current=cards()
        candidates=sorted(current,key=lambda c:-current[c]['free'])
        for head in candidates:
            for other in candidates:
                if head==other:continue
                pair=[head,other]
                if any(c not in previous or previous[c]['uuid']!=current[c]['uuid'] or min(previous[c]['free'],current[c]['free'])<minimum for c,minimum in zip(pair,requirements)):continue
                leases=[];keep=False
                try:
                    for card in pair:
                        lease=(ROOT/f'2/outputs/gpu_locks/gpu_{card}.lock').open('a')
                        leases.append(lease);fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    fresh=cards()
                    if any(fresh[c]['uuid']!=current[c]['uuid'] or fresh[c]['free']<m for c,m in zip(pair,requirements)):continue
                    keep=True
                    return pair,[fresh[c]['uuid'] for c in pair],leases
                except BlockingIOError:pass
                finally:
                    # Retain handles only on the successful return.
                    if not keep:
                        for lease in leases:lease.close()
        previous=current
        save(OUT/'admission.json',dict(stage='WAITING_TWO_GPU',requirements=requirements,excluded=['0','6'],updated=time.time()))
        time.sleep(15)


def execute(method,pair,uids,leases,smoke=False,evaluate=False):
    destination=OUT/('smoke' if smoke else method);destination.mkdir(exist_ok=True)
    settings=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uids),OMP_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    args=[sys.executable,'-B','-u',str(HERE/('evaluate.py' if evaluate else 'fast.py')),method]
    if smoke:args.append('smoke')
    with (destination/('evaluation.log' if evaluate else 'run.log')).open('a') as log:
        worker=subprocess.Popen(args,env=settings,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in leases))
        while worker.poll() is None:
            save(OUT/'status.json',dict(stage='SMOKE' if smoke else 'EVALUATING' if evaluate else 'TRAINING',method=method,pid=worker.pid,gpus=pair,pending=[] if smoke else ['terminal','boundary','viamed'][['terminal','boundary','viamed'].index(method)+1:],updated=time.time()))
            time.sleep(10)
        return worker.returncode


def main(smoke=False):
    controller=(OUT/'controller.lock').open('a')
    try:fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(73)
    review=json.loads((OUT/'review.json').read_text());assert review['release_sha256']==sha(OUT/'release.json')
    assert review['smoke_approved' if smoke else 'approved']
    smoke_receipt=json.loads((OUT/'smoke/result.json').read_text()) if not smoke else None
    if smoke_receipt:assert smoke_receipt['passed'] and smoke_receipt['release_sha256']==sha(OUT/'release.json')
    for method in (['terminal'] if smoke else ['terminal','boundary','viamed']):
        if not smoke and (OUT/method/'evaluation/results.json').exists():continue
        requirements=[21504,20480] if smoke else smoke_receipt['required_free_mib']
        pair,uids,leases=reserve(requirements)
        try:
            trained=OUT/method/'trained.json'
            if not smoke and trained.exists():
                trained_receipt=json.loads(trained.read_text())
                assert trained_receipt['release_sha256']==sha(OUT/'release.json') and trained_receipt['opportunities']==128
                assert all(sha(Path(trained_receipt['checkpoint'])/name)==h for name,h in trained_receipt['files'].items())
                code=0
            else:
                code=execute(method,pair,uids,leases,smoke=smoke)
            if code:save(OUT/'status.json',dict(stage='FAILED',method=method,returncode=code));sys.exit(code)
            if not smoke:
                code=execute(method,pair,uids,leases,evaluate=True)
                if code:save(OUT/'status.json',dict(stage='EVALUATION_FAILED',method=method,returncode=code));sys.exit(code)
        finally:
            for lease in leases:lease.close()
    save(OUT/'status.json',dict(stage='SMOKE_COMPLETE' if smoke else 'COMPLETE'))


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:main(smoke=sys.argv[1]=='smoke')
