"""Reviewed three-arm dispatcher, up to two single-GPU host-offloaded workers."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train import ROOT, HERE, OUT, save, sha


def cards():
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    return {i:dict(uuid=u,free=int(f)) for line in data.splitlines()
            for i,u,f in [[v.strip() for v in line.split(',')]] if i not in ('0','6')}


ACTIVE = {}


def main():
    control=(OUT/'controller.lock').open('a')
    try:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(73)
    release=json.loads((OUT/'release.json').read_text())
    review=json.loads((OUT/'review.json').read_text())
    assert review['approved'] and review['release_sha256']==sha(OUT/'release.json')
    smoke=json.loads((OUT/'smoke.json').read_text())
    assert smoke['passed'] and smoke['release_sha256']==sha(OUT/'release.json')
    minimum=smoke['required_free_mib']
    assert all(sha(Path(p))==h for p,h in release['source'].items())
    pending=['sft']+list(release['methods']);active=ACTIVE;done=[];failed=False;previous={}
    while pending or active:
        for method,job in list(active.items()):
            code=job['process'].poll()
            if code is None:
                if time.monotonic()-job['started']>21600:
                    job['process'].kill()
                    failed=True
                continue
            job['log'].close()
            if code==0 and job['phase']=='training':
                log=(OUT/method/'evaluation.log').open('x')
                job.update(phase='evaluation',log=log,process=subprocess.Popen(
                    [sys.executable,'-B','-u',str(HERE/'evaluate.py'),method],env=job['env'],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(job['lease'].fileno(),)))
                continue
            job['lease'].close();del active[method]
            done.append(dict(method=method,phase=job['phase'],returncode=code))
            if code:failed=True
        current=cards()
        if not failed:
            for card in sorted(current,key=lambda c:-current[c]['free']):
                if not pending or len(active)>=2:break
                if any(j['card']==card for j in active.values()):continue
                now=current[card]
                if card not in previous or previous[card]['uuid']!=now['uuid'] or min(previous[card]['free'],now['free'])<minimum:continue
                lease=(ROOT/f'2/outputs/gpu_locks/gpu_{card}.lock').open('a')
                try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lease.close();continue
                latest=cards()[card]
                if latest['uuid']!=now['uuid'] or latest['free']<minimum:lease.close();continue
                method=pending.pop(0);destination=OUT/method;destination.mkdir(mode=0o700)
                settings=dict(os.environ,CUDA_VISIBLE_DEVICES=now['uuid'],TOKENIZERS_PARALLELISM='false',
                              OMP_NUM_THREADS='8',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
                log=(destination/'train.log').open('x')
                phase='evaluation' if method=='sft' else 'training'
                entry='evaluate.py' if method=='sft' else 'train.py'
                process=subprocess.Popen([sys.executable,'-B','-u',str(HERE/entry),method],env=settings,
                      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
                active[method]=dict(process=process,card=card,lease=lease,log=log,env=settings,phase=phase,started=time.monotonic())
        previous=current
        save(OUT/'status.json',dict(stage='FAILED_DRAINING' if failed and active else 'FAILED' if failed
            else 'RUNNING' if active else 'WAITING_GPU' if pending else 'COMPLETE',controller_pid=os.getpid(),
            active={m:dict(pid=j['process'].pid,gpu=j['card'],phase=j['phase']) for m,j in active.items()},
            pending=pending,completed=done,min_free_mib=minimum,max_concurrent=2,excluded=['0','6'],updated=time.time()))
        if failed and not active:break
        if pending or active:time.sleep(15)


if __name__=='__main__':
    try:
        main()
        if json.loads((OUT/'status.json').read_text())['stage']=='FAILED':
            sys.exit(1)
    except Exception as error:
        for job in ACTIVE.values():
            if job['process'].poll() is None:
                job['process'].terminate()
        save(OUT/'dispatcher_failure.json',dict(error=repr(error),updated=time.time()))
        save(OUT/'status.json',dict(stage='DISPATCH_FAILED',error=repr(error),updated=time.time()))
        raise

