"""Profile both execution modes and train once using a feasible measured mode."""
import fcntl
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,'/home/liuyuli/code-ty/6/scripts/viamed_single_recovery_credit_v3_balanced')
from experiment import OUT,ROOT,read,save,sha,verify
import run as frozen

EXECUTION=OUT/'execution_dual_v1'
PYTHON='/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'
LOCKS=ROOT/'2/outputs/gpu_locks'
EXCLUDED={'0','6'}
INITIAL={'single':(21248,),'dual':(19968,17664)}

class ResourceQuery:
    def __init__(self):
        self.process=None
        self.started=0.
        self.previous={}

    def cards(self):
        if self.process is None:
            self.process=subprocess.Popen(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                '--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            self.started=time.monotonic()
        if self.process.poll() is None:
            if time.monotonic()-self.started>10:
                self.process.kill()
                save(EXECUTION/'resource_query.json',dict(stage='GPU_QUERY_TIMEOUT',pid=self.process.pid,updated=time.time()))
            return None
        stdout,stderr=self.process.communicate()
        code=self.process.returncode
        self.process=None
        if code:
            save(EXECUTION/'resource_query.json',dict(stage='GPU_QUERY_FAILED',error=stderr[-1000:],updated=time.time()))
            return None
        cards={}
        for line in stdout.splitlines():
            index,uuid,free=(p.strip() for p in line.split(','))
            if index not in EXCLUDED and uuid.startswith('GPU-') and free.isdigit():
                cards[index]=(uuid,int(free))
        save(EXECUTION/'resource_query.json',dict(stage='COMPLETE',cards=cards,updated=time.time()))
        return cards

def requirements(mode,profiles):
    if mode not in profiles:
        return INITIAL[mode]
    # Reserved memory excludes the CUDA context. Keep 1GiB beyond the observed peak.
    return tuple(int((peak+1024+255)//256)*256 for peak in profiles[mode]['peak_reserved_mib'])

def launch(kind,mode,destination,cards,uuids,leases):
    manifest=read(EXECUTION/'release.json')
    assert all(sha(Path(path))==expected for path,expected in manifest['source'].items())
    assert sha(OUT/'release.json')==manifest['training_release_sha256']
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if kind in ('probe','train'):
        command=[PYTHON,'-B','-u',str(HERE/'runtime.py'),mode,kind,str(destination)]
    else:
        command=[PYTHON,'-B','-u',str(HERE/'controller.py'),'evaluate',str(destination)]
    with destination.with_suffix('.log').open('a') as log:
        process=subprocess.Popen(command,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            pass_fds=tuple(lease.fileno() for lease in leases))
        state=dict(stage={'probe':'MEASURING_MEMORY','train':'TRAINING','eval':'EVALUATING'}[kind],mode=mode,
            pid=os.getpid(),worker_pid=process.pid,gpus=list(cards),gpu_uuids=uuids,
            destination=str(destination),updated=time.time())
        save(OUT/'status.json',state)
        save(destination.with_suffix('.launch.json'),state)
        return process.wait()

def select(query,tasks,profiles):
    while True:
        current=query.cards()
        if current is not None:
            for kind,mode in tasks:
                needed=(21248,) if kind=='eval' else requirements(mode,profiles)
                for indices in permutations(sorted(current,key=lambda k:-current[k][1]),len(needed)):
                    if any(i not in query.previous or query.previous[i][0]!=current[i][0]
                           or min(query.previous[i][1],current[i][1])<n for i,n in zip(indices,needed)):
                        continue
                    leases=[]
                    try:
                        for index in indices:
                            lease=(LOCKS/f'gpu_{index}.lock').open('a')
                            leases.append(lease)
                            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        for lease in leases:
                            lease.close()
                        continue
                    time.sleep(30)
                    fresh=None
                    deadline=time.monotonic()+12
                    while fresh is None and time.monotonic()<deadline:
                        fresh=query.cards()
                        if fresh is None:
                            time.sleep(.2)
                    if fresh is not None and all(i in fresh and fresh[i][0]==current[i][0] and fresh[i][1]>=n for i,n in zip(indices,needed)):
                        return kind,mode,indices,[fresh[i][0] for i in indices],leases
                    for lease in leases:
                        lease.close()
            query.previous=current
        save(OUT/'status.json',dict(stage='WAITING_GPU_FOR_MEMORY_TEST' if any(k=='probe' for k,m in tasks) else 'WAITING_GPU',
            pid=os.getpid(),pending_tasks=[{'kind':kind,'mode':mode,'required_free_mib':
                list((21248,) if kind=='eval' else requirements(mode,profiles))} for kind,mode in tasks],
            excluded_gpus=sorted(EXCLUDED),updated=time.time()))
        time.sleep(15)

def controller():
    verify()
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (EXECUTION/'dispatch_receipt.json').exists(),'Controller already dispatched; recover explicitly'
        save(EXECUTION/'dispatch_receipt.json',dict(pid=os.getpid(),updated=time.time()))
        query=ResourceQuery()
        profiles=read(EXECUTION/'memory_profiles.json') if (EXECUTION/'memory_profiles.json').exists() else {}
        failures={'single':0,'dual':0}
        trained=False
        evaluated=False
        while True:
            tasks=[]
            if trained and not evaluated:
                tasks.append(('eval','single'))
            if not trained:
                tasks.extend(('train',mode) for mode in ('dual',) if mode in profiles)
            tasks.extend(('probe',mode) for mode in ('dual',) if mode not in profiles and failures[mode]<3)
            if not tasks:
                assert trained and evaluated,'No executable mode passed the memory probe'
                save(OUT/'status.json',dict(stage='COMPLETE',profiles=list(profiles),updated=time.time(),test_used=False))
                return
            kind,mode,cards,uuids,leases=select(query,tasks,profiles)
            if kind=='probe':
                destination=EXECUTION/f'profiles/{mode}/attempt_{failures[mode]+1:02d}'
            elif kind=='train':
                attempt=EXECUTION/'training'
                assert not attempt.exists()
                destination=attempt/'viamed'
            else:
                destination=attempt
            try:
                code=launch(kind,mode,destination,cards,uuids,leases)
            finally:
                for lease in leases:
                    lease.close()
            if code:
                log=destination.with_suffix('.log').read_text()
                if kind=='probe' and 'torch.OutOfMemoryError: CUDA out of memory' in log:
                    failures[mode]+=1
                    if failures[mode]<3:
                        INITIAL[mode]=tuple(value+1024 for value in INITIAL[mode])
                    save(EXECUTION/'profile_failures.json',failures)
                    continue
                raise RuntimeError(f'{kind} {mode} failed; see {destination.with_suffix(".log")}')
            if kind=='probe':
                profiles[mode]=read(destination/'memory_profile.json')
                save(EXECUTION/'memory_profiles.json',profiles)
            elif kind=='train':
                trained=True
                save(EXECUTION/'training_receipt.json',dict(mode=mode,attempt=str(attempt),updated=time.time()))
            else:
                frozen.summarize(attempt)
                evaluated=True
                save(EXECUTION/'evaluation_receipt.json',dict(stage='COMPLETE',comparison=str(OUT/'comparison.json'),updated=time.time()))

if __name__=='__main__':
    try:
        if len(sys.argv)>1 and sys.argv[1]=='evaluate':
            verify()
            frozen.evaluate(Path(sys.argv[2]))
        else:
            controller()
    except Exception as error:
        save(OUT/'status.json',dict(stage='FAILED',error=str(error),updated=time.time()))
        raise
