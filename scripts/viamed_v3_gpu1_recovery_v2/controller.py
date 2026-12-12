"""Recover one frozen ViaMed arm from its committed optimizer checkpoint."""
from pathlib import Path
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
FIXED=Path('/home/liuyuli/code-ty/6/scripts/viamed_single_recovery_credit_v3_balanced')
sys.path.insert(0,str(FIXED))
from experiment import OUT,ROOT,read,save,sha,verify
import run as frozen
PYTHON='/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'
RECOVERY=OUT/'recovery_gpu1_v2'
ATTEMPT=OUT/'execution_dual_v1/training'
LOCKS=ROOT/'2/outputs/gpu_locks'
EXCLUDED={'1','5'}

def query_one(index):
    try:
        p=subprocess.run(['nvidia-smi','-i',str(index),
            '--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=4)
        if p.returncode:
            return None
        fields=[v.strip() for v in p.stdout.strip().split(',')]
        if len(fields)!=4:
            return None
        number,uuid,free,utilization=fields
        if number in EXCLUDED or not uuid.startswith('GPU-') or not free.isdigit() or not utilization.isdigit():
            return None
        return number,(uuid,int(free))
    except subprocess.TimeoutExpired:
        return None

def cards():
    with ThreadPoolExecutor(max_workers=7) as pool:
        values=list(pool.map(query_one,[i for i in range(8) if str(i) not in EXCLUDED]))
    return dict(v for v in values if v is not None)

def reserve(needs,stage):
    previous={}
    while True:
        available=cards()
        for indices in permutations(sorted(available,key=lambda k:-available[k][1]),len(needs)):
            if any(i not in previous or previous[i][0]!=available[i][0]
                   or min(previous[i][1],available[i][1])<n for i,n in zip(indices,needs)):
                continue
            leases=[]
            try:
                for index in indices:
                    f=(LOCKS/('gpu_'+index+'.lock')).open('a')
                    leases.append(f)
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                for f in leases:
                    f.close()
                continue
            time.sleep(10)
            fresh=cards()
            if all(i in fresh and fresh[i][0]==available[i][0] and fresh[i][1]>=n for i,n in zip(indices,needs)):
                return indices,[fresh[i][0] for i in indices],leases
            for f in leases:
                f.close()
        save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),excluded_gpus=['1','5'],
             required_free_mib=list(needs),available=available,committed_update=96,updated=time.time()))
        previous=available
        time.sleep(15)

def launch(kind,needs):
    manifest=read(RECOVERY/'release.json')
    assert all(sha(Path(p))==v for p,v in manifest['source'].items())
    assert sha(OUT/'release.json')==manifest['scientific_release_sha256']
    indices,uuids,leases=reserve(needs,'WAITING_RECOVERY_GPU' if kind=='train' else 'WAITING_EVALUATION_GPU')
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    command=([PYTHON,'-B','-u',str(HERE/'runtime.py'),'dual','train',str(ATTEMPT/'viamed')]
             if kind=='train' else [PYTHON,'-B','-u',str(FIXED/'controller.py'),'evaluate',str(ATTEMPT)])
    try:
        with (RECOVERY/(kind+'.log')).open('a') as log:
            p=subprocess.Popen(command,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               pass_fds=tuple(f.fileno() for f in leases))
            state=dict(stage='RESUMING_TRAINING' if kind=='train' else 'EVALUATING',
                pid=os.getpid(),worker_pid=p.pid,gpus=list(indices),gpu_uuids=uuids,
                resume_from=96,updated=time.time())
            save(OUT/'status.json',state)
            save(RECOVERY/(kind+'_launch.json'),state)
            code=p.wait()
            if code:
                raise RuntimeError(kind+' failed with code '+str(code)+'; see '+str(RECOVERY/(kind+'.log')))
    finally:
        for f in leases:
            f.close()

def main():
    verify()
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (RECOVERY/'dispatch.json').exists()
        save(RECOVERY/'dispatch.json',dict(pid=os.getpid(),updated=time.time()))
        if not (ATTEMPT/'viamed/trained.json').exists():
            launch('train',(19968,17664))
        launch('evaluate',(21248,))
        frozen.summarize(ATTEMPT)
        save(OUT/'status.json',dict(stage='COMPLETE',updated=time.time(),test_used=False))

if __name__=='__main__':
    try:
        main()
    except Exception as e:
        save(OUT/'status.json',dict(stage='FAILED_RECOVERY',error=str(e),updated=time.time()))
        raise
