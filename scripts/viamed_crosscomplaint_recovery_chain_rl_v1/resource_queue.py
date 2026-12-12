from contextlib import contextmanager
import fcntl
import os
import subprocess
import sys
import time
from train import ROOT, HERE, save

def cards():
    query = ['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits']
    return {i: (u, int(f)) for line in subprocess.check_output(query, text=True).splitlines()
            for i, u, f in [[part.strip() for part in line.split(',')]] if i not in ('0', '6')}


@contextmanager
def reserve(requirements, stop):
    from itertools import permutations

    previous = {}
    while not stop.is_set():
        current = cards()
        ordered = sorted(current, key=lambda i: -current[i][1])
        for indices in permutations(ordered, len(requirements)):
            if any(i not in previous or previous[i][0] != current[i][0]
                   or min(previous[i][1], current[i][1]) < needed for i, needed in zip(indices, requirements)):
                continue
            leases = []
            try:
                try:
                    for index in indices:
                        lock = (ROOT / f'2/outputs/gpu_locks/gpu_{index}.lock').open('a')
                        leases.append(lock)
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                fresh = cards()
                if any(i not in fresh or fresh[i][0] != current[i][0] or fresh[i][1] < needed
                       for i, needed in zip(indices, requirements)):
                    continue
                yield indices, [fresh[i][0] for i in indices], leases
                return
            finally:
                for lease in leases:
                    lease.close()
        previous = current
        stop.wait(15)
    raise RuntimeError('GPU admission cancelled after another worker failed')


def execute(path, entry, argument, requirements, stage, stop):
    path.mkdir(exist_ok=True)
    status = path / 'worker_status.json'
    save(status, dict(stage='WAITING_' + stage, required_free_mib=requirements, updated=time.time()))
    with reserve(requirements, stop) as (indices, uuids, leases), (path / f'{stage.lower()}.log').open('a') as log:
        if stop.is_set():
            raise RuntimeError('Worker cancelled before start')
        settings = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(uuids), OMP_NUM_THREADS='8',
                        TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        worker = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / entry), *argument.split()], env=settings,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  pass_fds=tuple(lease.fileno() for lease in leases))
        save(status, dict(stage=stage, gpus=indices, pid=worker.pid, updated=time.time()))
        code = worker.wait()
    save(status, dict(stage='FAILED' if code else stage + '_COMPLETE', returncode=code, updated=time.time()))
    if code:
        raise RuntimeError(f'{path.name} {stage} exited with {code}')


