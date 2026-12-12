"""Freeze the reduced dataset and train a fresh shared 4B SFT on two GPUs."""

import fcntl

import json

import os

from pathlib import Path

import subprocess

import sys

import time

ROOT = Path('/home/liuyuli/code-ty/6')

sys.path.insert(0, str(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1'))

from build import save, sha, rows

from launch import cards

def reserve(root, previous):
    current = cards()
    candidates = [card for card, value in current.items() if card in previous
                  and previous[card]['uuid'] == value['uuid']
                  and min(previous[card]['free'], value['free']) >= 17920]
    candidates.sort(key=lambda card: -current[card]['free'])
    for head in candidates:
        if min(previous[head]['free'], current[head]['free']) < 21504:
            continue
        lease = (root/f'2/outputs/gpu_locks/gpu_{head}.lock').open('a')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            continue
        for other in candidates:
            if other == head:
                continue
            second = (root/f'2/outputs/gpu_locks/gpu_{other}.lock').open('a')
            try:
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                second.close()
                continue
            latest = cards()
            if (latest[head]['uuid'] == current[head]['uuid']
                    and latest[other]['uuid'] == current[other]['uuid']
                    and latest[head]['free'] >= 21504 and latest[other]['free'] >= 17920):
                return current, (head, other, lease, second)
            second.close()
        lease.close()
    return current, None

def main(root):
    here = Path(__file__).resolve().parent
    out = root/'outputs/viamed_crosscomplaint_basic_flow_sft_v1'
    assert out.is_dir()
    status = out/'status.json'
    save(status, dict(stage='CHECKING_RELEASE', updated=time.time()))
    release = json.loads((out/'release.json').read_text())
    protocol = json.loads((out/'shared_sft/protocol.json').read_text())
    assert not (out/'sft.log').exists() and not (out/'shared_sft/progress.json').exists()
    original = root/'scripts/viamed_crosscomplaint_basic_flow_sft_v1'
    assert all(sha(original/name) == digest for name, digest in release['source'].items())
    assert all(sha(Path(name)) == digest for name, digest in release['dependencies'].items())
    assert sha(out/'shared_sft/protocol.json') == release['protocol_sha256']
    save(out/'resource_override.json', dict(head_free_mib=21504, other_free_mib=17920,
         previous_head_free_mib=22528, previous_other_free_mib=18432,
         previous_measured_peak_mib=[19834.02783203125,16757.88525390625],
         runner_sha256=sha(Path(__file__)), frozen_release_sha256=sha(out/'release.json'),
         training=protocol['training'], updated=time.time()))
    previous = {}
    while True:
        previous, allocation = reserve(root, previous)
        if allocation:
            break
        save(status, dict(stage='WAITING_GPU', head_free_mib=21504, other_free_mib=17920,
                          excluded=['0', '6'], updated=time.time()))
        time.sleep(15)
    head, other, lease, second = allocation
    try:
        settings = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(previous[c]['uuid'] for c in (head, other)),
                        TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8')
        with (out/'sft.log').open('x') as log:
            worker = subprocess.Popen([sys.executable, '-B', '-u', str(here/'train.py'), str(root)],
                                      env=settings, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      pass_fds=(lease.fileno(), second.fileno()))
            while worker.poll() is None:
                progress = out/'shared_sft/progress.json'
                value = json.loads(progress.read_text()) if progress.exists() else dict(stage='SFT_STARTING')
                save(status, dict(value, pid=worker.pid, gpus=[head, other], updated=time.time()))
                time.sleep(10)
            stage = 'SFT_COMPLETE' if worker.returncode == 0 else 'SFT_FAILED'
            save(status, dict(stage=stage, pid=worker.pid, returncode=worker.returncode, gpus=[head, other], updated=time.time()))
            succeeded = worker.returncode == 0
    finally:
        lease.close()
        second.close()
    if succeeded:
        entry = here/'evaluate_basic.py'
        subprocess.run([sys.executable, '-B', str(entry), 'prepare'], check=True)
        subprocess.run([sys.executable, '-B', str(entry), 'queue'], check=True)

if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    try:
        main(root)
    except Exception as error:
        status = root/'outputs/viamed_crosscomplaint_basic_flow_sft_v1/status.json'
        if status.parent.exists():
            save(status, dict(stage='LAUNCH_FAILED', error=repr(error), updated=time.time()))
        raise

