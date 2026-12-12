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
                  and min(previous[card]['free'], value['free']) >= 18432]
    candidates.sort(key=lambda card: -current[card]['free'])
    for head in candidates:
        if min(previous[head]['free'], current[head]['free']) < 22528:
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
                    and latest[head]['free'] >= 22528 and latest[other]['free'] >= 18432):
                return current, (head, other, lease, second)
            second.close()
        lease.close()
    return current, None


def freeze(root, out):
    here = Path(__file__).resolve().parent
    data = root/'processed/viamed_crosscomplaint_basic_flow_sft_v1'
    receipt = json.loads((data/'receipt.json').read_text())
    assert receipt['stage'] == 'DATASET_COMPLETE' and receipt['patient_overlap'] == 0
    assert receipt['train_rows'] == 10844 and receipt['updates'] == 1356
    assert not receipt['test_evaluated']
    assert receipt['sft_select']['patients'] == 95 and receipt['rl_dev']['patients'] == 300
    source = {p.name: sha(p) for p in here.glob('*.py')}
    old = root/'scripts/viamed_crosscomplaint_original_recipe_v1'
    dependencies = {str(p): sha(p) for p in [
        old/'env.py', old/'build.py', old/'target_loss.py', old/'launch.py',
        root/'2/scripts/sft_v2_format.py', root/'2/configs/sft_viamed_fresh_split_v1.json',
    ]}
    assert receipt['source_hashes']['environment'] == dependencies[str(old/'env.py')]
    check_names = ('train/cases.jsonl.gz', 'train/sft_train.jsonl.gz', 'valid/sft_select_cases.jsonl.gz')
    for name in check_names:
        assert sha(data/name) == receipt['outputs'][name]
    train_keys = {c['patient_key'] for c in rows(data/'train/cases.jsonl.gz')}
    select_keys = {c['patient_key'] for c in rows(data/'valid/sft_select_cases.jsonl.gz')}
    assert len(train_keys) == 956 and len(select_keys) == 95 and not train_keys & select_keys
    original = json.loads((root/'2/configs/sft_viamed_fresh_split_v1.json').read_text())
    config = dict(original['training'], checkpoint_updates=[1356], checkpoint_fractions=[1.0])
    assert config['epochs'] == 1 and config['microbatch_size'] == 4 and config['gradient_accumulation_steps'] == 2
    assert config['checkpoint_updates'] == [1356]
    shared = out/'shared_sft'
    shared.mkdir(mode=0o700)
    protocol = dict(
        base='/home/liuyuli/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c',
        initialization='official base, fresh all-parameter training', training=config,
        dataset=str(data), dataset_receipt_sha256=sha(data/'receipt.json'),
        source=source, dependencies=dependencies,
        train_rows=10844, optimizer_updates=1356,
        eligibility='same-item/unit/fluid reference-supported serial results and an independent finite visible vital observation',
        checkpoint_selection='predeclared final update 1356, one canonical-only epoch',
        execution_adaptations=['two-device layer placement', 'nonreentrant gradient checkpointing',
                              'AdamW foreach=False', 'lazy encoding', 'target-position-only equivalent causal CE',
                              'base-only diagnostic outside optimizer startup path'],
        equivariance_receipt=str(root/'reports/viamed_crosscomplaint_original_recipe_v1_sparse_equivalence.json'),
        test_accessed_by_training=False, test_model_evaluated=False, rl_started=False)
    save(shared/'protocol.json', protocol)
    save(out/'release.json', dict(source=source, dependencies=dependencies,
                                 protocol_sha256=sha(shared/'protocol.json'), created=time.time()))


def main(root):
    here = Path(__file__).resolve().parent
    out = root/'outputs/viamed_crosscomplaint_basic_flow_sft_v1'
    out.mkdir(mode=0o700)
    status = out/'status.json'
    save(status, dict(stage='CHECKING_RELEASE', updated=time.time()))
    freeze(root, out)
    previous = {}
    while True:
        previous, allocation = reserve(root, previous)
        if allocation:
            break
        save(status, dict(stage='WAITING_GPU', head_free_mib=22528, other_free_mib=18432,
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
