"""Wait for the frozen full eligible dataset, acquire two permitted GPUs, start SFT."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from build import save, sha


def cards():
    text = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    result = {}
    for line in text.splitlines():
        card,uid,name,free,use = [v.strip() for v in line.split(',')]
        if card not in ('0','6') and name == 'NVIDIA A100-PCIE-40GB':
            result[card] = dict(uuid=uid,free=int(free),use=int(use))
    return result


def acquire(root, previous):
    now = cards()
    candidates = [k for k,v in now.items() if k in previous and v['uuid']==previous[k]['uuid']
                  and min(v['free'],previous[k]['free']) >= 17408]
    candidates.sort(key=lambda k:-now[k]['free'])
    if len(candidates)<2 or now[candidates[0]]['free']<18432:
        return now,None
    locks=[]
    chosen=[]
    for card in candidates:
        lock=(root/f'2/outputs/gpu_locks/gpu_{card}.lock').open('a')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        locks.append(lock)
        chosen.append(card)
        if len(chosen)==2:
            return now,(chosen,locks)
    for lock in locks:
        lock.close()
    return now,None


def main(root):
    here=Path(__file__).resolve().parent
    out=root/'outputs/viamed_crosscomplaint_original_recipe_v1'
    out.mkdir(mode=0o700)
    status=out/'status.json'
    source={p.name:sha(p) for p in here.glob('*.py')}
    save(out/'source_release.json',dict(source=source,created=time.time()))
    data=root/'processed/viamed_crosscomplaint_original_recipe_v1'
    while not (data/'receipt.json').exists():
        save(status,dict(stage='WAITING_DATA',source_release=str(out/'source_release.json'),updated=time.time()))
        time.sleep(15)
    assert source=={p.name:sha(p) for p in here.glob('*.py')}
    receipt=json.loads((data/'receipt.json').read_text())
    assert receipt['stage']=='DATA_READY' and all(receipt['patients'].values())
    assert receipt['counts'].get('train:group:chest_pain',0) < receipt['counts']['train:cases']
    assert receipt['counts'].get('sft_select:cases',0)>0 and receipt['counts'].get('rl_dev:cases',0)>0
    shared=out/'shared_sft'
    shared.mkdir(mode=0o700)
    original=json.loads((root/'2/configs/sft_viamed_fresh_split_v1.json').read_text())
    training=original['training'].copy()
    for key in ('checkpoint_updates',):
        training.pop(key)
    base='/home/liuyuli/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
    protocol=dict(base=base,initialization='fresh official base, all parameters trainable',training=training,
        task='cross-complaint serial-laboratory and independent vital evidence review',
        task_adaptation='patient-specific laboratory reference bounds; ECG obligation only for a time-linked existing acquisition',
        source_eligibility='all existing permitted ED/hospital/ICU encounters with a numeric reference-qualified same-item/unit/fluid serial pair',
        supervision='canonical, assessment correction, disposition correction, omission, reachable-prefix coverage and abnormal-only double-error suffix',
        unsupported_source_use='medication, microbiology, narrative reports without a validated numeric reference task stay outside this task',
        ecg_missing_branch='no new ECG acquisition obligation is imposed on a non-chest case with no acquired record',
        original_sft_config_sha256=sha(root/'2/configs/sft_viamed_fresh_split_v1.json'),
        original_prompt_sha256=sha(root/'2/scripts/sft_v2_format.py'),
        dataset_receipt_sha256=sha(data/'receipt.json'),source=source,
        execution_adaptations=['two-device layer placement','nonreentrant gradient checkpointing','AdamW foreach=False','lazy sample encoding',
                              'target-position-only projection with original causal CE',
                              'pretrained baseline diagnostic deferred outside optimization critical path'],
        checkpoint_selection='original seven rounded patient-macro criteria on SFT-selection patients',
        test_used=False,rl_started=False)
    save(shared/'protocol.json',protocol)
    previous={}
    while True:
        previous,allocation=acquire(root,previous)
        if allocation:
            break
        save(status,dict(stage='WAITING_GPU',min_head_free_mib=18432,min_other_free_mib=17408,excluded=['0','6'],updated=time.time()))
        time.sleep(15)
    selected,locks=allocation
    check=cards()
    assert check[selected[0]]['free']>=18432 and check[selected[1]]['free']>=17408
    settings=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(check[k]['uuid'] for k in selected),
                  PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8')
    with (out/'sft.log').open('x') as log:
        p=subprocess.Popen([sys.executable,'-B','-u',str(here/'train.py'),str(root)],env=settings,
                           stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                           pass_fds=tuple(lock.fileno() for lock in locks))
        save(status,dict(stage='SFT_STARTING',pid=p.pid,gpus=selected,updated=time.time()))
        code=p.wait()
    for lock in locks:
        lock.close()
    save(status,dict(stage='SFT_COMPLETE' if code==0 else 'SFT_FAILED',returncode=code,pid=p.pid,gpus=selected,updated=time.time()))


if __name__=='__main__':
    main(Path(sys.argv[1]))
