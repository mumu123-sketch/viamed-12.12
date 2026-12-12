"""One ViaMed arm, bounded loading recovery, followed by controller-off evaluation."""
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from experiment import ROOT,HERE,OUT,read,save,sha,verify,historical

PYTHON='/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'

def helper():
    spec=importlib.util.spec_from_file_location('shared_queue',historical.HERE/'queue_helpers.py')
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    result.OUT=OUT
    return result

def evaluate(attempt):
    sys.argv=[sys.argv[0],'viamed']
    module=historical.module('frozen_evaluation','scripts/viamed_crosscomplaint_action_policy_v1/evaluate.py')
    evaluation=attempt/'viamed/evaluation'
    evaluation.mkdir(parents=True,exist_ok=False)
    release=read(OUT/'evaluation_source_release.json')
    frozen=dict(release['models']['viamed']['evaluation_release'])
    checkpoint=attempt/'viamed/checkpoint'
    frozen.update(checkpoint=str(checkpoint),checkpoint_files={str(p):sha(p) for p in checkpoint.iterdir() if p.is_file()},
        source=release['source'],dependencies=release['dependencies'],manifest_sha256=sha(OUT/'task_manifest.json'),
        training_release_sha256=sha(OUT/'release.json'),final_training_receipt_sha256=sha(attempt/'viamed/trained.json'))
    save(evaluation/'release.json',frozen)
    shutil.copy2(OUT/'task_manifest.json',evaluation/'task_manifest.json')
    module.CAMPAIGN,module.OUT=attempt,evaluation
    module.run()

def launch(mode,attempt,cards,uuids,leases):
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (attempt/(mode+'.log')).open('a') as log:
        process=subprocess.Popen([PYTHON,'-B','-u',str(HERE/'run.py'),'worker',mode,str(attempt)],env=environment,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(x.fileno() for x in leases))
        receipt=dict(stage='TRAINING' if mode=='train' else 'EVALUATING',method='viamed',controller_pid=os.getpid(),
            worker_pid=process.pid,gpus=list(cards),gpu_uuids=uuids,attempt=str(attempt),updated=time.time())
        save(OUT/'status.json',receipt)
        save(attempt/(mode+'_launch.json'),receipt)
        return process.wait()

def summarize(attempt):
    comparison=OUT/'comparison_inputs'
    comparison.mkdir()
    save(comparison/'release.json',read(OUT/'evaluation_source_release.json'))
    baseline=ROOT/'outputs/viamed_crosscomplaint_action_policy_v1'
    for method in ('sft','boundary'):
        (comparison/method).symlink_to(baseline/method,target_is_directory=True)
    (comparison/'viamed').symlink_to(attempt/'viamed',target_is_directory=True)
    spec=importlib.util.spec_from_file_location('safety_analysis',ROOT/'scripts/viamed_single_recovery_safety_20261210/analyze.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CAMPAIGN,module.OUT=comparison,OUT/'safety'
    module.run()
    metrics=read(OUT/'safety/safety_summary.json')
    save(OUT/'comparison.json',dict(stage='COMPLETE',test_used=False,
        methods={name:value['counts'] for name,value in metrics['methods'].items()},
        reporting='ordinary300 and single900; composite historical all-zero results retained in source archive',
        scope='single-seed development comparison of modified ViaMed to fixed historical baseline weights'))

def controller():
    verify()
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        queue=helper()
        for number in range(1,4):
            attempt=OUT/f'attempt_{number:02d}'
            if attempt.exists():
                raise RuntimeError('Existing attempt requires explicit recovery: '+str(attempt))
            attempt.mkdir()
            for name in ('release.json','review.json','schedule.json','states.json','reference.json','reference_receipt.json'):
                shutil.copy2(OUT/name,attempt/name)
            code=None
            while code is None:
                with queue.reserve(queue.NEEDS_TRAIN) as (cards,uuids,leases):
                    time.sleep(30)
                    current=queue.cards()
                    if any(i not in current or current[i][0]!=u or current[i][1]<n for i,u,n in zip(cards,uuids,queue.NEEDS_TRAIN)):
                        continue
                    code=launch('train',attempt,cards,uuids,leases)
            if code==0:
                break
            log=(attempt/'train.log').read_text()
            artifacts=[attempt/'viamed'/name for name in ('training.jsonl','progress.json','resume.pt','checkpoint','trained.json')]
            loading_oom='torch.OutOfMemoryError: CUDA out of memory' in log and '_load_state_dict_into_meta_model' in log
            if not loading_oom or any(p.exists() for p in artifacts) or number==3:
                raise RuntimeError('Training failed: '+str(attempt))
            save(attempt/'failure.json',dict(stage='LOAD_OOM_REQUEUED',updated=time.time()))
        with queue.reserve(queue.NEEDS_EVAL) as (cards,uuids,leases):
            code=launch('eval',attempt,cards,uuids,leases)
        if code:
            raise RuntimeError('Evaluation failed: '+str(attempt))
        summarize(attempt)
        save(OUT/'status.json',dict(stage='COMPLETE',attempt=str(attempt),updated=time.time(),test_used=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        verify()
        attempt=Path(sys.argv[3])
        if sys.argv[2]=='train':
            from train_recovery import run
            run(attempt)
        else:
            evaluate(attempt)
    else:
        try:
            controller()
        except Exception as error:
            save(OUT/'status.json',dict(stage='FAILED',error=str(error),updated=time.time()))
            raise
