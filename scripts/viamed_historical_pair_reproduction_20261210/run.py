"""Replay the historical single-seed Boundary/ViaMed training and evaluation."""
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_historical_pair_reproduction_20261210'
PYTHON = '/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'
MANIFEST = json.loads((HERE/'source_manifest.json').read_text())
sys.dont_write_bytecode = True

def read(path):
    return json.loads(path.read_text())

def digest(path):
    path = Path(path)
    if str(path) in MANIFEST:
        path = Path(MANIFEST[str(path)]['path'])
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)

def verify():
    assert all(digest(Path(k)) == v['sha256'] for k,v in MANIFEST.items())
    r = read(OUT/'reproduction.json')
    assert digest(OUT/'release.json') == r['source_release_sha256']
    assert digest(OUT/'schedule.json') == r['schedule_sha256']
    assert digest(OUT/'task_manifest.json') == r['manifest_sha256']
    assert digest(OUT/'evaluation_source_release.json') == r['evaluation_release_sha256']
    assert read(OUT/'release.json')['opportunities'] == 128
    assert digest(OUT/'reference.json') == read(OUT/'reference_receipt.json')['sha256']
    historical = read(OUT/'historical_comparison.json')
    methods = historical.get('methods', historical.get('models', historical))
    for method, expected in r['historical_targets'].items():
        families = methods[method]['by_family']
        actual = [families[f]['qualified'] for f in ('clean','simple_recovery','composite_recovery')]
        assert actual == expected, (method, actual, expected)

def frozen_imports():
    original_spec = importlib.util.spec_from_file_location
    loaded = []
    def snapshot_spec(name, location, *args, **kwargs):
        location = str(location)
        mapped = MANIFEST.get(location, {}).get('path', location)
        spec = original_spec(name, mapped, *args, **kwargs)
        if mapped.startswith(str(HERE/'frozen')):
            original_exec = spec.loader.exec_module
            def execute(module):
                original_exec(module)
                if hasattr(module, 'sha'):
                    module.sha = digest
                loaded.append(mapped)
            spec.loader.exec_module = execute
        return spec
    class SnapshotFinder:
        def find_spec(self, fullname, path=None, target=None):
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec and spec.origin and (spec.origin in MANIFEST or spec.origin.startswith(str(HERE/'frozen'))):
                return snapshot_spec(fullname, spec.origin)
            return None
    importlib.util.spec_from_file_location = snapshot_spec
    sys.meta_path.insert(0, SnapshotFinder())
    return loaded

def module(name, original):
    path = Path(MANIFEST[str(ROOT/original)]['path'])
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def worker(mode, method, attempt):
    verify()
    loaded = frozen_imports()
    if mode == 'train':
        train = module('historical_train', 'scripts/viamed_crosscomplaint_state_transition_rl_v1/train.py')
        train.OUT = attempt
        train.run(method)
    else:
        sys.argv = [sys.argv[0], method]
        evaluate = module('historical_evaluate', 'scripts/viamed_crosscomplaint_action_policy_v1/evaluate.py')
        evaluation = attempt/method/'evaluation'
        evaluation.mkdir(parents=True, exist_ok=False)
        release = read(OUT/'evaluation_source_release.json')
        frozen = dict(release['models'][method]['evaluation_release'])
        checkpoint = attempt/method/'checkpoint'
        frozen.update(checkpoint=str(checkpoint), checkpoint_files={str(p):digest(p) for p in checkpoint.iterdir() if p.is_file()},
                      source=release['source'], dependencies=release['dependencies'],
                      manifest_sha256=digest(OUT/'task_manifest.json'), training_release_sha256=digest(OUT/'release.json'),
                      final_training_receipt_sha256=digest(attempt/method/'trained.json'))
        save(evaluation/'release.json', frozen)
        shutil.copy2(OUT/'task_manifest.json', evaluation/'task_manifest.json')
        evaluate.CAMPAIGN, evaluate.OUT = attempt, evaluation
        evaluate.run()
    save(attempt/(mode+'_loaded_sources.json'), {'loaded_sources':loaded})

def controller():
    verify()
    helper_spec = importlib.util.spec_from_file_location('queue_helpers', HERE/'queue_helpers.py')
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    helper.OUT = OUT
    active = read(OUT/'status.json') if (OUT/'status.json').exists() else {}
    if active.get('stage') == 'COMPLETE':
        return
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = {}
        for method in ('boundary',):
            for number in range(1,4):
                attempt = OUT/method/f'attempt_{number:02d}'
                if attempt.exists():
                    raise RuntimeError(f'Existing attempt requires explicit recovery: {attempt}')
                attempt.mkdir(parents=True)
                for name in ('release.json','review.json','schedule.json','states.json','reference.json','reference_receipt.json'):
                    shutil.copy2(OUT/name, attempt/name)
                code = None
                while code is None:
                    with helper.reserve(helper.NEEDS_TRAIN) as (indices, uuids, leases):
                        time.sleep(30)
                        current = helper.cards()
                        if any(i not in current or current[i][0] != u or current[i][1] < n for i,u,n in zip(indices,uuids,helper.NEEDS_TRAIN)):
                            continue
                        code = launch('train', method, attempt, indices, uuids, leases)
                if code == 0:
                    break
                log = (attempt/'train.log').read_text()
                artifacts = [attempt/method/name for name in ('progress.json','training.jsonl','resume.pt','trained.json','checkpoint')]
                loading_oom = 'torch.OutOfMemoryError: CUDA out of memory' in log and '_load_state_dict_into_meta_model' in log
                if not loading_oom or any(p.exists() for p in artifacts) or number == 3:
                    raise RuntimeError(f'{method} training failed: {attempt}')
                save(attempt/'failure.json', {'stage':'LOAD_OOM_REQUEUED','updated':time.time()})
            with helper.reserve(helper.NEEDS_EVAL) as (indices,uuids,leases):
                code = launch('eval', method, attempt, indices,uuids,leases)
            if code:
                raise RuntimeError(f'{method} evaluation failed: {attempt}')
            result = read(attempt/method/'evaluation/results.json')
            completed[method] = {'attempt':str(attempt), 'by_family':result['by_family']}
            save(OUT/'completed.json', completed)
        save(OUT/'comparison.json', {'stage':'COMPLETE','retrained':completed,
             'historical':read(OUT/'historical_comparison.json'), 'test_used':False})
        save(OUT/'status.json', {'stage':'COMPLETE','updated':time.time(),'test_used':False})

def launch(mode, method, attempt, indices, uuids, leases):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(uuids), OMP_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    state = {'stage':'TRAINING' if mode=='train' else 'EVALUATING','method':method,
        'attempt':str(attempt),'controller_pid':os.getpid(),'gpus':list(indices),'gpu_uuids':uuids,'updated':time.time()}
    with (attempt/(mode+'.log')).open('a') as log:
        child = subprocess.Popen([PYTHON,'-B','-u',str(HERE/'run.py'),'worker',mode,method,str(attempt)],
            env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            pass_fds=tuple(lease.fileno() for lease in leases))
        state['worker_pid']=child.pid
        save(OUT/'status.json',state)
        save(attempt/(mode+'_launch.json'),state)
        return child.wait()

if __name__ == '__main__':
    if sys.argv[1] == 'verify':
        verify()
        loaded = frozen_imports()
        train = module('historical_train','scripts/viamed_crosscomplaint_state_transition_rl_v1/train.py')
        train.OUT = OUT
        train.checked_release()
        sys.argv = [sys.argv[0],'boundary']
        evaluate = module('historical_evaluate','scripts/viamed_crosscomplaint_action_policy_v1/evaluate.py')
        assert len(loaded) >= 10
        save(OUT/'isolation_verification.json', {'stage':'PASS','loaded_sources':loaded,'updated':time.time()})
        print('ISOLATION_PASS',len(loaded))
    elif sys.argv[1] == 'worker':
        worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        try:
            controller()
        except Exception as error:
            save(OUT/'status.json',{'stage':'FAILED','error':str(error),'updated':time.time()})
            raise
