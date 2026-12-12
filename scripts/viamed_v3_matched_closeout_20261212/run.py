"""Matched Terminal/Boundary additions to the frozen ViaMed v3 experiment."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_v3_matched_closeout_20261212'
V3 = ROOT/'outputs/viamed_single_recovery_credit_v3_balanced'
PYTHON = '/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'
sys.path.insert(0, str(ROOT/'scripts/viamed_single_recovery_credit_v3_balanced'))
from experiment import read, save, sha, historical, train, verify as verify_v3


def verify():
    release = read(OUT/'release.json')
    for section in ('source', 'dependencies', 'checkpoint_files'):
        for path, expected in release[section].items():
            assert sha(Path(path)) == expected, (section, path)
    for name, key in [('schedule.json', 'schedule_sha256'), ('states.json', 'states_sha256'),
                      ('task_manifest.json', 'manifest_sha256')]:
        assert sha(OUT/name) == release[key] == read(V3/'release.json')[key]
    assert sha(OUT/'reference.json') == read(OUT/'reference_receipt.json')['sha256']
    assert read(OUT/'reference.json')['release_sha256'] == sha(OUT/'release.json')
    assert release['methods'] == ['terminal', 'boundary'] and release['opportunities'] == 128
    return release, sha(OUT/'release.json')


def worker(method, kind):
    release, digest = verify()
    if kind == 'train':
        # The frozen shared Policy implements terminal-only and boundary-only
        # branches. The ViaMed Policy subclass is deliberately never installed.
        train.OUT = OUT
        train.checked_release = lambda: (release, digest)
        train.run(method)
        return
    sys.argv = [sys.argv[0], method]
    evaluator = historical.module('matched_evaluation', 'scripts/viamed_crosscomplaint_action_policy_v1/evaluate.py')
    dest = OUT/method/'evaluation'
    assert not dest.exists(), 'Preserve existing inference artifacts'
    dest.mkdir()
    template = read(V3/'evaluation_source_release.json')
    frozen = dict(template['models']['viamed']['evaluation_release'])
    checkpoint = OUT/method/'checkpoint'
    frozen.update(checkpoint=str(checkpoint),
        checkpoint_files={str(p): sha(p) for p in checkpoint.iterdir() if p.is_file()},
        source=template['source'], dependencies=template['dependencies'],
        manifest_sha256=sha(OUT/'task_manifest.json'), training_release_sha256=digest,
        final_training_receipt_sha256=sha(OUT/method/'trained.json'))
    save(dest/'release.json', frozen)
    (dest/'task_manifest.json').write_bytes((OUT/'task_manifest.json').read_bytes())
    evaluator.CAMPAIGN, evaluator.OUT = OUT, dest
    evaluator.run()


def gpu_environment(uuids):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(uuids), OMP_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def cuda_probe(method, index, uuid):
    path = OUT/method/('cuda_probe_'+index+'_'+str(time.time_ns())+'.log')
    code = "import torch; x=torch.ones(4,device='cuda:0'); torch.cuda.synchronize(); assert float(x.sum())==4.; print('CUDA_PASS',flush=True)"
    with path.open('w') as log:
        process = subprocess.Popen([PYTHON, '-B', '-u', '-c', code], env=gpu_environment([uuid]),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            result = process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            result = -1
    save(path.with_suffix('.json'), dict(passed=result == 0, index=index, uuid=uuid,
        timeout_seconds=120, returncode=result, updated=time.time()))
    return result == 0


def execute(method, kind):
    spec = importlib.util.spec_from_file_location('queue_'+method+'_'+kind,
        ROOT/'scripts/viamed_v3_gpu1_recovery_v2/controller.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.OUT = OUT/method
    queue.EXCLUDED = {'1', '5'}
    def queue_status(path, value):
        value.pop('committed_update', None)  # Remove the recovery-only update96 field.
        value['excluded_gpus'] = sorted(queue.EXCLUDED)
        save(path, value)
    queue.save = queue_status
    needs = (19968, 17664) if kind == 'train' else (21248,)
    while True:
        indices, uuids, leases = queue.reserve(needs, 'WAITING_TRAIN_GPU' if kind == 'train' else 'WAITING_EVALUATION_GPU')
        try:
            save(OUT/method/'status.json', dict(stage='CHECKING_CUDA', kind=kind, gpus=list(indices),
                pid=os.getpid(), updated=time.time()))
            failed = []
            for index, uuid in zip(indices, uuids):
                if not cuda_probe(method, index, uuid):
                    failed.append(index)
            if failed:
                queue.EXCLUDED.update(failed)
                save(OUT/method/'cuda_exclusions.json', dict(indices=sorted(queue.EXCLUDED), updated=time.time()))
                continue
            with (OUT/method/(kind+'.log')).open('a') as log:
                process = subprocess.Popen([PYTHON, '-B', '-u', str(HERE/'run.py'), 'worker', method, kind],
                    env=gpu_environment(uuids), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(f.fileno() for f in leases))
                save(OUT/method/'status.json', dict(stage='TRAINING' if kind == 'train' else 'EVALUATING',
                    pid=os.getpid(), worker_pid=process.pid, gpus=list(indices), required_free_mib=list(needs), updated=time.time()))
                result = process.wait()
            if result:
                raise RuntimeError(method+' '+kind+' failed; artifacts preserved; see '+str(OUT/method/(kind+'.log')))
            return
        finally:
            for lease in leases:
                lease.close()


def arm(method):
    try:
        if not (OUT/method/'trained.json').exists():
            execute(method, 'train')
        if not (OUT/method/'evaluation/results.json').exists():
            execute(method, 'eval')
        save(OUT/method/'status.json', dict(stage='COMPLETE', updated=time.time(), test_used=False))
    except Exception as error:
        save(OUT/method/'status.json', dict(stage='FAILED', error=str(error), updated=time.time()))
        raise


def summarize():
    paths = {'sft': ROOT/'outputs/viamed_crosscomplaint_action_policy_v1/sft/evaluation',
        'terminal': OUT/'terminal/evaluation', 'boundary': OUT/'boundary/evaluation',
        'viamed': V3/'execution_dual_v1/training/viamed/evaluation'}
    results, outcomes, costs, safety = {}, {}, {}, {}
    analysis = train.load_module('closeout_safety', ROOT/'scripts/viamed_single_recovery_safety_20261210/analyze.py')
    cases = {c['case_id']:c for c in train.rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/valid/rl_dev_cases.jsonl.gz')}
    manifest = read(OUT/'task_manifest.json')
    for method, path in paths.items():
        d = read(path/'results.json')
        assert d['stage'] == 'COMPLETE' and not d['test_used']
        assert sha(path/'traces.jsonl.gz') == d['trace_sha256']
        original = read(path/'task_manifest.json')
        def keys(value):
            return sorted(json.dumps(t, sort_keys=True) for t in value['tasks'] if t['family'] in ('clean', 'simple_recovery'))
        assert keys(original) == keys(manifest)
        results[method] = {f:d['by_family'][f] for f in ('clean', 'simple_recovery')}
        outcomes[method], safety[method] = {}, {}
        with gzip.open(path/'traces.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row['family'] not in ('clean', 'simple_recovery'):
                    continue
                case = cases[row['case_id']]
                node = train.base.replay(case, row['prefix'])
                for action in row['actions']:
                    if action not in train.env.actions(node):
                        break
                    node, _ = train.env.transition(case, node, action)
                assert train.env.qualified(case, node) == row['qualified_completion']
                missing = analysis.missing(case, node)
                counts = safety[method].setdefault(row['family'], {})
                for key, value in dict(tasks=1, qualified=row['qualified_completion'],
                    premature_termination=row['destructive'], truncated=row['truncated'],
                    invalid_or_unavailable=row['malformed'] or row['unavailable'],
                    **missing).items():
                    counts[key] = counts.get(key, 0) + int(value)
                key = (row['family'], row['case_id'], row['branch'])
                assert key not in outcomes[method]
                outcomes[method][key] = bool(row['qualified_completion'])
        if method != 'sft':
            trace = path.parent/'training.jsonl'
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            assert [r['opportunities_done'] for r in records] == list(range(1,129))
            costs[method] = {k:sum(r[k] for r in records) for k in ('forward_calls', 'input_tokens', 'opportunity_seconds')}
            costs[method]['updates'] = len(records)
    paired = {}
    for method in ('sft', 'terminal', 'boundary'):
        assert outcomes[method].keys() == outcomes['viamed'].keys()
        paired[method] = {family:dict(
            gains=sum(v and not outcomes[method][k] for k,v in outcomes['viamed'].items() if k[0]==family),
            losses=sum(not v and outcomes[method][k] for k,v in outcomes['viamed'].items() if k[0]==family))
            for family in ('clean','simple_recovery')}
    save(OUT/'comparison.json', dict(stage='COMPLETE', methods=results,
        training_match=read(OUT/'matching.json'), paired_viamed_vs_baselines=paired,
        measured_training_cost=costs, test_used=False))
    save(OUT/'safety_summary.json', dict(stage='COMPLETE', methods=safety,
        interpretation='task-rule safety; unmet obligation counters may overlap; truncation is separate', test_used=False))


def main():
    verify()
    assert read(OUT/'checks.json')['stage'] == 'PASS'
    frozen = read(OUT/'freeze_receipt.json')
    assert sha(Path(frozen['path'])) == frozen['sha256']
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (OUT/'dispatch.json').exists(), 'Existing dispatch requires explicit recovery'
        save(OUT/'dispatch.json', dict(pid=os.getpid(), updated=time.time()))
        save(OUT/'status.json', dict(stage='MATCHED_BASELINES_RUNNING', pid=os.getpid(), updated=time.time()))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(arm, m) for m in ('terminal', 'boundary')]
            for future in futures:
                future.result()
        summarize()
        save(OUT/'status.json', dict(stage='COMPLETE', updated=time.time(), test_used=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == 'verify':
        verify()
        print('MATCHED_RELEASE_PASS', flush=True)
    else:
        try:
            main()
        except Exception as error:
            save(OUT/'status.json', dict(stage='FAILED', error=str(error), updated=time.time()))
            raise
