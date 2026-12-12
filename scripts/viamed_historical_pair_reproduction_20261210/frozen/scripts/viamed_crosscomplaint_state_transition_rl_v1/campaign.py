"""Freeze the matching comparison and run each worker on separately leased GPUs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import time

from train import HERE, MANIFEST, OUT, ROOT, checked_release, json_read, prepare_states, save, sha

PARENT = ROOT / 'outputs/viamed_crosscomplaint_boundary_graph_rl_v1'
SFT = ROOT / 'outputs/viamed_crosscomplaint_basic_flow_rl_v1/sft/evaluation'


def prepare():
    probe = subprocess.check_output([sys.executable, '-B', str(ROOT / 'scripts/preflight.py')], cwd=ROOT, text=True)
    report = json.loads(probe)
    assert report['snapshot_integrity_ok'] and not report['errors']
    old = json_read(PARENT / 'release.json')
    assert sha(PARENT / 'schedule.json') == old['schedule_sha256']
    OUT.mkdir(mode=0o700)
    (OUT / 'schedule.json').write_bytes((PARENT / 'schedule.json').read_bytes())
    counts = prepare_states()
    dependencies = dict(old['dependencies'], **old['source'])
    for path in (OUT / 'schedule.json', OUT / 'states.json', PARENT / 'release.json',
                 MANIFEST, SFT / 'results.json', SFT / 'traces.jsonl.gz', SFT / 'task_manifest.json'):
        dependencies[str(path)] = sha(path)
    release = {k: old[k] for k in ('checkpoint', 'checkpoint_files', 'schedule_sha256', 'seed', 'opportunities',
               'G', 'H', 'learning_rate', 'weight_decay', 'clip', 'kappa', 'boundary_lambda', 'precision', 'requirements')}
    release.update(source={str(p): sha(p) for p in HERE.glob('*.py')}, dependencies=dependencies,
                   methods=['viamed', 'boundary', 'terminal'], K=0, kl_weight=.02, pair_weight=.1,
                   stage_counts=counts, ordinary_margin_pp=2., output_error_margin_pp=2., test_used=False)
    save(OUT / 'release.json', release)
    save(OUT / 'status.json', dict(stage='AWAITING_REVIEW', release_sha256=sha(OUT / 'release.json')))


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
        worker = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / entry), argument], env=settings,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  pass_fds=tuple(lease.fileno() for lease in leases))
        save(status, dict(stage=stage, gpus=indices, pid=worker.pid, updated=time.time()))
        code = worker.wait()
    save(status, dict(stage='FAILED' if code else stage + '_COMPLETE', returncode=code, updated=time.time()))
    if code:
        raise RuntimeError(f'{path.name} {stage} exited with {code}')


def summarize(release, digest):
    paths = dict(sft=SFT)
    for method in release['methods']:
        path = OUT / method / 'evaluation'
        if (path / 'results.json').exists():
            paths[method] = path
    results, outcomes = {}, {}
    for method, path in paths.items():
        result = json_read(path / 'results.json')
        assert result['stage'] == 'COMPLETE' and not result['test_used']
        assert result['release_sha256'] == sha(path / 'release.json')
        if method != 'sft':
            evaluation_release = json_read(path / 'release.json')
            assert evaluation_release['training_release_sha256'] == digest
            assert evaluation_release['final_training_receipt_sha256'] == sha(path.parent / 'trained.json')
        assert sha(path / 'task_manifest.json') == sha(MANIFEST)
        assert sha(path / 'traces.jsonl.gz') == result['trace_sha256']
        with gzip.open(path / 'traces.jsonl.gz', 'rt') as stream:
            outcome = {(d['family'], d['case_id'], d['branch']): d['qualified_completion'] for d in map(json.loads, stream)}
        assert len(outcome) == 1439
        for family, stats in result['by_family'].items():
            qualified = [value for key, value in outcome.items() if key[0] == family]
            assert stats['tasks'] == len(qualified) and stats['qualified'] == sum(qualified)
        outcomes[method] = outcome
        results[method] = dict(by_family=result['by_family'], result_sha256=sha(path / 'results.json'))
        if method != 'sft':
            records = [json.loads(line) for line in (OUT / method / 'training.jsonl').read_text().splitlines()]
            assert [row['opportunities_done'] for row in records] == list(range(1, 129))
            results[method]['training'] = {key: sum(row[key] for row in records)
                                           for key in ('opportunity_seconds', 'forward_calls', 'input_tokens')}
    assert all(outcome.keys() == outcomes['sft'].keys() for outcome in outcomes.values())
    latest = outcomes['viamed']
    paired = {}
    for method, outcome in outcomes.items():
        if method == 'viamed':
            continue
        paired[method] = {}
        for family in results['viamed']['by_family']:
            keys = [k for k in latest if k[0] == family]
            paired[method][family] = dict(gains=sum(latest[k] and not outcome[k] for k in keys),
                                          losses=sum(outcome[k] and not latest[k] for k in keys))
    control = results['boundary']['by_family']
    candidate = results['viamed']['by_family']
    sft = results['sft']['by_family']
    ordinary = candidate['clean']['patient_macro']['qualified_completion']
    errors = ('unavailable', 'malformed')
    gate = (
        candidate['composite_recovery']['qualified'] > max(control['composite_recovery']['qualified'], sft['composite_recovery']['qualified'])
        and candidate['clean']['qualified'] > sft['clean']['qualified']
        and ordinary + release['ordinary_margin_pp'] / 100 + 1e-12 >= control['clean']['patient_macro']['qualified_completion']
        and all(candidate[f]['patient_macro'][k] <= control[f]['patient_macro'][k] + release['output_error_margin_pp'] / 100 + 1e-12
                for f in candidate for k in errors)
    )
    save(OUT / 'comparison.json', dict(release_sha256=digest, passed_development_gate=gate,
        methods=results, paired=paired, reference_forward_calls=json_read(OUT / 'reference.json')['forward_calls'],
        test_used=False))
    return gate


def run():
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release, digest = checked_release()
        requirements = release['requirements']
        stop = Event()
        try:
            save(OUT / 'status.json', dict(stage='REFERENCE', pid=os.getpid(), updated=time.time()))
            if not (OUT / 'reference_receipt.json').exists():
                execute(OUT, 'train.py', 'reference', requirements, 'REFERENCE', stop)
                save(OUT / 'reference_receipt.json', dict(sha256=sha(OUT / 'reference.json')))

            def arm(method):
                path = OUT / method
                if (path / 'evaluation/results.json').exists():
                    evaluation_release = json_read(path / 'evaluation/release.json')
                    assert evaluation_release['training_release_sha256'] == digest
                    assert evaluation_release['final_training_receipt_sha256'] == sha(path / 'trained.json')
                    return
                if not (path / 'trained.json').exists():
                    execute(path, 'train.py', method, requirements, 'TRAINING', stop)
                execute(path, 'evaluate.py', method, requirements[:1], 'EVALUATING', stop)

            save(OUT / 'status.json', dict(stage='MATCHED_COMPARISON', pid=os.getpid(), updated=time.time()))
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = [pool.submit(arm, method) for method in ('viamed', 'boundary')]
                for future in as_completed(pending):
                    if future.exception() is not None:
                        stop.set()
                        future.result()
            gate = summarize(release, digest)
            if gate:
                save(OUT / 'status.json', dict(stage='TERMINAL_COMPARISON', pid=os.getpid(), updated=time.time()))
                arm('terminal')
                summarize(release, digest)
            save(OUT / 'status.json', dict(stage='DEVELOPMENT_COMPLETE', gate_passed=gate, updated=time.time()))
        except Exception as error:
            save(OUT / 'status.json', dict(stage='FAILED', error=str(error), updated=time.time()))
            raise


if __name__ == '__main__':
    {'prepare': prepare, 'run': run}[sys.argv[1]]()
