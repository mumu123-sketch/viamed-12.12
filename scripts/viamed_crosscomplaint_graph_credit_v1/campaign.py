"""Prepare and dispatch the paired probe and gated 128-opportunity successor."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fast import ROOT, HERE, OUT, PRIOR, save, sha, load_module
from probe import assemble, verify_states

OLD = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'


def prepare():
    old = json.loads((OLD/'release.json').read_text())
    for field in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p)) == h for p,h in old[field].items())
    assert sha(OLD/'schedule.json') == old['schedule_sha256']
    assert all((OLD/arm/'evaluation/results.json').exists() for arm in ('terminal','boundary'))
    entries = assemble()
    checks = verify_states(entries)
    OUT.mkdir(mode=0o700)
    (OUT/'schedule.json').write_bytes((OLD/'schedule.json').read_bytes())
    save(OUT/'probe_states.json',entries)
    dependencies = dict(old['dependencies'], **old['source'])
    sft = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_v1/sft/evaluation/results.json'
    for p in (OLD/'release.json',OUT/'probe_states.json',sft,*(OLD/arm/'evaluation/results.json' for arm in ('terminal','boundary'))):
        dependencies[str(p)] = sha(p)
    release = dict(old, dependencies=dependencies, source={str(p):sha(p) for p in HERE.glob('*.py')},
                   methods=['viamed'], graph_credit='discounted observable obligation progress when all K4 Q=0 on repair rollouts',
                   graph_discount=.9, probe_size=32, test_used=False)
    save(OUT/'release.json',release)
    save(OUT/'preflight.json',dict(passed=True,groups=checks,release_sha256=sha(OUT/'release.json')))
    save(OUT/'status.json',dict(stage='PREPARED'))
    print(checks,sha(OUT/'release.json'),flush=True)


def execute(entry, args, pair, uuids, leases, stage):
    settings = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(uuids),OMP_NUM_THREADS='8',
                    TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/f'{stage.lower()}.log').open('a') as log:
        worker = subprocess.Popen([sys.executable,'-B','-u',str(HERE/entry),*args],env=settings,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in leases))
        save(OUT/'status.json',dict(stage=stage,gpus=pair,pid=worker.pid,controller_pid=os.getpid(),updated=time.time()))
        code = worker.wait()
    if code:
        save(OUT/'status.json',dict(stage='FAILED',phase=stage,returncode=code,updated=time.time()))
        raise SystemExit(code)


def run():
    h = sha(OUT/'release.json')
    review = json.loads((OUT/'review.json').read_text())
    assert review['release_sha256']==h and review['approved']
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Load the proven allocator against its own module globals, then use the new output.
        dispatcher = load_module('prior_dispatch', PRIOR/'dispatch.py')
        dispatcher.OUT = OUT
        save(OUT/'status.json',dict(stage='WAITING_TWO_GPU',controller_pid=os.getpid(),updated=time.time()))
        pair, uuids, leases = dispatcher.reserve([21248,20224])
        try:
            execute('probe.py',[],pair,uuids,leases,'PAIRED_PROBE')
            probe = json.loads((OUT/'probe_result.json').read_text())
            assert probe['release_sha256']==h
            if not probe['passed']:
                save(OUT/'status.json',dict(stage='PROBE_GATE_FAILED',composite_wins=probe['composite_wins'],updated=time.time()))
                return
            execute('fast.py',['viamed'],pair,uuids,leases,'TRAINING')
            execute('evaluate.py',['viamed'],pair,uuids,leases,'EVALUATING')
        finally:
            for lease in leases:
                lease.close()
        save(OUT/'status.json',dict(stage='COMPLETE',updated=time.time()))


if __name__ == '__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
