"""Prepare and dispatch the paired probe and gated 128-opportunity successor."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fast import ROOT, HERE, OUT, PRIOR, save, sha, load_module
from pair_loss import choose_pair, add_gradient
import gzip
import math

OLD = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'


PARENT = ROOT/'outputs/viamed_crosscomplaint_graph_credit_v1'
PAIRED = ROOT/'outputs/viamed_crosscomplaint_graph_pair_rl_v1'
SFT = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_v1/sft/evaluation'


def verified(path):
    result=json.loads((path/'results.json').read_text())
    assert sha(path/'traces.jsonl.gz') == result['trace_sha256']
    return result


def prepare():
    previous = json.loads((PARENT/'release.json').read_text())
    probe = json.loads((PARENT/'probe_result.json').read_text())
    assert probe['release_sha256'] == sha(PARENT/'release.json') and not probe['passed']
    for field in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p)) == h for p,h in previous[field].items())
    failed=json.loads((PAIRED/'probe_result.json').read_text())
    assert failed['release_sha256']==sha(PAIRED/'release.json') and not failed['passed']
    composites=[r for r in failed['states'] if r['category']=='composite']
    assert len(composites)==8 and all(r['pair_update_post']['p']>max(r['before']['p'],r['graph_post']['p']) for r in composites)
    verified(SFT)
    assert sha(PARENT/'schedule.json') == previous['schedule_sha256']
    entries = json.loads((PARENT/'probe_states.json').read_text())
    assert len(entries) == len(probe['states']) == 32
    assert sum(s['fallback'] and s['category']=='composite' for s in probe['states'])==8
    # Verify the loss's two signs and magnitude for the observed rare action.
    coefficients=[0.,0.]
    weight=add_gradient(coefficients,(0,1),[1e-14,.9],1.)
    assert math.isclose(weight,1.,rel_tol=1e-12) and coefficients==[-weight,weight]
    assert choose_pair(['A04','A13'],[1e-14,.9],['preserving','destroying'],[1,2],0,[.2,0.]) == (0,1)
    OUT.mkdir(mode=0o700)
    for name in ('schedule.json','probe_states.json'):
        (OUT/name).write_bytes((PARENT/name).read_bytes())
    dependencies = dict(previous['dependencies'], **previous['source'])
    for p in (PAIRED/'probe_result.json',PAIRED/'release.json',PARENT/'release.json',PARENT/'probe_result.json',OUT/'probe_states.json', SFT/'results.json', SFT/'traces.jsonl.gz'):
        dependencies[str(p)] = sha(p)
    release = dict(previous, dependencies=dependencies, source={str(p):sha(p) for p in HERE.glob('*.py')},
                   placement='FP32 device weights 8/8GiB; 2k gradient+Adam resource check before pilot',
                   strategy='graph-ranked pair log odds when all K4 Q=0 on repair rollouts, original hinge',
                   entry_decision='user-approved fixed 16-op trial after all8 pair-direction wins; old single-update gate failure retained',
                   pair_scale=1.,probe_update_states=sum(s['fallback'] for s in probe['states']),
                   pilot_gate=dict(paired_reveal_and_review_net_gain=5,ordinary_max_drop=6),test_used=False)
    save(OUT/'release.json',release)
    save(OUT/'preflight.json',dict(passed=True,states=32,known_zero_q=release['probe_update_states'],release_sha256=sha(OUT/'release.json')))
    save(OUT/'status.json',dict(stage='PREPARED'))
    print(json.loads((OUT/'preflight.json').read_text()),flush=True)


def pilot_gate():
    pilot = OUT/'viamed/pilot_evaluation'
    current, baseline = verified(pilot), verified(SFT)

    def composite(path):
        result={}
        with gzip.open(path/'traces.jsonl.gz','rt') as stream:
            for row in map(json.loads,stream):
                if row['family']!='composite_recovery':
                    continue
                moves=[s['action'] for s in row['steps'] if s['executed']]
                revealed='A04' in moves
                reviewed=revealed and 'A06' in moves[moves.index('A04')+1:]
                result[row['case_id']]=dict(first_wait=moves[:1]==['A04'], revealed=revealed,
                    reviewed=reviewed, corrected=row['repair_selected'], completed=row['qualified_completion'])
        return result

    old, new = composite(SFT), composite(pilot)
    assert old.keys()==new.keys() and len(old)==239
    funnel={k:{'sft':sum(v[k] for v in old.values()),'pilot':sum(v[k] for v in new.values())} for k in next(iter(old.values()))}
    config=json.loads((OUT/'release.json').read_text())['pilot_gate']
    ordinary=current['by_family']['clean']['qualified']
    sft=baseline['by_family']['clean']['qualified']
    passed=(funnel['reviewed']['pilot']-funnel['reviewed']['sft'] >= config['paired_reveal_and_review_net_gain']
            and ordinary >= sft-config['ordinary_max_drop'])
    result=dict(passed=passed,funnel=funnel,ordinary={'sft':sft,'pilot':ordinary})
    save(OUT/'pilot_gate.json',result)
    return passed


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
        pair, uuids, leases = dispatcher.reserve([21248,18432])
        try:
            execute('memory.py',[],pair,uuids,leases,'PLACEMENT_CHECK')
            placement=json.loads((OUT/'placement_check.json').read_text())
            assert placement['passed'] and placement['release_sha256']==h
            current=dispatcher.cards()
            available=[current[c]['free'] for c in pair]
            if any(free<needed for free,needed in zip(available,placement['requirements'])):
                for lease in leases:lease.close()
                save(OUT/'status.json',dict(stage='WAITING_TESTED_TWO_GPU',requirements=placement['requirements'],updated=time.time()))
                pair,uuids,leases=dispatcher.reserve(placement['requirements'])
            execute('fast.py',['viamed','16'],pair,uuids,leases,'PILOT_TRAINING')
            execute('evaluate.py',['viamed','pilot'],pair,uuids,leases,'PILOT_EVALUATION')
            if not pilot_gate():
                save(OUT/'status.json',dict(stage='PILOT_GATE_FAILED',updated=time.time()))
                return
            execute('fast.py',['viamed','128'],pair,uuids,leases,'TRAINING')
            execute('evaluate.py',['viamed'],pair,uuids,leases,'EVALUATING')
        finally:
            for lease in leases:
                lease.close()
        save(OUT/'status.json',dict(stage='COMPLETE',updated=time.time()))


if __name__ == '__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
