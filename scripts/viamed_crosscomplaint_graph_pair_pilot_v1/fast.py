"""ViaMed successor with graph credit when current-policy continuations all fail."""
import importlib.util
from pathlib import Path
import math
import json
import os
import time
import random
import sys

from pair_loss import add_gradient, choose_pair

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_crosscomplaint_graph_pair_pilot_v1'
sys.path.append(str(ROOT/'scripts/viamed_crosscomplaint_graph_credit_v1'))
from graph_credit import values
PRIOR = ROOT/'scripts/viamed_crosscomplaint_basic_flow_rl_fast_v1'
OLD = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


engine = load_module('dual_gpu_engine', HERE/'dual_gpu_engine.py')
base = engine.base
env, rows, sha, save = base.env, base.rows, base.sha, base.save


class GraphPolicy(engine.Policy):
    def action_values(self, case, node, history, branch, scored, remaining, seed):
        if remaining == 1:
            # A receding path at the step cap cannot complete on this rollout.
            return [float(s is not None and env.qualified(case, s)) for s in scored['successors']], 0
        statuses = []
        for label, successor in zip(scored['labels'], scored['successors']):
            statuses.append('unavailable' if label == 'unavailable' else 'graph_unreachable' if label == 'destroying'
                            else 'qualified' if env.qualified(case, successor) else 'continue')

        def continuation(index, replicate, horizon):
            return self.rollout(case, scored['successors'][index], history + [self.ids[index]], branch,
                                horizon, random.Random(seed + index * 1000003 + replicate))['outcome']

        result = base.credit.estimate(scored['probabilities'], scored['residual'], statuses, continuation, 4, remaining)
        return [x['q'] for x in result['branches']], sum(x['samples'] for x in result['branches'])

    def update(self, state, method, opportunity):
        assert method == 'viamed'
        case, node, history, branch = state
        seed = 20261091*10**12 + opportunity*10**8
        self.cache.clear()
        rollouts = [self.rollout(case, node, history, branch, 24, random.Random(seed+i)) for i in range(8)]
        selected = base.fis_sampler.select_state(rollouts, 24, random.Random(seed+17), fis_multiplier=1.)
        decision = selected['decision']
        node, history = decision['node'], decision['history']
        scored = self.score(case, node, history)
        old, samples = self.action_values(case, node, history, branch, scored, selected['remaining_horizon'], seed+50_000_000)
        repair = branch == 'assessment_correction' and not env.ready_to_finalize(case, node)
        fallback = repair and not any(old) and selected['remaining_horizon'] > 1
        coefficients = base.kernel.action_coefficients(scored['probabilities'], old, scored['labels'], selected['state_weight'], boundary=True)
        pair = None
        scale = None
        if fallback:
            graph = values(env, case, node, scored['successors'])
            pair = choose_pair(self.ids, scored['probabilities'], scored['labels'], scored['successors'], node, graph)
            scale = add_gradient(coefficients, pair, scored['probabilities'], selected['state_weight'])
        self.backward_catalog(scored, coefficients)
        return dict(successful_rollouts=sum(r['success'] for r in rollouts), continuation_samples=samples,
                    phi_policy=math.fsum(p*q for p,q in zip(scored['probabilities'],old)),
                    selected_step=selected['step'],state_weight=selected['state_weight'], pair_active=scale is not None,
                    pair_actions=[self.ids[i] for i in pair] if scale is not None else [], pair_scale=scale, at_training_start=selected['step']==0,
                    selected_phase=node.phase, selected_remaining_horizon=selected['remaining_horizon'],
                    sampled_trajectories=[dict(outcome=r['outcome'], actions=[d['action'] for d in r['decisions']],
                                               first_irreversible_step=r['first_irreversible_step']) for r in rollouts])


def run(method,limit):
    import torch
    release=json.loads((OUT/'release.json').read_text());release_hash=sha(OUT/'release.json')
    review=json.loads((OUT/'review.json').read_text())
    assert review['release_sha256']==release_hash and review['approved']
    for key in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[key].items())
    model,tokenizer,counts=engine.load(release);optimizer=engine.UpdateAdam(model);policy=GraphPolicy(model,tokenizer,counts)
    cases={c['case_id']:c for c in rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz')}
    schedule=json.loads((OUT/'schedule.json').read_text());assert sha(OUT/'schedule.json')==release['schedule_sha256']
    destination=OUT/method;destination.mkdir(exist_ok=True)
    start=0
    if (destination/'resume.pt').exists():start=optimizer.restore(destination/'resume.pt',release_hash,method)
    log_path=destination/'training.jsonl'
    if log_path.exists():
        history=log_path.read_text().splitlines()
        retained=history[:start]
        assert [json.loads(line)['opportunities_done'] for line in retained]==list(range(1,start+1))
        (destination/f'trace_before_resume_{time.time_ns()}.jsonl').write_bytes(log_path.read_bytes())
        staging=log_path.with_suffix('.staging')
        with staging.open('w') as stream:
            stream.write(''.join(line+'\n' for line in retained));stream.flush();os.fsync(stream.fileno())
        staging.replace(log_path)
    started=time.monotonic()
    with log_path.open('a') as log:
        opportunities=range(start+1,limit+1)
        assert limit in (16,128) and (start in range(0,17,16) if limit==16 else start in range(16,129,16))
        for opportunity in opportunities:
            item=schedule[opportunity-1];case=cases[item['case_id']];history=item['history']
            began=time.monotonic()
            result=policy.update((case,base.replay(case,history),history,item['branch']),method,opportunity)
            gradient_devices=sorted({str(p.device) for p in model.parameters() if p.grad is not None})
            norm=optimizer.step()
            entry=dict(method=method,opportunities_done=opportunity,gradient_norm=norm,**result,
                       seconds=time.monotonic()-started,opportunity_seconds=time.monotonic()-began,
                       peak_allocated_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)],
                       peak_reserved_mib=[torch.cuda.max_memory_reserved(i)/2**20 for i in (0,1)],
                       forward_calls=policy.calls,input_tokens=policy.input_tokens,**counts)
            log.write(json.dumps(entry)+'\n');log.flush();save(destination/'progress.json',entry)
            print(json.dumps({k:v for k,v in entry.items() if k!='sampled_trajectories'}),flush=True)
            if opportunity % 16 == 0:
                os.fsync(log.fileno())
                optimizer.snapshot(destination/'resume.pt',opportunity,release_hash,method)
                save(destination/'committed.json',dict(opportunity=opportunity,release_sha256=release_hash))
    if limit in (16,128):
        checkpoint=destination/('pilot_checkpoint' if limit==16 else 'checkpoint');model.save_pretrained(checkpoint,safe_serialization=True);tokenizer.save_pretrained(checkpoint)
        save(destination/('pilot_trained.json' if limit==16 else 'trained.json'),dict(stage='TRAINED',method=method,seed=20261091,opportunities=limit,
            release_sha256=release_hash,training_trace_sha256=sha(destination/'training.jsonl'),checkpoint=str(checkpoint),
            files={p.name:sha(p) for p in checkpoint.iterdir() if p.is_file()},test_used=False))

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
