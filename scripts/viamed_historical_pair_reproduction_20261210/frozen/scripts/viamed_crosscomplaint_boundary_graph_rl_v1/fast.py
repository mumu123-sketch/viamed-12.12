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
OUT = ROOT/'outputs/viamed_crosscomplaint_boundary_graph_rl_v1'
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
    def update(self, state, method, opportunity):
        assert method == 'viamed'
        case, node, history, branch = state
        seed = 20261091*10**12 + opportunity*10**8
        self.cache.clear()
        rollouts = [self.rollout(case,node,history,branch,24,random.Random(seed+i)) for i in range(8)]
        # Exact Boundary sampler and losses, with independent RNG as in the baseline.
        selected = base.kernel.select_state(rollouts,24,random.Random(seed+17))
        decision = selected['decision']
        scored = self.score(case,decision['node'],decision['history'])
        for rollout, advantage in zip(rollouts,base.kernel.outcome_advantages(rollouts)):
            if not advantage:
                continue
            for d in rollout['decisions']:
                if d['action']=='__RESIDUAL_OUTPUT__':
                    current=self.score(case,d['node'],d['history'])
                    assert math.isclose(math.log(current['residual']),d['old_log_probability'],rel_tol=1e-6,abs_tol=1e-8)
                    self.backward_catalog(current,[advantage*p/(8*current['residual']) for p in current['probabilities']])
                else:
                    self.backward_action(d['prompt'],d['action'],-advantage/8,d['old_log_probability'])
        coefficients=base.kernel.action_coefficients(scored['probabilities'],[0.]*22,scored['labels'],selected['state_weight'],boundary=True)
        self.backward_catalog(scored,coefficients)

        candidates=[]
        if branch=='assessment_correction':
            candidates.append(dict(node=node,history=list(history),role='start'))
            # First closure within each sampled trajectory; repeated prefixes share one loss.
            for rollout in rollouts:
                first=rollout['first_irreversible_step']
                if first is not None:
                    d=rollout['decisions'][first-1]
                    assert d['label']=='destroying'
                    candidates.append(dict(node=d['node'],history=d['history'],role='first_closure'))
        unique={}
        for d in candidates:
            key=tuple(d['history'])
            unique.setdefault(key,d)
        pairs=[]
        for d in unique.values():
            if d['node'].terminal or env.ready_to_finalize(case,d['node']):
                continue
            current=self.score(case,d['node'],d['history'])
            graph=values(env,case,d['node'],current['successors'])
            pair=choose_pair(self.ids,current['probabilities'],current['labels'],current['successors'],d['node'],graph)
            if pair is not None:
                pairs.append((d,current,pair))
        details=[]
        for d,current,pair in pairs:
            coefficients=[0.]*len(self.ids)
            scale=add_gradient(coefficients,pair,current['probabilities'],1./len(pairs))
            self.backward_catalog(current,coefficients)
            details.append(dict(role=d['role'],prefix_length=len(d['history']),actions=[self.ids[i] for i in pair],scale=scale))
        return dict(successful_rollouts=sum(r['success'] for r in rollouts),continuation_samples=0,
                    selected_step=selected['step'],state_weight=selected['state_weight'],
                    pair_state_count=len(pairs),pair_states=details,
                    sampled_trajectories=[dict(outcome=r['outcome'],actions=[d['action'] for d in r['decisions']],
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
        assert limit==128 and start in range(0,129,16)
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
