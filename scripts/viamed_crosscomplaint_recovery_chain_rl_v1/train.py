"""Shared Terminal/Boundary updates, fixed reference KL, and optional graph pairs."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from credit import histories, pairs, normalize, raw_coefficients, kl_coefficients
from graph_credit import pair_coefficients
import math
import random
from collections import defaultdict


ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/viamed_crosscomplaint_recovery_chain_rl_v1'
DATA = ROOT / 'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz'
MANIFEST = ROOT / 'outputs/viamed_crosscomplaint_basic_flow_sft_eval_v1/task_manifest.json'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


engine = load_module('shared_engine', ROOT / 'scripts/viamed_crosscomplaint_boundary_graph_rl_v1/dual_gpu_engine.py')
values = load_module('observable_debt', ROOT / 'scripts/viamed_crosscomplaint_graph_credit_v1/graph_credit.py').values
base, env, rows, sha, save = engine.base, engine.env, engine.rows, engine.sha, engine.save


def json_read(path):
    return json.loads(path.read_text())


def checked_release():
    release = json_read(OUT / 'release.json')
    digest = sha(OUT / 'release.json')
    review = json_read(OUT / 'review.json')
    assert review['approved'] and review['release_sha256'] == digest
    for section in ('source', 'dependencies', 'checkpoint_files'):
        assert all(sha(Path(p)) == h for p, h in release[section].items())
    return release, digest


def cases_and_schedule():
    cases = {case['case_id']: case for case in rows(DATA)}
    return cases, json_read(OUT / 'schedule.json')


class Policy(engine.Policy):
    def score(self, case, node, history):
        raw = super().score(case, node, history)
        return dict(raw, raw_probabilities=raw['probabilities'], probabilities=normalize(raw['probabilities']), residual=0.)

    def backward_catalog(self, score, coefficients):
        raw = raw_coefficients(score['probabilities'], coefficients)
        for action, coefficient, probability in zip(self.ids, raw, score['raw_probabilities']):
            if abs(coefficient) > 1e-14:
                super().backward_action(score['prompt'], action, coefficient, math.log(probability))

    def update_with_credit(self, case, item, states, reference, method, opportunity, release):
        self.cache.clear()
        history = item['history']
        node = base.replay(case, history)
        seed = release['seed']*10**12 + opportunity*10**8
        rollouts = [self.rollout(case,node,history,item['branch'],24,random.Random(seed+i)) for i in range(8)]
        selected = base.kernel.select_state(rollouts,24,random.Random(seed+17))
        pending = {}
        def add(score, coefficients):
            key = score['prompt']
            if key not in pending: pending[key] = [score, [0.]*22]
            for i,c in enumerate(coefficients): pending[key][1][i] += c
        for rollout, advantage in zip(rollouts,base.kernel.outcome_advantages(rollouts)):
            if not advantage: continue
            for decision in rollout['decisions']:
                score = self.score(case,decision['node'],decision['history'])
                c=[0.]*22
                c[self.ids.index(decision['action'])] = -advantage/8
                add(score,c)
        if method != 'terminal':
            d=selected['decision'];score=self.score(case,d['node'],d['history'])
            add(score,base.kernel.action_coefficients(score['probabilities'],[0.]*22,score['labels'],selected['state_weight'],boundary=True))
        kl = 0.
        anchor_index=(opportunity-1)%len(states)
        for prefix, ref in [(states[anchor_index],reference)]:
            score=self.score(case,base.replay(case,prefix),prefix)
            add(score,kl_coefficients(score['probabilities'],ref,release['kl_weight']))
            kl += math.fsum(q*math.log(q/p) for q,p in zip(ref,score['probabilities']))
        candidates = {tuple(prefix):prefix for prefix in states} if method=='viamed' and item['branch']=='assessment_correction' else {}
        # One actual bad-action predecessor supplements all static witness states.
        if candidates:
            for rollout in rollouts:
                for decision in rollout['decisions']:
                    before=decision['node'];action=decision['action']
                    if decision['label'] in ('unavailable','destroying') or (action in env.actions(before) and env.transition(case,before,action)[0]==before):
                        candidates.setdefault(tuple(decision['history']),decision['history'])
                        break
                else: continue
                break
        active=[]
        for prefix in candidates.values():
            before=base.replay(case,prefix);score=self.score(case,before,prefix)
            found=pairs(env,case,before,score,values(env,case,before,score['successors']))
            if found: active.append((score,found))
        for score,found in active:
            add(score,pair_coefficients(score['probabilities'],found,release['pair_weight']/len(active)))
        for score,coefficients in pending.values(): self.backward_catalog(score,coefficients)
        return dict(successful_rollouts=sum(r['success'] for r in rollouts),kl=kl,pair_states=len(active),
                    learned_states=len(pending),selected_step=selected['step'],continuation_samples=0,
                    sampled_trajectories=[dict(outcome=r['outcome'],actions=[d['action'] for d in r['decisions']],
                    first_irreversible_step=r['first_irreversible_step']) for r in rollouts])


def reference():
    release, digest = checked_release()
    cases, schedule = cases_and_schedule()
    states = json_read(OUT / 'states.json')
    model, tokenizer, counts = engine.load(release)
    policy = Policy(model, tokenizer, counts)
    targets = [tuple(tokenizer(a + tokenizer.eos_token, add_special_tokens=False)['input_ids']) for a in policy.ids]
    assert all(target and target[-1] == tokenizer.eos_token_id for target in targets)
    assert all(a[:len(b)] != b for i, a in enumerate(targets) for j, b in enumerate(targets) if i != j)
    distributions = []
    for item, state in zip(schedule, states):
        case = cases[item['case_id']]
        policy.cache.clear()
        prefix=state[len(distributions)%len(state)]
        distributions.append(policy.score(case,base.replay(case,prefix),prefix)['probabilities'])
    save(OUT / 'reference.json', dict(release_sha256=digest, distributions=distributions, forward_calls=policy.calls))


def run(method, limit, smoke=False):
    import torch
    release, digest = checked_release()
    assert method in release['methods']
    reference = json_read(OUT / 'reference.json')
    assert reference['release_sha256'] == digest
    assert sha(OUT / 'reference.json') == json_read(OUT / 'reference_receipt.json')['sha256']
    cases, schedule = cases_and_schedule()
    states = json_read(OUT / 'states.json')
    assert len(states) == len(schedule) == len(reference['distributions']) == 128
    model, tokenizer, counts = engine.load(release)
    optimizer = engine.UpdateAdam(model)
    policy = Policy(model, tokenizer, counts)
    dest = OUT / ('smoke' if smoke else method)
    dest.mkdir(exist_ok=True)
    trace = dest / 'training.jsonl'
    start = optimizer.restore(dest / 'resume.pt', digest, method) if (dest / 'resume.pt').exists() else 0
    if trace.exists():
        lines = trace.read_text().splitlines()
        assert [json.loads(line)['opportunities_done'] for line in lines[:start]] == list(range(1, start + 1))
        if len(lines) > start:
            (dest / f'trace_before_resume_{time.time_ns()}.jsonl').write_bytes(trace.read_bytes())
            save_prefix = trace.with_suffix('.staging')
            with save_prefix.open('w') as stream:
                stream.writelines(line + '\n' for line in lines[:start])
                stream.flush()
                os.fsync(stream.fileno())
            save_prefix.replace(trace)
    elif start:
        raise ValueError('Missing committed training trace')
    with trace.open('a') as log:
        for i in range(start, limit):
            began = time.monotonic()
            item = schedule[i]
            calls, tokens = policy.calls, policy.input_tokens
            result = policy.update_with_credit(cases[item['case_id']], item, states[i],
                                               reference['distributions'][i], method, i + 1, release)
            norm = optimizer.step()
            entry = dict(method=method, opportunities_done=i + 1, gradient_norm=norm, **result,
                         opportunity_seconds=time.monotonic() - began, forward_calls=policy.calls - calls,
                         input_tokens=policy.input_tokens - tokens,
                         peak_reserved_mib=[torch.cuda.max_memory_reserved(j) / 2**20 for j in (0, 1)])
            log.write(json.dumps(entry) + '\n')
            log.flush()
            save(dest / 'progress.json', {k: v for k, v in entry.items() if k != 'sampled_trajectories'})
            if (i + 1) % 16 == 0:
                os.fsync(log.fileno())
                optimizer.snapshot(dest / 'resume.pt', i + 1, digest, method)
    if smoke:
        assert norm > 0
        save(dest/'result.json',dict(passed=True,release_sha256=digest,gradient_norm=norm,
             opportunities=limit,peak_reserved_mib=[torch.cuda.max_memory_reserved(j)/2**20 for j in (0,1)],
             maximum_source_length=2048,test_used=False,formal_updates=0))
        return
    (dest/f'training-{limit:03d}.jsonl').write_bytes(trace.read_bytes())
    checkpoint = dest / f'checkpoint-{limit:03d}'
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    save(dest / f'trained-{limit:03d}.json', dict(stage='TRAINED', method=method, seed=release['seed'], opportunities=limit,
         release_sha256=digest, training_trace_sha256=sha(dest/f'training-{limit:03d}.jsonl'), checkpoint=str(checkpoint),
         files={p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}, test_used=False))


if __name__ == '__main__':
    if sys.argv[1] == 'reference':
        reference()
    elif sys.argv[1] == 'smoke':
        run('viamed',2,smoke=True)
    else:
        run(sys.argv[1], int(sys.argv[2]))
