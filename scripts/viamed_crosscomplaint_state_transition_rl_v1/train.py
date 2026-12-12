"""Shared Terminal/Boundary updates, fixed reference KL, and optional graph pairs."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from graph_credit import action_pairs, pair_coefficients, stage_states
from reference_scores import kl_coefficients

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/viamed_crosscomplaint_state_transition_rl_v1'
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


def verify_stages(case, stages):
    ids = list(env.CATALOG)
    for stage, history in stages.items():
        node = base.replay(case, history)
        successors, labels = [], []
        for action in ids:
            if action not in env.actions(node):
                successors.append(None)
                labels.append('unavailable')
                continue
            after, meta = env.transition(case, node, action)
            successors.append(after)
            labels.append('destroying' if meta['destroying'] else 'preserving')
        scored = dict(probabilities=[1. / 23] * len(ids), labels=labels, successors=successors)
        pairs = action_pairs(ids, node, scored, values(env, case, node, successors), stage)
        assert pairs, f'No graph comparison for stage {stage}'
        if stage == 'review':
            assert ('A06', 'A04') in [(ids[g], ids[b]) for g, b in pairs]


def prepare_states():
    cases, schedule = cases_and_schedule()
    result = []
    counts = {}
    for i, item in enumerate(schedule):
        case = cases[item['case_id']]
        history = item['history']
        stages = stage_states(env, case, history)
        if item['branch'] == 'assessment_correction':
            assert list(stages) == ['wait', 'review', 'update', 'finish']
            verify_stages(case, stages)
            for name in stages:
                counts[name] = counts.get(name, 0) + 1
            pairs = stages
        else:
            pairs = {}
        anchors = [('start', history), *stages.items()]
        anchor_name, anchor = anchors[i % len(anchors)]
        result.append(dict(anchor=anchor, anchor_name=anchor_name, stages=pairs))
    assert len(result) == 128 and set(counts.values()) == {61} and len(counts) == 4
    save(OUT / 'states.json', result)
    return counts


class Policy(engine.Policy):
    def update_with_credit(self, case, item, states, reference, method, opportunity, release):
        history = item['history']
        state = case, base.replay(case, history), history, item['branch']
        result = super().update(state, 'terminal' if method == 'terminal' else 'boundary', opportunity)
        anchor = states['anchor']
        scored = self.score(case, base.replay(case, anchor), anchor)
        coefficients, kl = kl_coefficients(scored['probabilities'], scored['residual'], reference, release['kl_weight'])
        self.backward_catalog(scored, coefficients)
        details = []
        if method == 'viamed':
            candidates = {tuple(prefix): stage for stage, prefix in states['stages'].items()}
            for kind in ('unavailable', 'unreachable'):
                for rollout in result['sampled_trajectories']:
                    if rollout['outcome'] != kind:
                        continue
                    end = (rollout['first_irreversible_step'] - 1) if kind == 'unreachable' else len(rollout['actions']) - 1
                    prefix = tuple(history + rollout['actions'][:end])
                    if prefix not in candidates and (kind == 'unavailable' or states['stages']):
                        candidates[prefix] = kind
                        break
            active = []
            for prefix, stage in candidates.items():
                prefix = list(prefix)
                node = base.replay(case, prefix)
                score = self.score(case, node, prefix)
                credit = values(env, case, node, score['successors'])
                pairs = action_pairs(self.ids, node, score, credit, stage)
                if pairs:
                    active.append((stage, score, pairs))
            for stage, score, pairs in active:
                coefficients = pair_coefficients(score['probabilities'], pairs, release['pair_weight'] / len(active))
                self.backward_catalog(score, coefficients)
                details.append(dict(stage=stage, pairs=[[self.ids[g], self.ids[b]] for g, b in pairs]))
        return dict(result, anchor=states['anchor_name'], kl=kl, pair_states=details)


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
        case, prefix = cases[item['case_id']], state['anchor']
        policy.cache.clear()
        score = policy.score(case, base.replay(case, prefix), prefix)
        distributions.append([*score['probabilities'], score['residual']])
    save(OUT / 'reference.json', dict(release_sha256=digest, distributions=distributions, forward_calls=policy.calls))


def run(method):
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
    dest = OUT / method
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
        for i in range(start, len(schedule)):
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
    checkpoint = dest / 'checkpoint'
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    save(dest / 'trained.json', dict(stage='TRAINED', method=method, seed=release['seed'], opportunities=128,
         release_sha256=digest, training_trace_sha256=sha(trace), checkpoint=str(checkpoint),
         files={p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}, test_used=False))


if __name__ == '__main__':
    if sys.argv[1] == 'reference':
        reference()
    else:
        run(sys.argv[1])
