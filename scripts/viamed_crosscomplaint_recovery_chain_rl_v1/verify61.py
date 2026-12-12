"""Independent CPU acceptance checks; never opens the sealed test split."""
import argparse
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import train as target
from credit import histories, normalize, pairs


IDS = list(target.env.CATALOG)


def softmax(scores):
    maximum = max(scores)
    terms = [math.exp(value - maximum) for value in scores]
    return [value / math.fsum(terms) for value in terms]


def finite_difference(function, scores, index):
    upper, lower = list(scores), list(scores)
    upper[index] += 1e-5
    lower[index] -= 1e-5
    return (function(upper) - function(lower)) / 2e-5


def fixture():
    labs = [dict(name='synthetic', fluid='', unit='', value=value, lower=0,
                 upper=1, out_of_reference=value > 1) for value in (0, 2)]
    case = dict(case_id='synthetic', patient_key='synthetic', split='train', labs=labs,
                views=[dict(vitals={}, vital_category='unknown'),
                       dict(vitals={'synthetic': 1}, vital_category='red')], ecg=['synthetic'])
    return case, ['A05', 'C01', 'C04', 'A02', 'A09']


def scored(case, prefix, scores):
    node = target.base.replay(case, list(prefix))
    labels, successors = [], []
    for action in IDS:
        if action not in target.env.actions(node):
            labels.append('unavailable')
            successors.append(None)
        else:
            after, meta = target.env.transition(case, node, action)
            labels.append('destroying' if meta['destroying'] else 'preserving')
            successors.append(after)
    return dict(prompt=json.dumps(list(prefix)), raw_probabilities=[math.exp(z) for z in scores],
                probabilities=softmax(scores), residual=0., labels=labels, successors=successors)


def actual_score_and_sampling():
    policy = object.__new__(target.Policy)
    policy.ids = IDS
    case, prefix = fixture()
    node = target.base.replay(case, prefix)
    raw = scored(case, prefix, [-18 + i * .13 for i in range(22)])
    raw['probabilities'] = raw['raw_probabilities']
    raw['residual'] = 1. - math.fsum(raw['probabilities'])
    with patch.object(target.engine.Policy, 'score', return_value=raw):
        result = target.Policy.score(policy, case, node, prefix)
    assert result['raw_probabilities'] == raw['probabilities']
    assert result['residual'] == 0. and len(result['probabilities']) == 22
    assert max(abs(a-b) for a, b in zip(result['probabilities'], softmax([-18+i*.13 for i in range(22)]))) < 1e-15
    captured = []
    policy.score = lambda *args: result
    class Forced:
        def choices(self, population, weights, k):
            captured.append((list(population), weights, k))
            return [IDS.index('A06')]
    rollout = policy.rollout(case, node, prefix, 'assessment_correction', 24, Forced())
    assert rollout['outcome'] == 'unavailable'
    assert rollout['decisions'][0]['action'] == 'A06'
    assert captured[0][1] == result['probabilities'] + [0.]
    assert len(captured[0][0]) == 23 and math.isclose(sum(captured[0][1]), 1.)
    return dict(normalized_actual_scorer=True, unavailable_action_not_masked=True, residual_sampling_mass=0)


def rollout_fixture(case, start, actions):
    prefix, node, decisions, first = list(start), target.base.replay(case, start), [], None
    outcome = 'truncated'
    for step, action in enumerate(actions):
        before = node
        label = 'unavailable' if action not in target.env.actions(node) else 'preserving'
        if label != 'unavailable':
            node, meta = target.env.transition(case, node, action)
            if meta['destroying']:
                label = 'destroying'
                first = first or step + 1
        decisions.append(dict(case=case, node=before, history=list(prefix), action=action, label=label))
        if label == 'unavailable':
            outcome = 'unavailable'
            break
        prefix.append(action)
        if node.terminal:
            outcome = 'qualified' if target.env.qualified(case, node) else 'unreachable'
            break
    return dict(success=outcome == 'qualified', outcome=outcome, decisions=decisions,
                branch='assessment_correction', first_irreversible_step=first)


def update_gradients():
    case, start = fixture()
    states = histories(target.env, case, start)
    witness = list(target.env.completion_actions(case, target.base.replay(case, start)))
    rollouts = [rollout_fixture(case, start, actions) for actions in
                [witness, ['A07', 'A02', 'A13'], ['A06'], ['A12'], witness,
                 ['A02'] * 24, witness[:-2] + ['A09', 'A13'], ['A13']]]
    opportunity = 6
    release = dict(seed=20261091, kl_weight=.02, pair_weight=.1)
    reference = softmax([math.cos(i * .37) for i in range(22)])
    scores_by_prefix = {}
    def get_scores(prefix):
        key = tuple(prefix)
        if key not in scores_by_prefix:
            offset = sum((i+1)*IDS.index(action) for i, action in enumerate(key))
            scores_by_prefix[key] = [-17 + math.sin(i*.41 + offset*.07) for i in range(22)]
        return scores_by_prefix[key]
    successes = sum(r['success'] for r in rollouts)
    advantages = [int(r['success']) - (successes-int(r['success'])) / 7 for r in rollouts]
    all_decisions = [d for r in rollouts for d in r['decisions']]
    seed = release['seed'] * 10**12 + opportunity * 10**8
    chosen = all_decisions[random.Random(seed+17).randrange(len(all_decisions))]
    state_weight = len(all_decisions) / 8
    anchor = tuple(states[(opportunity-1) % len(states)])
    max_error = 0.
    by_method = {}
    for method in ('terminal', 'boundary', 'viamed'):
        policy = object.__new__(target.Policy)
        policy.ids, policy.cache = IDS, {}
        sequence = iter(copy.deepcopy(rollouts))
        policy.rollout = lambda *args: next(sequence)
        def score(same_case, node, prefix):
            assert same_case is case and node == target.base.replay(case, prefix)
            return scored(case, prefix, get_scores(prefix))
        policy.score = score
        actual = defaultdict(lambda: [0.] * 22)
        def collect(_self, prompt, action, coefficient, expected_logp):
            prefix = tuple(json.loads(prompt))
            assert abs(expected_logp-get_scores(prefix)[IDS.index(action)]) < 1e-12
            actual[prefix][IDS.index(action)] += coefficient
        with patch.object(target.engine.Policy, 'backward_action', collect):
            result = policy.update_with_credit(case, dict(history=start, branch='assessment_correction'),
                                              states, reference, method, opportunity, release)
        pair_states = {}
        if method == 'viamed':
            candidates = {tuple(prefix) for prefix in states}
            candidates.add(tuple(start + ['A07']))
            for prefix in candidates:
                s = score(case, target.base.replay(case, prefix), prefix)
                node = target.base.replay(case, prefix)
                credit = target.values(target.env, case, node, s['successors'])
                good = [i for i, value in enumerate(credit) if value > 0 and s['labels'][i] == 'preserving']
                bad = [i for i, value in enumerate(credit) if value == 0]
                if good and bad:
                    pair_states[prefix] = (max(good, key=lambda i:(credit[i], s['probabilities'][i], -i)),
                                           max(bad, key=lambda i:(s['probabilities'][i], -i)))
            assert result['pair_states'] == len(pair_states) == len(states) + 1
        else:
            assert result['pair_states'] == 0
        terminal_terms = defaultdict(list)
        for rollout, advantage in zip(rollouts, advantages):
            for d in rollout['decisions']:
                terminal_terms[tuple(d['history'])].append((IDS.index(d['action']), -advantage/8))
        def objective(prefix, z):
            p = softmax(z)
            loss = math.fsum(weight * math.log(p[index]) for index, weight in terminal_terms[prefix])
            if method != 'terminal' and prefix == tuple(chosen['history']):
                s = score(case, chosen['node'], prefix)
                destructive = math.fsum(value for value, label in zip(p, s['labels']) if label == 'destroying')
                loss += state_weight * max(0., destructive-.025)**2
            if prefix == anchor:
                loss += .02 * math.fsum(q*math.log(q/current) for q, current in zip(reference, p))
            if prefix in pair_states:
                good, bad = pair_states[prefix]
                loss += .1 / len(pair_states) * math.log1p(p[bad]/p[good])
            return loss
        expected_states = set(terminal_terms) | {anchor} | set(pair_states)
        if method != 'terminal':
            expected_states.add(tuple(chosen['history']))
        assert set(actual) == expected_states
        for prefix, coefficients in actual.items():
            assert abs(math.fsum(coefficients)) < 1e-12
            for i, coefficient in enumerate(coefficients):
                numerical = finite_difference(lambda z:objective(prefix, z), get_scores(prefix), i)
                max_error = max(max_error, abs(coefficient-numerical))
                assert abs(coefficient-numerical) < 2e-9, (method, i, coefficient, numerical)
        expected_kl = math.fsum(q*math.log(q/p) for q,p in zip(reference, softmax(get_scores(anchor))))
        assert abs(result['kl']-expected_kl) < 1e-12
        by_method[method] = dict(states=len(actual), pair_states=result['pair_states'])
    return dict(actual_update_scalar_loss_gradient=True, max_absolute_gradient_error=max_error, methods=by_method)


def graph_checks():
    case, start = fixture()
    states = histories(target.env, case, start)
    ready = target.base.replay(case, states[-1])
    assert target.env.ready_to_finalize(case, ready)
    checked = []
    for bad_action in ('A09', 'C01', 'A04', 'A12'):
        z = [-30.] * 22
        z[IDS.index(bad_action)] = -10.
        s = scored(case, states[-1], z)
        credit = target.values(target.env, case, ready, s['successors'])
        chosen = pairs(target.env, case, ready, s, credit)
        assert [(IDS[g], IDS[b]) for g,b in chosen] == [('A13', bad_action)]
        checked.append(bad_action)
    wait = target.base.replay(case, start)
    s = scored(case, start, [-20.] * 22)
    hidden = copy.deepcopy(case)
    hidden['labs'][1].update(value=0, out_of_reference=False)
    hidden['views'][1] = dict(vitals={'hidden': 1}, vital_category='unknown')
    hidden['ecg'] = []
    assert target.env.model_input(case, wait, start) == target.env.model_input(hidden, wait, start)
    hidden_s = scored(hidden, start, [-20.] * 22)
    assert target.values(target.env, case, wait, s['successors']) == target.values(target.env, hidden, wait, hidden_s['successors'])
    return dict(legal_regression_repeat_unavailable_destroying=checked, hidden_future_credit_invariance=True)


def reference_alignment():
    case, start = fixture()
    full = histories(target.env, case, start)
    states = [full[i%4:] for i in range(9)]
    schedule = [dict(case_id=case['case_id']) for _ in states]
    observed, saved = [], []
    class Tokenizer:
        eos_token, eos_token_id = '<EOS>', 99
        def __call__(self, text, add_special_tokens=False):
            assert not add_special_tokens and text.endswith(self.eos_token)
            return dict(input_ids=[IDS.index(text[:-5])+1,99])
    class ReferencePolicy:
        ids, calls = IDS, 0
        def __init__(self, *args):
            self.cache = {}
        def score(self, same_case, node, prefix):
            assert same_case is case and node == target.base.replay(case,prefix)
            observed.append(prefix)
            self.calls += 1
            return dict(probabilities=softmax([i*.03+len(prefix)*.001 for i in range(22)]))
    with patch.object(target,'checked_release',return_value=({},'review-digest')), \
         patch.object(target,'cases_and_schedule',return_value=({case['case_id']:case},schedule)), \
         patch.object(target,'json_read',return_value=states), \
         patch.object(target.engine,'load',return_value=(None,Tokenizer(),{})), \
         patch.object(target,'Policy',ReferencePolicy), \
         patch.object(target,'save',side_effect=lambda path,value:saved.append(value)):
        target.reference()
    assert observed == [prefixes[i%len(prefixes)] for i,prefixes in enumerate(states)]
    assert saved[0]['release_sha256'] == 'review-digest' and saved[0]['forward_calls'] == 9
    assert all(len(distribution)==22 and abs(sum(distribution)-1.)<1e-12 for distribution in saved[0]['distributions'])
    return dict(actual_reference_rotation_matches_training=True, normalized_22_action_reference=True)


def artifacts():
    release = target.json_read(target.OUT/'release.json')
    for section in ('source', 'dependencies'):
        for path, digest in release[section].items():
            assert '/test/' not in path and 'locked_test' not in path
            assert target.sha(Path(path)) == digest, path
    assert release['seed'] == 20261091 and release['stages'] == [32,128]
    assert release['G'] == 8 and release['H'] == 24 and release['opportunities'] == 128
    assert set(release['methods']) == {'terminal','boundary','viamed'} and not release['test_used']
    assert Path(release['checkpoint']).name == 'checkpoint-0001356'
    cases, schedule = target.cases_and_schedule()
    assert len(cases) == 956 and all(c['split'] == 'train' for c in cases.values())
    parent = target.json_read(target.ROOT/'outputs/viamed_crosscomplaint_state_transition_rl_v1/schedule.json')
    states = target.json_read(target.OUT/'states.json')
    assert len(schedule) == len(states) == 128
    assert Counter(i['branch'] for i in schedule) == dict(clean=55, assessment_correction=61, category_control_non_elevated=12)
    assert len({cases[i['case_id']]['patient_key'] for i in schedule}) == 128
    corrections = []
    for index, (item, old, prefixes) in enumerate(zip(schedule,parent,states)):
        assert item['case_id'] == old['case_id'] and item['branch'] == old['branch']
        assert item['original_history'] == old['history']
        case = cases[item['case_id']]
        original = histories(target.env, case, old['history'])
        if item['branch'] == 'assessment_correction':
            position = len(corrections)
            kind = ('short','middle','original')[position%3] if position < 60 else 'original'
            chosen = max(0,len(original)-3) if kind == 'short' else len(original)//2 if kind == 'middle' else 0
            assert item['curriculum'] == kind and item['history'] == original[chosen]
            corrections.append(kind)
        else:
            assert item['history'] == old['history'] and item['curriculum'] == 'ordinary'
        assert prefixes == histories(target.env, case, item['history']) and prefixes
        for prefix in prefixes:
            node = target.base.replay(case,prefix)
            assert not node.terminal
            s = scored(case,prefix,[-20.]*22)
            if item['branch'] == 'assessment_correction':
                assert pairs(target.env,case,node,s,target.values(target.env,case,node,s['successors']))
    assert Counter(corrections) == dict(short=20,middle=20,original=21)
    manifest = target.json_read(target.OUT/'task_manifest.json')
    assert (target.OUT/'task_manifest.json').read_bytes() == target.MANIFEST.read_bytes()
    assert len(manifest['tasks']) == 1439
    assert sum(t['family']=='clean' for t in manifest['tasks']) == 300
    import resource_queue
    gpu_rows = '\n'.join(f'{i}, GPU-{i}, 30000' for i in range(8))
    with patch.object(resource_queue.subprocess,'check_output',return_value=gpu_rows):
        assert set(resource_queue.cards()) == {'1','2','3','4','5','7'}
    return dict(release_sha256=target.sha(target.OUT/'release.json'), patients=128,
                curriculum=dict(Counter(corrections)), first32=dict(Counter(i['curriculum'] for i in schedule[:32])),
                original_manifest_tasks=1439, source_and_dependencies_hashed=True, gpu_0_6_excluded=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts',action='store_true')
    args = parser.parse_args()
    result = dict(scorer=actual_score_and_sampling(), gradients=update_gradients(), graph=graph_checks(),
                  reference=reference_alignment())
    if args.artifacts:
        result['artifacts'] = artifacts()
    print(json.dumps(dict(status='PASS', sealed_test_opened=False, checks=result),sort_keys=True))


if __name__ == '__main__':
    main()
