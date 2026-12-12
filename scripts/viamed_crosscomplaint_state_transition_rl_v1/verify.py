"""Synthetic regression for stage-dependent credit and the KL update."""
import copy
import importlib.util
import math
from pathlib import Path

from graph_credit import action_pairs, pair_coefficients, stage_states
from reference_scores import kl_coefficients


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    here = Path(__file__).resolve().parent.parent
    env = load('frozen_env', here / 'viamed_crosscomplaint_original_recipe_v1/env.py')
    values = load('observable_debt', here / 'viamed_crosscomplaint_graph_credit_v1/graph_credit.py').values
    labs = [dict(name='synthetic', fluid='', unit='', value=v, lower=0, upper=1, out_of_reference=v > 1)
            for v in (0, 2)]
    case = dict(labs=labs, views=[dict(vitals={}, vital_category='unknown')] * 2, ecg=[])
    start = ['A05', 'C01', 'C04', 'A02', 'A09']
    ids = list(env.CATALOG)
    expected = dict(wait='A04', review='A06', update='A08', finish='A13')
    for stage, history in stage_states(env, case, start).items():
        node = env.initial_node()
        for action in history:
            node, _ = env.transition(case, node, action)
        labels, successors = zip(*[
            ('unavailable', None) if action not in env.actions(node) else
            ('destroying' if successor.terminal == 'premature' else 'preserving', successor)
            for action in ids for successor in [env.transition(case, node, action)[0] if action in env.actions(node) else None]
        ])
        scores = dict(probabilities=[.03] * len(ids), labels=labels, successors=successors)
        credit = values(env, case, node, successors)
        pairs = action_pairs(ids, node, scores, credit, stage)
        assert pairs and all(ids[g] == expected[stage] for g, _ in pairs)
        coeff = pair_coefficients(scores['probabilities'], pairs, .1)
        assert coeff[ids.index(expected[stage])] < 0 and abs(sum(coeff)) < 1e-12
        if stage in ('review', 'finish'):
            assert coeff[ids.index('A04')] > 0
        if stage == 'wait':
            hidden = copy.deepcopy(case)
            hidden['labs'][1].update(value=0, out_of_reference=False)
            hidden['views'][1] = dict(vitals={'masked': 1}, vital_category='red')
            hidden['ecg'] = ['hidden']
            assert env.model_input(case, node, history) == env.model_input(hidden, node, history)
            changed = [env.transition(hidden, node, action)[0] if action in env.actions(node) else None for action in ids]
            assert credit == values(env, hidden, node, changed)

    reference = [.16, .45, .39]
    p = [.21, .45]
    def compute(current):
        return kl_coefficients(current, 1. - sum(current), reference, .02)
    gradients, _ = compute(p)
    for i, target in enumerate(gradients):
        upper, lower = p[:], p[:]
        upper[i] *= math.exp(1e-5)
        lower[i] *= math.exp(-1e-5)
        finite_difference = .02 * (compute(upper)[1] - compute(lower)[1]) / 2e-5
        assert abs(target - finite_difference) < 1e-10
    print('PASS: all stages, A04 reversal, valid finishing, hidden evidence invariance, KL gradient')


if __name__ == '__main__':
    main()
