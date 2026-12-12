"""ViaMed successor with graph credit when current-policy continuations all fail."""
import importlib.util
from pathlib import Path
import math
import random
import sys

from graph_credit import values

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_crosscomplaint_graph_credit_v1'
PRIOR = ROOT/'scripts/viamed_crosscomplaint_basic_flow_rl_fast_v1'
OLD = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


engine = load_module('dual_gpu_engine', PRIOR/'fast.py')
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
        qs = values(env, case, node, scored['successors']) if repair and not any(old) and selected['remaining_horizon'] > 1 else old
        coefficients = base.kernel.action_coefficients(scored['probabilities'], qs, scored['labels'], selected['state_weight'], boundary=True)
        self.backward_catalog(scored, coefficients)
        return dict(successful_rollouts=sum(r['success'] for r in rollouts), continuation_samples=samples,
                    phi_policy=math.fsum(p*q for p,q in zip(scored['probabilities'],old)),
                    selected_step=selected['step'],state_weight=selected['state_weight'], graph_fallback=qs is not old,
                    graph_positive_actions=[a for a,q in zip(self.ids,qs) if q > 0] if qs is not old else [],
                    sampled_trajectories=[dict(outcome=r['outcome'], actions=[d['action'] for d in r['decisions']],
                                               first_irreversible_step=r['first_irreversible_step']) for r in rollouts])


if __name__ == '__main__':
    engine.OUT, engine.Policy = OUT, GraphPolicy
    engine.run(sys.argv[1])
