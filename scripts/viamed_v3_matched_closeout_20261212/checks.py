"""Check full 128-update dispatch, method loss routing and input identity on CPU."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import run as runner


def main():
    import torch
    release, digest = runner.verify()
    v3 = runner.read(runner.V3/'release.json')
    keys = ('checkpoint', 'checkpoint_files', 'seed', 'opportunities', 'G', 'H',
        'learning_rate', 'weight_decay', 'clip', 'precision', 'kl_weight',
        'schedule_sha256', 'states_sha256', 'manifest_sha256')
    assert all(release[k] == v3[k] for k in keys)
    old_ref = runner.read(runner.V3/'reference.json')
    new_ref = runner.read(runner.OUT/'reference.json')
    assert old_ref['distributions'] == new_ref['distributions']
    schedule = runner.read(runner.OUT/'schedule.json')
    assert len(schedule) == 128
    manifest = runner.read(runner.OUT/'task_manifest.json')
    assert len(manifest['tasks']) == 1200
    train = runner.train
    updates = []
    original_policy = train.Policy

    class FakePolicy(original_policy):
        def __init__(self, *args):
            self.ids = list(train.env.CATALOG)
            self.calls = self.input_tokens = 0
        def score(self, *args):
            return dict(probabilities=[.04]*22, residual=.12)
        def backward_catalog(self, score, coefficients):
            assert len(coefficients) == 22

    def endpoint(self, state, method, opportunity):
        assert method in ('terminal', 'boundary')
        assert state[2] == schedule[opportunity-1]['history']
        updates.append((method, opportunity))
        return dict(sampled_trajectories=[], successful_rollouts=0)

    class FakeModel:
        def save_pretrained(self, path, **kwargs):
            path.mkdir(exist_ok=True)
            (path/'CPU_TEST_ONLY.json').write_text('{}')

    class FakeOptimizer:
        def __init__(self, model):
            pass
        def step(self):
            return 1.
        def snapshot(self, path, *args):
            path.write_text('CPU_TEST_ONLY')

    reports = {}
    with tempfile.TemporaryDirectory(prefix='matched_baselines_check_') as directory:
        root = Path(directory)
        for name in ('schedule.json', 'states.json', 'reference.json', 'reference_receipt.json'):
            (root/name).write_bytes((runner.OUT/name).read_bytes())
        with patch.object(train, 'OUT', root), \
             patch.object(train, 'checked_release', return_value=(release, digest)), \
             patch.object(train, 'Policy', FakePolicy), \
             patch.object(train.engine.Policy, 'update', endpoint), \
             patch.object(train.engine, 'load', return_value=(FakeModel(), FakeModel(), {})), \
             patch.object(train.engine, 'UpdateAdam', FakeOptimizer), \
             patch.object(torch.cuda, 'max_memory_reserved', return_value=0):
            for method in ('terminal', 'boundary'):
                train.run(method)
                records = [json.loads(line) for line in (root/method/'training.jsonl').read_text().splitlines()]
                assert [r['opportunities_done'] for r in records] == list(range(1, 129))
                assert all(r['pair_states'] == [] for r in records)
                assert runner.read(root/method/'trained.json')['opportunities'] == 128
                reports[method] = dict(updates=128, graph_pair_loss=False)
    assert updates == [(m, i) for m in ('terminal', 'boundary') for i in range(1, 129)]
    runner.save(runner.OUT/'checks.json', dict(stage='PASS', input_identity=True,
        reference_distributions_identical=True, methods=reports, evaluation_tasks=1200,
        test_used=False, gpu_forward_backward_tested=False))
    print('MATCHED_CPU_CHECKS_PASS', flush=True)


if __name__ == '__main__':
    main()
