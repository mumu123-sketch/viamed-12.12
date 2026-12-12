"""Evaluate final weights on the original full development manifest."""
from pathlib import Path
import sys
import time
from train import MANIFEST, OUT, ROOT, checked_release, json_read, load_module, save, sha


def main(method):
    release, digest = checked_release()
    assert method in release['methods']
    dest = OUT / method
    trained = json_read(dest / 'trained.json')
    assert trained['method'] == method and trained['seed'] == release['seed'] and trained['opportunities'] == 128
    assert trained['release_sha256'] == digest and trained['training_trace_sha256'] == sha(dest / 'training.jsonl')
    checkpoint = Path(trained['checkpoint'])
    release.update(checkpoint=str(checkpoint), checkpoint_files={str(checkpoint / k): v for k, v in trained['files'].items()})
    assert all(sha(Path(p)) == h for p, h in release['checkpoint_files'].items())
    evaluator_dir = ROOT / 'scripts/viamed_crosscomplaint_basic_flow_rl_v1'
    # Frozen evaluator uses a bare 'from train import ...'.
    sys.modules['train'] = load_module('frozen_training_api', evaluator_dir / 'train.py')
    evaluator = load_module('frozen_evaluator', evaluator_dir / 'evaluate.py')
    output = dest / 'evaluation'
    if output.exists():
        output.rename(dest / f'evaluation_attempt_{time.time_ns()}')
    output.mkdir(mode=0o700)
    (output / 'task_manifest.json').write_bytes(MANIFEST.read_bytes())
    release['manifest_sha256'] = sha(output / 'task_manifest.json')
    release['training_release_sha256'] = digest
    release['final_training_receipt_sha256'] = sha(dest / 'trained.json')
    save(output / 'release.json', release)
    evaluator.CAMPAIGN, evaluator.OUT = OUT, output
    evaluator.run()


if __name__ == '__main__':
    main(sys.argv[1])
