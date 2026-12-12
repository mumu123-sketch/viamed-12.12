"""Preserve historical artifacts and prepare two exactly scheduled baseline arms."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = ROOT/'scripts/viamed_v3_matched_closeout_20261212'
OUT = ROOT/'outputs/viamed_v3_matched_closeout_20261212'
V3 = ROOT/'outputs/viamed_single_recovery_credit_v3_balanced'
FREEZE = ROOT/'reports/viamed_four_arm_freeze_20261212'
PYTHON = '/home/liuyuli/miniconda3/envs/qwen_sft/bin/python'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def main():
    assert not OUT.exists() and not FREEZE.exists(), 'Preserve existing installation'
    OUT.mkdir(mode=0o700)
    FREEZE.mkdir(mode=0o700)
    save(OUT/'status.json', dict(stage='PREPARING_FREEZE', updated=time.time()))
    result = subprocess.run([PYTHON, '-B', str(ROOT/'scripts/preflight.py')], cwd=ROOT,
        capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    preflight = json.loads(result.stdout)
    assert preflight['authoritative_plan']['integrity_ok']
    assert all(row['integrity_ok'] for row in preflight['authoritative_addenda'])
    save(OUT/'preflight.json', preflight)
    v3 = read(V3/'release.json')
    hist = ROOT/'scripts/viamed_historical_pair_reproduction_20261210'
    mapping = read(hist/'source_manifest.json')
    dependencies = {}
    for section in ('dependencies', 'source'):
        for path, expected in v3[section].items():
            actual = Path(mapping.get(path, {}).get('path', path))
            assert sha(actual) == expected, str(actual)
            dependencies[str(actual)] = expected
    for p in [hist/'source_manifest.json', *hist.glob('*.py'),
              ROOT/'scripts/viamed_v3_gpu1_recovery_v2/controller.py',
              V3/'evaluation_source_release.json', V3/'release.json']:
        dependencies[str(p)] = sha(p)
    for name in ('schedule.json', 'states.json', 'task_manifest.json', 'evaluation_source_release.json'):
        shutil.copy2(V3/name, OUT/name)
    release = dict(v3)
    release.update(methods=['terminal', 'boundary'], source={str(p):sha(p) for p in HERE.glob('*.py')},
        dependencies=dependencies,
        changes={'purpose':'Terminal and Boundary matched to the preserved ViaMed v3 schedule',
            'allowed_method_differences':'terminal outcome credit; boundary adds original binary boundary credit; ViaMed adds v3 graph pairs',
            'shared':'SFT weights, seed, ordered128 cases and prefixes, anchors, reference distributions, G8,H24,optimizer,lr,KL,evaluation',
            'compute':'same updates and root rollout budget; method-specific extra forwards, tokens and elapsed time must be reported'},
        parent_release_sha256=sha(V3/'release.json'))
    release.pop('acceptance_targets', None)
    save(OUT/'release.json', release)
    reference = read(V3/'reference.json')
    reference['release_sha256'] = sha(OUT/'release.json')
    save(OUT/'reference.json', reference)
    save(OUT/'reference_receipt.json', dict(sha256=sha(OUT/'reference.json'), distributions_unchanged=True))
    save(OUT/'matching.json', dict(via_med_release_sha256=sha(V3/'release.json'),
        common_sft=release['checkpoint'], seed=release['seed'], updates_per_rl_arm=128,
        G=8, H=24, schedule_sha256=release['schedule_sha256'],
        states_sha256=release['states_sha256'], manifest_sha256=release['manifest_sha256'],
        reference_distributions_identical=True, controller_off=True,
        action_interface='full catalog normalized sequence+EOS',
        development_only=True, test_used=False, compute_policy='match updates and root rollouts; report method overhead',
        historical_boundary_replaced_in_matched_table=True, historical_boundary_preserved=True,
        existing_v3_reused=True, new_arms=['terminal','boundary']))
    for method in ('terminal', 'boundary'):
        (OUT/method).mkdir()
        save(OUT/method/'status.json', dict(stage='PREPARED', updated=time.time()))
    # Preserve the artifacts for all four historical rows plus the new v3 row.
    files = set(Path(p) for p in dependencies)
    files.update(Path(p) for p in release['checkpoint_files'])
    protected_roots = [
        ROOT/'outputs/viamed_crosscomplaint_action_policy_v1',
        ROOT/'outputs/viamed_crosscomplaint_state_transition_rl_v1/boundary',
        ROOT/'outputs/viamed_crosscomplaint_recovery_chain_rl_v1/terminal',
        ROOT/'outputs/viamed_single_recovery_credit_v3_balanced',
        ROOT/'scripts/viamed_crosscomplaint_recovery_chain_rl_v1',
        ROOT/'scripts/viamed_crosscomplaint_basic_flow_sft_v1',
        ROOT/'scripts/viamed_single_recovery_safety_20261210',
    ]
    for folder in protected_roots:
        files.update(p for p in folder.rglob('*') if p.is_file() and not p.is_symlink()
            and '__pycache__' not in str(p) and 'comparison_inputs' not in str(p))
    files.update(Path(p) for p in v3['source'])
    sft = Path(v3['checkpoint'])
    files.update(p for p in sft.rglob('*') if p.is_file())
    items = []
    for i, path in enumerate(sorted(files), 1):
        if not path.exists():
            continue
        relative = path.relative_to(ROOT)
        digest = sha(path)
        small_copy = None
        if path.stat().st_size < 20*1024*1024 and path.suffix not in ('.pt', '.safetensors'):
            dest = FREEZE/'snapshot'/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            small_copy = str(dest)
        items.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest, snapshot=small_copy))
        if i % 20 == 0 or path.stat().st_size > 1024**3:
            save(OUT/'freeze_progress.json', dict(files_done=i, files_total=len(files), updated=time.time()))
    manifest = dict(stage='COMPLETE', files=items, file_count=len(items),
        total_bytes=sum(p['bytes'] for p in items), weights_copied=False, local_downloads=False,
        historical_terminal=dict(updates=32, ordinary=[220,300], recovery=[0,900],
            checkpoint_available=False, explanation='Previously deleted; surviving code/config/traces retained'),
        retained_results={'sft':[213,0], 'historical_terminal32':[220,0],
            'historical_boundary128':[242,32], 'historical_viamed':[253,31], 'viamed_v3':[292,245]},
        current_v3_optimizer_preserved=True, updated=time.time())
    save(FREEZE/'manifest.json', manifest)
    save(OUT/'freeze_receipt.json', dict(path=str(FREEZE/'manifest.json'), sha256=sha(FREEZE/'manifest.json')))
    save(OUT/'status.json', dict(stage='FROZEN_AWAITING_CHECKS', updated=time.time()))
    print(json.dumps(dict(stage='PREPARED', freeze_files=len(items), output=str(OUT))), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if OUT.exists():
            save(OUT/'status.json', dict(stage='PREPARATION_FAILED', error=str(error), updated=time.time()))
        raise
