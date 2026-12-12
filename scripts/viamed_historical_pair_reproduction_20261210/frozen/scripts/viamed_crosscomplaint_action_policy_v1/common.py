"""Locations and immutable-source checks for fixed-weight action evaluation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/viamed_crosscomplaint_action_policy_v1'
OLD = ROOT / 'scripts/viamed_crosscomplaint_basic_flow_rl_v1'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('frozen_eval_api', OLD / 'train.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
rows, save, sha, env, replay = api.rows, api.save, api.sha, api.env, api.replay


def checked():
    release = json.loads((OUT / 'release.json').read_text())
    review = json.loads((OUT / 'review.json').read_text())
    assert review['approved'] and review['release_sha256'] == sha(OUT / 'release.json')
    for section in ('source', 'dependencies'):
        assert all(sha(Path(p)) == h for p, h in release[section].items())
    return release
