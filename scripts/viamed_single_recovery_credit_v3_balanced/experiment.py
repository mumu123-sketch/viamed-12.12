"""Frozen historical dependencies for the single-recovery ViaMed experiment."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_single_recovery_credit_v3_balanced'
HIST = ROOT/'scripts/viamed_historical_pair_reproduction_20261210'

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)

spec=importlib.util.spec_from_file_location('historical_isolation',HIST/'run.py')
historical=importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)
historical.frozen_imports()
train=historical.module('frozen_training','scripts/viamed_crosscomplaint_state_transition_rl_v1/train.py')
env=train.env
sys.path.insert(0,str(HERE))

def verify():
    release=read(OUT/'release.json')
    for section in ('source','dependencies','checkpoint_files'):
        for name,expected in release[section].items():
            assert historical.digest(Path(name))==expected,(section,name)
    assert sha(OUT/'schedule.json')==release['schedule_sha256']
    assert sha(OUT/'states.json')==release['states_sha256']
    assert sha(OUT/'task_manifest.json')==release['manifest_sha256']
    assert sha(OUT/'reference.json')==read(OUT/'reference_receipt.json')['sha256']
    assert read(OUT/'reference.json')['release_sha256']==sha(OUT/'release.json')
    assert release['methods']==['viamed'] and release['opportunities']==128
    return release,sha(OUT/'release.json')
