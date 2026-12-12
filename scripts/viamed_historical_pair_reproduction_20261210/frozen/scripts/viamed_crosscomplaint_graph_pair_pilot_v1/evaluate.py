"""Use the frozen FP32/BF16 evaluator with the fast execution checkpoints."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from fast import ROOT,OUT,save,sha

path=ROOT/'scripts/viamed_crosscomplaint_basic_flow_rl_v1/evaluate.py'
spec=importlib.util.spec_from_file_location('frozen_evaluation',path)
evaluation=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluation)
pilot = len(sys.argv)>2 and sys.argv[2]=='pilot'
evaluation.CAMPAIGN=OUT;evaluation.OUT=OUT/sys.argv[1]/('pilot_evaluation' if pilot else 'evaluation')

if __name__=='__main__':
    output=evaluation.OUT
    assert output.resolve().parent==(OUT/sys.argv[1]).resolve()
    if output.exists():output.rename(output.parent/f'evaluation_attempt_{time.time_ns()}')
    output.mkdir(mode=0o700)
    release=json.loads((OUT/'release.json').read_text())
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[section].items())
    trained=json.loads((output.parent/('pilot_trained.json' if pilot else 'trained.json')).read_text())
    assert trained['method']==sys.argv[1] and trained['seed']==20261091 and trained['opportunities']==(16 if pilot else 128)
    assert trained['release_sha256']==sha(OUT/'release.json')
    assert trained['training_trace_sha256']==sha(output.parent/'training.jsonl')
    release['checkpoint']=trained['checkpoint']
    release['checkpoint_files']={str(Path(trained['checkpoint'])/n):h for n,h in trained['files'].items()}
    original=ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_eval_v1/task_manifest.json'
    if pilot:
        manifest=json.loads(original.read_text())
        manifest['tasks']=[row for row in manifest['tasks'] if row['family'] in ('composite_recovery','clean')]
        manifest['counts'].pop('simple_recovery')
        save(output/'task_manifest.json',manifest)
    else:
        (output/'task_manifest.json').write_bytes(original.read_bytes())
    release['manifest_sha256']=sha(output/'task_manifest.json')
    save(output/'release.json',release)
    evaluation.run()
