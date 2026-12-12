"""Run the established recovery evaluator with the new fixed basic-SFT endpoint."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path('/home/liuyuli/code-ty/6')
implementation = ROOT/'scripts/viamed_crosscomplaint_evidence_subset_recovery_eval_v1/evaluate.py'
spec = importlib.util.spec_from_file_location('basic_recovery_evaluator', implementation)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
evaluation.SFT = ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_v1'
evaluation.OUT = ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_eval_v1'
evaluation.__file__ = __file__

if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        evaluation.prepare()
        path = evaluation.OUT/'release.json'
        value = evaluation.json.loads(path.read_text())
        value['source'][str(implementation)] = evaluation.sha(implementation)
        evaluation.save(path, value)
    else:
        {'queue': evaluation.queue, 'run': evaluation.run}[action]()
