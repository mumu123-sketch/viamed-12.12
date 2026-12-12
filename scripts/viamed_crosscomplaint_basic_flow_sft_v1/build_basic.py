"""Materialize canonical supervision from every frozen training patient."""
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/home/liuyuli/code-ty/6')
sys.path.insert(0, str(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1'))
from build import rows, save, sha
import env


def main():
    source = ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1'
    output = ROOT/'processed/viamed_crosscomplaint_basic_flow_sft_v1'
    original = json.loads((source/'receipt.json').read_text())
    assert original['stage'] == 'DATASET_COMPLETE' and original['patient_overlap'] == 0
    output.mkdir(mode=0o700)
    for name in ('train/cases.jsonl.gz', 'valid/sft_select_cases.jsonl.gz', 'valid/rl_dev_cases.jsonl.gz'):
        assert sha(source/name) == original['outputs'][name]
        (output/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(source/name, output/name)
    seen, patients, domains = {}, set(), Counter()
    raw = 0
    path = output/'train/sft_train.jsonl.gz'
    with path.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as handle:
        for case in rows(source/'train/cases.jsonl.gz'):
            patients.add(case['patient_key'])
            node, history = env.initial_node(), []
            for action in env.canonical(case):
                inputs = env.model_input(case, node, history)
                key = json.dumps(inputs, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
                raw += 1
                assert key not in seen or seen[key] == action
                if key not in seen:
                    seen[key] = action
                    domains[case['domain']] += 1
                    row = dict(branch='canonical', case_id=case['case_id'], domain=case['domain'],
                               model_input=inputs, target_action=dict(action_id=action))
                    handle.write((json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False)+'\n').encode())
                node, _ = env.transition(case, node, action)
                history.append(action)
            assert env.qualified(case, node)
    assert len(patients) == 956 and raw == 10969 and len(seen) == 10844
    from transformers import AutoTokenizer
    base = ROOT/'outputs/viamed_crosscomplaint_evidence_subset_sft_v1/shared_sft/protocol.json'
    tokenizer = AutoTokenizer.from_pretrained(json.loads(base.read_text())['base'], local_files_only=True)
    sys.path.insert(0, str(ROOT/'2/scripts'))
    from sft_v2_format import format_prompt
    maximum = 0
    for row in rows(path):
        target = tokenizer(row['target_action']['action_id']+tokenizer.eos_token, add_special_tokens=False)['input_ids']
        assert len(target) == 4
        maximum = max(maximum, len(tokenizer(format_prompt(row['model_input']), add_special_tokens=False)['input_ids'])+len(target))
    assert maximum <= 2048
    receipt = dict(stage='DATASET_COMPLETE', train_rows=10844, updates=1356, raw_rows=raw,
                   train=original['train'], sft_select=original['sft_select'], rl_dev=original['rl_dev'],
                   test=original['test'], test_source=str(source/'test/cases.jsonl.gz'),
                   patient_overlap=0, test_evaluated=False, supervision_branches=['canonical'],
                   unique_rows_by_first_domain=dict(domains), max_training_tokens=maximum,
                   source_receipt_sha256=sha(source/'receipt.json'),
                   source_hashes=dict(environment=sha(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1/env.py'),
                                      builder=sha(Path(__file__))),
                   outputs={str(p.relative_to(output)): sha(p) for p in output.rglob('*.gz')})
    save(output/'receipt.json', receipt)
    print(json.dumps(dict(stage='DATASET_COMPLETE', rows=10844, updates=1356, patients=956,
                          max_training_tokens=maximum, domains=dict(domains))), flush=True)


if __name__ == '__main__':
    main()
