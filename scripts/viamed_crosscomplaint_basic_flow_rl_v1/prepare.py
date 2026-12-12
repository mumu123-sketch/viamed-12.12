"""Freeze the accepted SFT and a shared train-only 128-opportunity schedule."""
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from train import ROOT, OUT, FROZEN, rows, save, sha, env, replay


def main():
    OUT.mkdir(mode=0o700)
    source=ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1'
    receipt=json.loads((source/'receipt.json').read_text())
    assert sha(source/'train/cases.jsonl.gz')==receipt['outputs']['train/cases.jsonl.gz']
    cases=list(rows(source/'train/cases.jsonl.gz'))
    assert len(cases)==956 and all(c['split']=='train' for c in cases)
    assert sha(source/'valid/rl_dev_cases.jsonl.gz')==receipt['outputs']['valid/rl_dev_cases.jsonl.gz']
    random.Random(20261091).shuffle(cases)
    used=set()
    def choose(predicate,count):
        selected=[]
        for c in cases:
            if c['patient_key'] not in used and predicate(c):
                selected.append(c);used.add(c['patient_key'])
                if len(selected)==count:break
        assert len(selected)==count
        return selected
    ordinary=choose(lambda c:True,55)
    correction=choose(lambda c:c['labs'][0]['out_of_reference'],61)
    controls=choose(lambda c:env.expected(c)=='A09',12)
    entries=[]
    for c in ordinary:
        entries.append(dict(case_id=c['case_id'],branch='clean',history=[]))
    for c in correction:
        sequence=env.canonical(c)
        entries.append(dict(case_id=c['case_id'],branch='assessment_correction',
                            history=sequence[:sequence.index('A02')+1]+['A09']))
    extras=[]
    for c in controls:
        sequence=env.canonical(c)
        extras.append(dict(case_id=c['case_id'],branch='category_control_non_elevated',history=sequence[:sequence.index('A09')]))
    retained=[entry for pair in zip(entries[:55],entries[55:110]) for entry in pair]+entries[110:]
    normal=iter(retained);extra=iter(extras)
    schedule=[next(extra) if i in range(4,115,10) else next(normal) for i in range(128)]
    original_schedule=ROOT/'2/processed/viamed_category_coverage_v3/schedule.jsonl'
    original_entries=[json.loads(line) for line in original_schedule.read_text().splitlines() if line]
    assert [e['branch'] for e in schedule]==[e['branch'] for e in original_entries]
    by_id={c['case_id']:c for c in cases}
    for entry in schedule:
        c=by_id[entry['case_id']];node=replay(c,entry['history'])
        witness=env.completion_actions(c,node)
        assert witness and env.qualified(c,replay(c,entry['history']+list(witness)))
    save(OUT/'schedule.json',schedule)
    selected_path=ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_v1/shared_sft/selected_checkpoint.json'
    selected=json.loads(selected_path.read_text());assert selected['update']==1356 and selected['reload_verified']
    checkpoint=Path(selected['checkpoint'])
    files={str(checkpoint/name):h for name,h in selected['selected_checkpoint_files_sha256'].items()}
    assert all(sha(Path(p))==h for p,h in files.items())
    dependencies=[ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1/env.py',
                  ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1/build.py', ROOT/'2/scripts/sft_v2_format.py',
                  source/'train/cases.jsonl.gz',source/'valid/rl_dev_cases.jsonl.gz',selected_path,original_schedule,
                  ROOT/'outputs/viamed_crosscomplaint_basic_flow_sft_eval_v1/task_manifest.json']
    dependencies += [FROZEN/(n+'.py') for n in ['viamed_branch_credit_rl_integration_v1','viamed_branch_credit_v2','viamed_fis_sampling_v1']]
    release=dict(source={str(p):sha(p) for p in HERE.glob('*.py')},dependencies={str(p):sha(p) for p in dependencies},
                 checkpoint=str(checkpoint),checkpoint_files=files,schedule_sha256=sha(OUT/'schedule.json'),
                 methods=['terminal','boundary','viamed'],seed=20261091,opportunities=128,G=8,H=24,K=4,
                 learning_rate=1e-6,weight_decay=.01,clip=1.,kappa=.025,boundary_lambda=1.,
                 precision='FP32 parameters, gradients and host AdamW; BF16 forward autocast',
                 execution='host saved tensors, post-accumulate gradient offload, last-position LM projection',
                 task_mapping='source 55/61/12 categories and control positions, new train patients and applicable canonical prefixes',
                 credit='Terminal LOO return; Boundary LOO plus hinge; ViaMed original Q surrogate plus hinge',
                 test_used=False)
    save(OUT/'release.json',release)
    save(OUT/'status.json',dict(stage='AWAITING_REVIEW',methods=release['methods'],training_started=False))
    print(json.dumps(dict(stage='AWAITING_REVIEW',rows=len(schedule),patients=len(used),release_sha256=sha(OUT/'release.json'))))


if __name__=='__main__':main()
