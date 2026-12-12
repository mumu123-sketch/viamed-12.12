from collections import Counter
import copy
import json
import subprocess
import sys
from experiment import ROOT,HERE,OUT,read,save,sha,train,historical

def main():
    assert not OUT.exists()
    baseline=ROOT/'outputs/viamed_historical_pair_reproduction_20261210'
    result=subprocess.run([sys.executable,str(ROOT/'scripts/preflight.py')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout[-2000:]+result.stderr
    original_release=read(baseline/'release.json')
    original_schedule=read(baseline/'schedule.json')
    states=read(baseline/'states.json')
    cases={case['case_id']:case for case in train.rows(train.DATA)}
    schedule=copy.deepcopy(original_schedule)
    choices=['assessment_correction','disposition_correction','omitted_evidence_completion']
    index=0
    for item in schedule:
        if item['branch']!='assessment_correction':
            continue
        branch=choices[index%3]
        candidates={name:(actions,begin) for name,actions,begin in train.env.branches(cases[item['case_id']])}
        actions,begin=candidates[branch]
        item['history']=actions[:begin]
        item['branch']=branch
        index+=1
    assert index==61
    # Preserve the patient sequence and branch counts while covering acquired ECG.
    coverage_swaps=[]
    for branch in ('assessment_correction','disposition_correction'):
        source=next(i for i,item in enumerate(schedule)
                    if item['branch']==branch and cases[item['case_id']]['ecg'])
        target=next(i for i,item in enumerate(schedule)
                    if item['branch']=='omitted_evidence_completion'
                    and not cases[item['case_id']]['ecg']
                    and cases[item['case_id']]['views'][1]['vital_category']!='red')
        for position,replacement in ((source,'omitted_evidence_completion'),(target,branch)):
            item=schedule[position]
            options={name:(actions,begin) for name,actions,begin in train.env.branches(cases[item['case_id']])}
            actions,begin=options[replacement]
            item['history'],item['branch']=actions[:begin],replacement
        coverage_swaps.append({'ecg_position':source,'exchanged_position':target,'branch':branch})
    assert sum(bool(cases[item['case_id']]['ecg']) for item in schedule
               if item['branch']=='omitted_evidence_completion')==2
    assert Counter(i['branch'] for i in schedule)==Counter(clean=55,category_control_non_elevated=12,
        assessment_correction=21,disposition_correction=20,omitted_evidence_completion=20)
    assert [i['case_id'] for i in schedule]==[i['case_id'] for i in original_schedule]
    for i,(old,new) in enumerate(zip(original_schedule,schedule)):
        if old['branch']!='assessment_correction':
            assert old==new
        assert train.base.replay(cases[new['case_id']],states[i]['anchor']).terminal==''
        assert not train.base.replay(cases[new['case_id']],new['history']).terminal
    manifest=read(baseline/'task_manifest.json')
    manifest['tasks']=[row for row in manifest['tasks'] if row['family']!='composite_recovery']
    manifest['counts']={k:v for k,v in manifest['counts'].items() if k!='composite_recovery'}
    assert Counter(row['family'] for row in manifest['tasks'])==Counter(clean=300,simple_recovery=900)
    OUT.mkdir(mode=0o700)
    save(OUT/'schedule.json',schedule)
    save(OUT/'states.json',states)
    save(OUT/'task_manifest.json',manifest)
    save(OUT/'coverage_swaps.json',coverage_swaps)
    release=copy.deepcopy(original_release)
    release['methods']=['viamed']
    release['schedule_sha256']=sha(OUT/'schedule.json')
    release['states_sha256']=sha(OUT/'states.json')
    release['manifest_sha256']=sha(OUT/'task_manifest.json')
    release['source']={str(path):sha(path) for path in HERE.glob('*.py')}
    release['dependencies'][str(ROOT/'scripts/viamed_single_recovery_safety_20261210/analyze.py')]=sha(ROOT/'scripts/viamed_single_recovery_safety_20261210/analyze.py')
    release['dependencies'][str(historical.HERE/'source_manifest.json')]=sha(historical.HERE/'source_manifest.json')
    release['dependencies'][str(historical.HERE/'run.py')]=sha(historical.HERE/'run.py')
    release['dependencies'][str(historical.HERE/'queue_helpers.py')]=sha(historical.HERE/'queue_helpers.py')
    release['changes']={'training_start_branches':'61 original correction slots redistributed21/20/20; same128 patient sequence and67 control entries',
        'credit':'include viable regression, start/finish/rotating-middle plus actual prefix, at most4 states; include phase1 failures from phase0 starts; normalize process weight',
        'kl':'original128 state/history anchors and SFT distributions retained byte-for-byte; anchors are independent of rollout start',
        'evaluation':'original1200 ordinary and single tasks, same prefixes/catalog scoring/horizon; composite outcomes archived',
        'baselines':'fixed historical SFT and Boundary; modification combines training-state strategy and process-credit changes',
        'compute':'128 updates,G8,H24,at most4 graph states and3 pairs/state; report actual forwards,tokens,time',
        'starting_checkpoint':'common SFT1356; historical ViaMed253 checkpoint is not used for initialization'}
    release['changes']['ecg_coverage']='two within61 branch-label exchanges, same128 patient sequence and21/20/20 counts; omission includes2 acquired-ECG patients'
    save(OUT/'release.json',release)
    reference=read(baseline/'reference.json')
    reference['release_sha256']=sha(OUT/'release.json')
    save(OUT/'reference.json',reference)
    save(OUT/'reference_receipt.json',{'sha256':sha(OUT/'reference.json'),
        'original_reference_sha256':sha(baseline/'reference.json'),'anchors_unchanged':True})
    save(OUT/'evaluation_source_release.json',read(baseline/'evaluation_source_release.json'))
    save(OUT/'source_comparison.json',read(baseline/'historical_comparison.json'))
    save(OUT/'preflight.json',json.loads(result.stdout))
    save(OUT/'status.json',{'stage':'PREPARED','methods':['viamed'],'test_used':False})
    print(json.dumps({'stage':'PREPARED','branches':dict(Counter(i['branch'] for i in schedule)),
        'evaluation_tasks':len(manifest['tasks']),'training_pool':len(cases)},indent=2))

if __name__=='__main__':
    main()
