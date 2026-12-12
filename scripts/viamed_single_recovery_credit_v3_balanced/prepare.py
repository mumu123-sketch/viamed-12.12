"""Freeze v3 while retaining the complete v2 patient schedule and KL anchors."""
from experiment import ROOT,HERE,OUT,read,save,sha

def main():
    assert not OUT.exists()
    old=ROOT/'outputs/viamed_single_recovery_credit_v2_fix1'
    OUT.mkdir(mode=0o700)
    for name in ('schedule.json','states.json','task_manifest.json','evaluation_source_release.json','source_comparison.json'):
        (OUT/name).write_bytes((old/name).read_bytes())
    release=read(old/'release.json')
    release['source']={str(p):sha(p) for p in HERE.glob('*.py')}
    release['parent_release_sha256']=sha(old/'release.json')
    release['changes']['credit_v3']='mandatory competing laboratory judgments in both directions; qualified finish versus erroneous reversal; ordinary judgment/plan/finish landmarks; compulsory plan after assessment repair; max4 states and3 pairs,normalized originalweight'
    release['changes']['schedule_v3']='all128 patient identities/order,branches,prefixes and KL anchors unchanged from v2fix1'
    release['acceptance_targets']={'clean_minimum':253,'single_recovery_minimum':455,'both_same_checkpoint':True,'development_targets_not_guarantees':True}
    save(OUT/'release.json',release)
    reference=read(old/'reference.json')
    reference['release_sha256']=sha(OUT/'release.json')
    save(OUT/'reference.json',reference)
    save(OUT/'reference_receipt.json',{'sha256':sha(OUT/'reference.json'),'original_reference_sha256':sha(old/'reference.json'),'anchors_unchanged':True})
    execution=OUT/'execution_dual_v1'
    execution.mkdir()
    save(execution/'release.json',{'source':release['source'],'training_release_sha256':sha(OUT/'release.json')})
    save(OUT/'status.json',{'stage':'PREPARED','test_used':False})
    print('PREPARED',OUT,sha(OUT/'release.json'))

if __name__=='__main__':
    main()
