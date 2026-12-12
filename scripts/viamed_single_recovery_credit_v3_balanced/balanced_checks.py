"""Real-state direction checks, including low-probability competing judgments."""
from collections import Counter
from experiment import ROOT,OUT,read,save,train,verify
from recovery_credit import pairs,prefixes
from verify import scored,debt

def main():
    verify()
    cases={c['case_id']:c for c in train.rows(train.DATA)}
    counts=Counter()
    for i,item in enumerate(read(OUT/'schedule.json'),1):
        case=cases[item['case_id']]
        starts=prefixes(train.env,case,item['history'],[],i,item['branch'] in ('assessment_correction','disposition_correction','omitted_evidence_completion'))
        assert starts and len(starts)<=4
        for prefix in starts:
            node=train.base.replay(case,prefix)
            ids,s=scored(case,node)
            wrong='A09' if train.env.expected(case)=='A08' else 'A08'
            # A low-probability competing judgment must still be compared.
            s['probabilities']=[.04]*len(ids)
            s['probabilities'][ids.index(wrong)]=.0001
            credit=train.values(train.env,case,node,s['successors'])
            comparisons=pairs(ids,node,s,credit,debt,train.env,case)
            assert comparisons and len(comparisons)<=3
            assert all(credit[g]>0 and credit[b]==0 for g,b in comparisons)
            actions=[(ids[g],ids[b]) for g,b in comparisons]
            if node.phase==1 and node.reviewed==3 and node.assessment!=train.env.expected(case):
                assert (train.env.expected(case),wrong) in actions
                counts[train.env.expected(case)+'>wrong']+=1
            if train.env.ready_to_finalize(case,node):
                assert ('A13',wrong) in actions
                counts['finish>'+wrong]+=1
        if item['branch']=='assessment_correction':
            assert any(train.base.replay(case,p).assessment==train.env.expected(case)
                       and not train.base.replay(case,p).assessment_before_disposition for p in starts)
            counts['post_assessment_plan']+=1
        if item['branch'] in ('clean','category_control_non_elevated'):
            assert any(train.env.ready_to_finalize(case,train.base.replay(case,p)) for p in starts)
            counts['ordinary_finish_landmark']+=1
    assert counts['A09>wrong']>=24 and counts['A08>wrong']>0
    assert counts['finish>A08']>=24 and counts['finish>A09']>0
    assert counts['post_assessment_plan']==21 and counts['ordinary_finish_landmark']==67
    save(OUT/'balanced_checks.json',{'stage':'PASS','counts':dict(counts),'independent_model_review_performed':False})
    print('BALANCED_PASS',dict(counts))

if __name__=='__main__':
    main()
