"""Check regression credit, correct finishing, branch coverage and fixed anchors."""
import math
from experiment import OUT,ROOT,read,verify,train
from recovery_credit import pairs,coefficients,prefixes

debt=train.load_module('verification_debt',ROOT/'scripts/viamed_crosscomplaint_graph_credit_v1/graph_credit.py').debt

def scored(case,node):
    successors=[]
    labels=[]
    ids=list(train.env.CATALOG)
    for action in ids:
        if action not in train.env.actions(node):
            successors.append(None)
            labels.append('unavailable')
        else:
            after,meta=train.env.transition(case,node,action)
            successors.append(after)
            labels.append('destroying' if meta['destroying'] else 'preserving')
    probabilities=[.01]*len(ids)
    wrong='A09' if train.env.expected(case)=='A08' else 'A08'
    probabilities[ids.index(wrong)]=.5
    return ids,dict(labels=labels,successors=successors,probabilities=probabilities)

def main():
    release,_=verify()
    cases={case['case_id']:case for case in train.rows(train.DATA)}
    schedule=read(OUT/'schedule.json')
    states=read(OUT/'states.json')
    original=read(ROOT/'outputs/viamed_historical_pair_reproduction_20261210/states.json')
    assert states==original
    assert [x['case_id'] for x in schedule]==[x['case_id'] for x in read(ROOT/'outputs/viamed_historical_pair_reproduction_20261210/schedule.json')]
    checked=0
    for index,item in enumerate(schedule,1):
        if item['branch'] not in ('assessment_correction','disposition_correction','omitted_evidence_completion'):
            continue
        case=cases[item['case_id']]
        nodes=prefixes(train.env,case,item['history'],[],index,True)
        assert 1<=len(nodes)<=4 and len({tuple(p) for p in nodes})==len(nodes)
        for prefix in nodes:
            node=train.base.replay(case,prefix)
            ids,score=scored(case,node)
            values=train.values(train.env,case,node,score['successors'])
            comparisons=pairs(ids,node,score,values,debt,train.env,case)
            assert comparisons and len(comparisons)<=3
            assert all(values[g]>0 and values[b]==0 for g,b in comparisons)
            gradient=coefficients(score['probabilities'],comparisons,.1)
            assert abs(sum(gradient))<1e-12
            def loss(probabilities):
                return sum(-.1/len(comparisons)*math.log(probabilities[g]/(probabilities[g]+probabilities[b])) for g,b in comparisons)
            for j,expected in enumerate(gradient):
                upper=list(score['probabilities']);lower=list(upper)
                upper[j]*=math.exp(1e-5);lower[j]*=math.exp(-1e-5)
                assert abs((loss(upper)-loss(lower))/2e-5-expected)<1e-9
            if train.env.ready_to_finalize(case,node):
                assert all(ids[g]=='A13' for g,b in comparisons)
                wrong='A09' if train.env.expected(case)=='A08' else 'A08'
                assert any(ids[b]==wrong for g,b in comparisons)
            checked+=1
        trajectory={'actions':['A13'],'outcome':'unreachable','first_irreversible_step':1}
        observed=prefixes(train.env,case,item['history'],[trajectory],index,True)
        assert item['history'] in observed
    from train_recovery import Policy
    assert Policy.__mro__[1] is train.engine.Policy
    assert release['learning_rate']==1e-6 and release['kl_weight']==.02 and release['pair_weight']==.1
    print('PASS',checked,'real-training prefix checks; regression/finalization/finite-difference/actual-prefix/fixed-anchor checks')

if __name__=='__main__':
    main()
