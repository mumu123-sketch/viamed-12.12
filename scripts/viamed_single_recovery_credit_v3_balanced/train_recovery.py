"""Only ViaMed changes; the common terminal, boundary and KL losses are reused."""
import sys
from pathlib import Path
from experiment import OUT,ROOT,train,verify
from recovery_credit import pairs,coefficients,prefixes

debt=train.load_module('frozen_debt',ROOT/'scripts/viamed_crosscomplaint_graph_credit_v1/graph_credit.py').debt

class Policy(train.engine.Policy):
    def update_with_credit(self,case,item,states,reference,method,opportunity,release):
        assert method=='viamed'
        history=item['history']
        state=(case,train.base.replay(case,history),history,item['branch'])
        result=super().update(state,'boundary',opportunity)
        anchor=states['anchor']
        scored=self.score(case,train.base.replay(case,anchor),anchor)
        common,kl=train.kl_coefficients(scored['probabilities'],scored['residual'],reference,release['kl_weight'])
        self.backward_catalog(scored,common)
        repair=item['branch'] in ('assessment_correction','disposition_correction','omitted_evidence_completion')
        candidates=prefixes(train.env,case,history,result['sampled_trajectories'],opportunity,repair)
        active=[]
        for prefix in candidates:
            node=train.base.replay(case,prefix)
            score=self.score(case,node,prefix)
            credit=train.values(train.env,case,node,score['successors'])
            comparisons=pairs(self.ids,node,score,credit,debt,train.env,case)
            if comparisons:
                active.append((prefix,score,comparisons))
        details=[]
        for prefix,score,comparisons in active:
            gradient=coefficients(score['probabilities'],comparisons,release['pair_weight']/len(active))
            self.backward_catalog(score,gradient)
            details.append({'prefix':prefix,'pairs':[[self.ids[g],self.ids[b]] for g,b in comparisons]})
        return dict(result,anchor=states['anchor_name'],kl=kl,pair_states=details,branch=item['branch'])

def run(attempt):
    verify()
    train.OUT=attempt
    train.checked_release=verify
    train.Policy=Policy
    train.run('viamed')

if __name__=='__main__':
    run(Path(sys.argv[1]))
