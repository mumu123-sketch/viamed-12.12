"""CPU checks: exact inherited Boundary gradient, extra pair signs and coverage."""
import copy
import json
import math
from fast import ROOT, OUT, GraphPolicy, base, env, values


class Recorder(GraphPolicy):
    def __init__(self, case, history):
        self.ids=list(env.CATALOG)
        self.cache={}
        self.gradients=[]
        node=base.replay(case,history)
        paths=[['A13'],list(env.completion_actions(case,node))]*4
        self.rollouts=[]
        for path in paths:
            current=node;prefix=list(history);decisions=[];first=None
            for action in path:
                score=self.score(case,current,prefix)
                index=self.ids.index(action)
                label=score['labels'][index]
                decisions.append(dict(case=case,node=current,history=list(prefix),prompt=score['prompt'],action=action,label=label,old_log_probability=math.log(.02)))
                if label=='destroying' and first is None:first=len(decisions)
                current=score['successors'][index];prefix.append(action)
                if current.terminal:break
            outcome='qualified' if env.qualified(case,current) else 'unreachable'
            self.rollouts.append(dict(success=outcome=='qualified',outcome=outcome,branch='assessment_correction',decisions=decisions,first_irreversible_step=first))
        self.rollout_index=0

    def score(self,case,node,history):
        labels=[];successors=[]
        for action in self.ids:
            if action not in env.actions(node):labels.append('unavailable');successors.append(None)
            else:
                successor,meta=env.transition(case,node,action)
                labels.append('destroying' if meta['destroying'] else 'preserving');successors.append(successor)
        return dict(prompt=str(tuple(history)),probabilities=[.02]*22,residual=.56,labels=labels,successors=successors)

    def rollout(self,*args):
        result=self.rollouts[self.rollout_index];self.rollout_index+=1
        return result

    def backward_action(self,prompt,action,coefficient,expected_logp):
        self.gradients.append((prompt,action,coefficient,expected_logp))


def main():
    schedule=json.loads((ROOT/'outputs/viamed_crosscomplaint_graph_pair_pilot_v1/schedule.json').read_text())
    cases={c['case_id']:c for c in base.rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz')}
    item=next(x for x in schedule if x['branch']=='assessment_correction')
    case=cases[item['case_id']];history=item['history'];node=base.replay(case,history)
    state=(case,node,history,item['branch'])
    boundary=Recorder(case,history);new=Recorder(case,history)
    base.Policy.update(boundary,state,'boundary',2)
    result=new.update(state,'viamed',2)
    assert new.gradients[:len(boundary.gradients)]==boundary.gradients
    extra=new.gradients[len(boundary.gradients):]
    pair=result['pair_states'][0]['actions']
    coefficients={x[1]:x[2] for x in extra}
    assert len(extra)==2 and coefficients[pair[0]]<0<coefficients[pair[1]]
    assert result['pair_state_count']==1 and result['pair_states'][0]['role']=='start'
    current=new.score(case,node,history)
    before=values(env,case,node,current['successors'])
    hidden=copy.deepcopy(case)
    hidden['labs'][1]['out_of_reference']=not hidden['labs'][1]['out_of_reference']
    after=new.score(hidden,node,history)
    assert env.model_input(case,node,history)==env.model_input(hidden,node,history)
    assert before==values(env,hidden,node,after['successors'])
    print(json.dumps(dict(passed=True,boundary_gradient_records=len(boundary.gradients),extra_pair_records=len(extra),deduplicated_start_and_closure=True,future_lab_invariant=True)))


if __name__=='__main__':main()
