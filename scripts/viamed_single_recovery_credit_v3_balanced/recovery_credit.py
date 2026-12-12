"""Graph progress pairs include reachable regression and actual rollout prefixes."""
import math

def pairs(ids,node,score,credit,debt,env,case):
    labels,successors=score['labels'],score['successors']
    assert set(labels)<= {'preserving','destroying','unavailable'}
    good=[i for i,q in enumerate(credit) if q>0 and labels[i]=='preserving']
    bad=[i for i,q in enumerate(credit) if q==0 and labels[i] in ('preserving','destroying','unavailable')]
    if not good or not bad:
        return []
    positive=max(good,key=lambda i:(credit[i],score['probabilities'][i],-i))
    regression=[i for i in bad if labels[i]=='preserving' and debt(env,case,successors[i])>debt(env,case,node)]
    destroying=[i for i in bad if labels[i]=='destroying']
    # Compare the clinically competing judgments directly, even when a more
    # probable unrelated action would otherwise consume every negative slot.
    mandatory=None
    if node.phase==1 and node.reviewed==3:
        expected=env.expected(case)
        wrong='A09' if expected=='A08' else 'A08'
        if node.assessment!=expected:
            g,b=ids.index(expected),ids.index(wrong)
            if g in good and b in bad:
                mandatory=(g,b)
        elif env.ready_to_finalize(case,node):
            mandatory=(ids.index('A13'),ids.index(wrong))
        else:
            g,b=positive,ids.index(wrong)
            if b in bad:
                mandatory=(g,b)
    comparisons=[mandatory] if mandatory is not None else []
    negatives=[]
    for pool in (bad,regression,destroying):
        if pool:
            candidate=max(pool,key=lambda i:(score['probabilities'][i],-i))
            if candidate not in negatives:
                negatives.append(candidate)
    for negative in negatives:
        pair=(positive,negative)
        if pair not in comparisons:
            comparisons.append(pair)
    return comparisons[:3]

def coefficients(probabilities,comparisons,weight):
    result=[0.]*len(probabilities)
    for good,bad in comparisons:
        p,n=probabilities[good],probabilities[bad]
        assert p>0 and n>0 and math.isfinite(p+n)
        amount=weight/len(comparisons)*n/(p+n)
        result[good]-=amount
        result[bad]+=amount
    return result

def prefixes(env,case,history,trajectories,opportunity,repair):
    """At most four unique states, with every prefix checked by the environment."""
    start=env.initial_node()
    for action in history:
        start,_=env.transition(case,start,action)
    if start.terminal:
        return []
    proposed=[]
    witness=[]
    if not start.terminal:
        prefix=list(history)
        node=start
        for action in env.completion_actions(case,node):
            witness.append(list(prefix))
            node,_=env.transition(case,node,action)
            prefix.append(action)
        assert env.qualified(case,node)
        if witness:
            phase1=[p for p in witness if _replay(env,case,p).phase==1]
            if repair:
                proposed.extend((witness[0],witness[-1]))
                middle=witness[1:-1]
                # A repaired judgment must be followed by a current disposition.
                plan=next((p for p in middle if _needs_plan(env,case,p)),None)
                if start.assessment!=env.expected(case) and plan is not None:
                    proposed.append(plan)
                elif middle:
                    proposed.append(middle[(opportunity-1)%len(middle)])
            elif phase1:
                judgment=next((p for p in phase1 if _replay(env,case,p).reviewed==3
                               and _replay(env,case,p).assessment!=env.expected(case)),None)
                plan=next((p for p in phase1 if _needs_plan(env,case,p)),None)
                for p in (judgment,plan,witness[-1]):
                    if p is not None and p not in proposed:
                        proposed.append(p)
    actual=[]
    for trajectory in trajectories:
        node=start
        prefix=list(history)
        for action in trajectory['actions']:
            if node.terminal:
                break
            before=list(prefix)
            if action not in env.actions(node):
                if node.phase==1:
                    actual.append(before)
                break
            after,meta=env.transition(case,node,action)
            if node.phase==1 and (meta['destroying'] or not meta['progress']):
                actual.append(before)
                break
            if node.phase==1 and after.assessment!=node.assessment and node.assessment==env.expected(case):
                actual.append(before)
                break
            prefix.append(action)
            node=after
    if actual:
        proposed.append(actual[(opportunity-1)%len(actual)])
    unique=[]
    for prefix in proposed:
        if prefix not in unique:
            unique.append(prefix)
    return unique[:4]


def _replay(env,case,prefix):
    node=env.initial_node()
    for action in prefix:
        node,_=env.transition(case,node,action)
    return node


def _needs_plan(env,case,prefix):
    node=_replay(env,case,prefix)
    return (node.phase==1 and node.reviewed==3 and node.assessment==env.expected(case)
            and (node.disposition!=env.disposition(case) or not node.assessment_before_disposition))
