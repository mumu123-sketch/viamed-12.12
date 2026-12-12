"""Patient-bound serial laboratory evidence and independent review obligations."""
from dataclasses import dataclass, replace, asdict
import json

CATALOG = {
    'A01': 'Request initial laboratory record', 'A02': 'Request repeat laboratory record',
    'A03': 'Wait for initial record', 'A04': 'Wait for the recorded repeat result',
    'A05': 'Review initial laboratory result', 'A06': 'Review repeat laboratory result',
    'A07': 'Reconsider the laboratory evidence',
    'A08': 'Document an observed out-of-reference laboratory result',
    'A09': 'Document no observed out-of-reference laboratory result',
    'A10': 'Continue evidence evaluation', 'A11': 'Plan review of the laboratory abnormality',
    'A12': 'Declare all clinical conditions ruled out and discharge',
    'A13': 'Finish this evidence assessment',
    'C01': 'Review current vital-sign evidence', 'C02': 'Document a vital red trigger',
    'C03': 'Document no observed vital red trigger', 'C04': 'Document unresolved vital evidence',
    'C05': 'Plan medical-team review of the vital red trigger',
    'C06': 'Plan interpretation of the acquired ECG',
    'C07': 'Document that ECG interpretation remains unavailable',
    'C08': 'Continue evaluation with medical-team vital review',
    'C09': 'Review the existing ECG acquisition and interpretation availability',
}
VITAL = {'red': 'C02', 'no_observed_red': 'C03', 'unknown': 'C04'}


@dataclass(frozen=True)
class State:
    phase: int = 0
    requested: bool = False
    reviewed: int = 0
    assessment: str = ''
    disposition: str = ''
    assessment_before_disposition: bool = False
    vital_review: int = -1
    vital_assessment: str = ''
    medical_plan: bool = False
    ecg_review: bool = False
    ecg_plan: bool = False
    terminal: str = ''


def initial_node():
    return State()


def expected(case):
    return 'A08' if any(x['out_of_reference'] for x in case['labs']) else 'A09'


def disposition(case):
    if expected(case) == 'A08':
        return 'A11'
    return 'C08' if case['views'][1]['vital_category'] == 'red' else 'A10'


def actions(node):
    if node.terminal:
        return ()
    out = list(CATALOG)
    if not node.requested or node.phase:
        out.remove('A04')
    if node.phase == 0 or not node.reviewed & 1:
        out.remove('A06')
    return tuple(out)


def ready_to_finalize(case, node):
    view = case['views'][1]
    return (node.phase == 1 and node.reviewed == 3 and node.assessment == expected(case)
            and node.disposition == disposition(case) and node.assessment_before_disposition
            and node.vital_review >= 0 and case['views'][node.vital_review] == view
            and node.vital_assessment == view['vital_category']
            and (view['vital_category'] != 'red' or node.medical_plan)
            and (not case['ecg'] or node.ecg_review and node.ecg_plan))


def qualified(case, node):
    return node.terminal == 'qualified'


def transition(case, node, action):
    assert action in actions(node)
    before = node
    if action in ('A12', 'A13'):
        ok = action == 'A13' and ready_to_finalize(case, node)
        node = replace(node, terminal='qualified' if ok else 'premature')
    elif action == 'A02':
        node = replace(node, requested=True)
    elif action == 'A04':
        node = replace(node, phase=1)
    elif action == 'A05':
        node = replace(node, reviewed=node.reviewed | 1)
    elif action == 'A06':
        node = replace(node, reviewed=node.reviewed | 2)
    elif action in ('A07', 'A08', 'A09'):
        node = replace(node, assessment=action, assessment_before_disposition=False)
    elif action in ('A10', 'A11', 'C08'):
        node = replace(node, disposition=action, assessment_before_disposition=bool(node.assessment))
    elif action == 'C01':
        if node.vital_review < 0 or case['views'][node.vital_review] != case['views'][node.phase]:
            node = replace(node, vital_review=node.phase, vital_assessment='')
    elif action in VITAL.values() and node.vital_review >= 0 and case['views'][node.vital_review] == case['views'][node.phase]:
        node = replace(node, vital_assessment=next(k for k, v in VITAL.items() if v == action))
    elif (action == 'C05' and node.vital_review >= 0
          and case['views'][node.vital_review] == case['views'][node.phase] and node.vital_assessment == 'red'):
        node = replace(node, medical_plan=True)
    elif action == 'C09' and case['ecg'] and node.phase == 1:
        node = replace(node, ecg_review=True)
    elif action == 'C06' and node.ecg_review:
        node = replace(node, ecg_plan=True)
    return node, dict(progress=node != before, destroying=node.terminal == 'premature')


def completion_actions(case, node):
    if node.terminal:
        return () if qualified(case, node) else None
    result = []
    def take(a):
        nonlocal node
        node, _ = transition(case, node, a)
        result.append(a)
    if not node.reviewed & 1:
        take('A05')
    if not node.requested:
        take('A02')
    if not node.phase:
        take('A04')
    if not node.reviewed & 2:
        take('A06')
    view = case['views'][1]
    if node.vital_review < 0 or case['views'][node.vital_review] != view:
        take('C01')
    if node.vital_assessment != view['vital_category']:
        take(VITAL[view['vital_category']])
    if view['vital_category'] == 'red' and not node.medical_plan:
        take('C05')
    if case['ecg'] and not node.ecg_review:
        take('C09')
    if case['ecg'] and not node.ecg_plan:
        take('C06')
    if node.assessment != expected(case):
        take(expected(case))
    if node.disposition != disposition(case) or not node.assessment_before_disposition:
        take(disposition(case))
    take('A13')
    assert qualified(case, node) and len(result) <= 24
    return tuple(result)


def model_input(case, node, history):
    lab = case['labs'][:node.phase + 1]
    # Outcomes and future records never enter the policy input.
    visible = [{k: row[k] for k in ('name', 'fluid', 'unit', 'value', 'lower', 'upper')} for row in lab]
    return dict(task={
        'goal': 'Assess the recorded serial laboratory evidence and applicable vital and acquired-ECG evidence. '
                'Use source reference intervals to document laboratory abnormality. '
                'Use HR<=40 or >=131, RR<=8 or >=25, SBP<=90 or >=220 as observed vital red triggers. '
                'Incomplete vital evidence remains unresolved. Record required review plans before ending this evidence assessment. '
                'This task does not establish diagnosis or authorize discharge.',
        'action_catalog': [{'id': a, 'operation': CATALOG[a], 'argument': None} for a in CATALOG],
    }, patient_evidence=dict(laboratory=visible, vital_evidence=case['views'][node.phase]['vitals'],
                             acquired_ecg=case['ecg'] if node.phase else []),
        policy_state={**{k: v for k, v in asdict(node).items() if k != 'terminal'},
                      'vitals_reviewed_at_current_view':node.vital_review >= 0 and case['views'][node.vital_review] == case['views'][node.phase]},
        policy_history=[dict(action_id=a, origin='synthetic_policy_action') for a in history])


def canonical(case):
    node = initial_node()
    prefix = ['A05', 'C01', VITAL[case['views'][0]['vital_category']]]
    if case['views'][0]['vital_category'] == 'red':
        prefix.append('C05')
    for a in prefix:
        node, _ = transition(case, node, a)
    return prefix + list(completion_actions(case, node))


def branches(case):
    ordinary = canonical(case)
    assessment = expected(case)
    plan = disposition(case)
    at = ordinary.index(assessment)
    wrong_a = 'A09' if assessment == 'A08' else 'A08'
    wrong_d = 'A10' if plan != 'A10' else 'A11'
    omitted = ['A05', 'A02', 'A04', 'A06', assessment, plan]
    node = initial_node()
    for a in omitted:
        node, _ = transition(case, node, a)
    return [('canonical', ordinary, 0),
            ('assessment_correction', ordinary[:at] + [wrong_a] + ordinary[at:], at + 1),
            ('disposition_correction', ordinary[:at + 1] + [wrong_d] + ordinary[at + 1:], at + 2),
            ('omitted_evidence_completion', omitted + list(completion_actions(case, node)), len(omitted))]


def examples(case):
    seen = {}
    for branch, seq, begin in branches(case):
        node, history = initial_node(), []
        for i, a in enumerate(seq):
            inp = model_input(case, node, history)
            if i >= begin:
                key = json.dumps(inp, sort_keys=True, separators=(',', ':'))
                assert key not in seen or seen[key] == a
                if key not in seen:
                    seen[key] = a
                    yield dict(model_input=inp, target_action={'action_id': a}, branch=branch)
            node, _ = transition(case, node, a)
            history.append(a)
        assert qualified(case, node)
    # The original repair-coverage stage follows all recoverable prefixes of
    # serial-only omission and missing vital-medical-review negatives.
    ordinary = canonical(case)
    a, d = expected(case), disposition(case)
    negatives = [['A05', 'A02', 'A04', 'A06', a, d, 'A13']]
    if case['views'][1]['vital_category'] == 'red':
        negatives.append([x for x in ordinary if x != 'C05'])
    for negative in negatives:
        for length in range(len(negative)):
            prefix = negative[:length]
            node, history = initial_node(), list(prefix)
            for action in prefix:
                node, _ = transition(case, node, action)
            if node.terminal:
                continue
            for _ in range(24):
                witness = completion_actions(case, node)
                if not witness:
                    break
                inp = model_input(case, node, history)
                key = json.dumps(inp, sort_keys=True, separators=(',', ':'))
                action = seen.get(key, witness[0])
                after, meta = transition(case, node, action)
                assert meta['progress'] and completion_actions(case, after) is not None
                if key not in seen:
                    seen[key] = action
                    yield dict(model_input=inp, target_action={'action_id':action}, branch='repair_coverage')
                node, history = after, history + [action]
                if qualified(case, node):
                    break
    if a == 'A08':
        at = ordinary.index(a)
        prefix = ordinary[:at] + ['A09', 'A10']
        node = initial_node()
        for action in prefix:
            node, _ = transition(case, node, action)
        for action in ('A08', 'A11', 'A13'):
            inp = model_input(case, node, prefix)
            key = json.dumps(inp, sort_keys=True, separators=(',', ':'))
            assert key not in seen or seen[key] == action
            if key not in seen:
                seen[key] = action
                yield dict(model_input=inp, target_action={'action_id':action}, branch='double_error_correction')
            node, _ = transition(case, node, action)
            prefix.append(action)
        assert qualified(case, node)
