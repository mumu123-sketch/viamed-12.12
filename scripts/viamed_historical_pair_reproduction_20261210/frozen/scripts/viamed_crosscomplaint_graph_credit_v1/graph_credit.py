"""Observable outstanding obligations for the existing evidence-assessment graph."""


def debt(env, case, node):
    if node.terminal == 'qualified':
        return 0
    if node.terminal:
        return None
    initial_review = int(not node.reviewed & 1)
    if node.phase == 0:
        # The pending result and later applicable obligations do not yet have values.
        return 10 + int(not node.requested) + initial_review
    lab_review = initial_review + int(not node.reviewed & 2)
    assessment = lab_review == 0 and node.assessment == env.expected(case)
    plan = assessment and node.assessment_before_disposition and node.disposition == env.disposition(case)
    view = case['views'][node.phase]
    reviewed = node.vital_review >= 0 and case['views'][node.vital_review] == view
    vital = reviewed and node.vital_assessment == view['vital_category']
    medical = view['vital_category'] != 'red' or node.medical_plan
    ecg = int(not node.ecg_review) + int(not node.ecg_plan) if case['ecg'] else 0
    return 1 + lab_review + int(not assessment) + int(not plan) + int(not reviewed) + int(not vital) + int(not medical) + ecg


def values(env, case, node, successors, discount=.9):
    """Give positive credit to graph progress. The existing hinge prices path closure."""
    start = debt(env, case, node)
    assert start is not None and start > 0
    credit = []
    for successor in successors:
        if successor is None or successor.terminal == 'premature':
            credit.append(0.)
            continue
        # Reveal gets credit for opening access to the record, independent of its contents.
        end = start - 1 if node.phase == 0 and successor.phase == 1 else debt(env, case, successor)
        credit.append(max(0., discount**end - discount**start))
    return credit
