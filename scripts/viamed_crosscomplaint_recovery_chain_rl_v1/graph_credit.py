"""State-local graph comparisons for the serial evidence assessment task."""
import math


def stage_states(env, case, history):
    """Replay one qualified witness; each saved input stops at its own prefix."""
    node = env.initial_node()
    prefix = list(history)
    for action in prefix:
        node, _ = env.transition(case, node, action)
    states = {}
    for action in env.completion_actions(case, node):
        if action == 'A04':
            states['wait'] = list(prefix)
        elif action == 'A06':
            states['review'] = list(prefix)
        elif action in ('A08', 'A09', 'A10', 'A11', 'C08'):
            states.setdefault('update', list(prefix))
        elif action == 'A13':
            states['finish'] = list(prefix)
        node, _ = env.transition(case, node, action)
        prefix.append(action)
    assert env.qualified(case, node)
    return states


def action_pairs(ids, node, scored, credit, stage=None):
    probabilities, labels, successors = (scored[k] for k in ('probabilities', 'labels', 'successors'))
    positive = [i for i, q in enumerate(credit) if q > 0 and labels[i] == 'preserving']
    if stage == 'wait':
        positive = [i for i in positive if successors[i].phase > node.phase]
    elif stage == 'review':
        positive = [i for i in positive if successors[i].reviewed & 2 and not node.reviewed & 2]
    elif stage == 'update':
        positive = [i for i in positive if (successors[i].assessment != node.assessment
                    or successors[i].disposition != node.disposition
                    or successors[i].assessment_before_disposition != node.assessment_before_disposition)]
    elif stage == 'finish':
        positive = [i for i in positive if successors[i].terminal == 'qualified']
    if not positive:
        return []
    good = max(positive, key=lambda i: (credit[i], probabilities[i], -i))
    negative = [i for i, q in enumerate(credit) if q == 0 and
                (labels[i] in ('unavailable', 'destroying') or successors[i] == node)]
    if not negative:
        return []
    bad = max(negative, key=lambda i: (probabilities[i], -i))
    pairs = [(good, bad)]
    advance = ids.index('A04')
    if labels[advance] == 'unavailable' and advance != bad:
        pairs.append((good, advance))
    return pairs


def pair_coefficients(probabilities, pairs, weight):
    coefficients = [0.] * len(probabilities)
    for good, bad in pairs:
        p, n = probabilities[good], probabilities[bad]
        assert p > 0 and n > 0 and math.isfinite(p + n)
        delta = weight / len(pairs) * n / (p + n)
        coefficients[good] -= delta
        coefficients[bad] += delta
    return coefficients
