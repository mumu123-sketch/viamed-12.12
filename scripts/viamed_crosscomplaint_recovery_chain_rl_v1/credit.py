"""Normalized action gradients and complete recovery-state coverage."""
import math


def normalize(probabilities):
    mass = math.fsum(probabilities)
    assert mass > 0 and all(p > 0 for p in probabilities)
    return [p / mass for p in probabilities]


def raw_coefficients(probabilities, coefficients):
    total = math.fsum(coefficients)
    return [c - p * total for p, c in zip(probabilities, coefficients)]


def kl_coefficients(probabilities, reference, weight):
    return [weight * (p-q) for p,q in zip(probabilities, reference)]


def histories(env, case, history):
    node = env.initial_node()
    for action in history:
        node, _ = env.transition(case, node, action)
    prefixes, prefix = [], list(history)
    for action in env.completion_actions(case, node):
        prefixes.append(list(prefix))
        node, _ = env.transition(case, node, action)
        prefix.append(action)
    assert env.qualified(case, node)
    return prefixes


def pairs(env, case, node, score, values):
    # Positive debt reduction; compare also with legal actions that undo obligations.
    positive = [i for i,q in enumerate(values) if q > 0 and score['labels'][i]=='preserving']
    if not positive:
        return []
    good = max(positive, key=lambda i:(values[i],score['probabilities'][i],-i))
    negative = [i for i,q in enumerate(values) if q == 0]
    if not negative:
        return []
    bad = max(negative, key=lambda i:(score['probabilities'][i],-i))
    return [(good,bad)]
