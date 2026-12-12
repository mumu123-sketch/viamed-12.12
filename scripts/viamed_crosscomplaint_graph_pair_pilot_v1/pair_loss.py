"""Score-function coefficients for softplus(log P(bad) - log P(good))."""
import math


def choose_pair(ids, probabilities, labels, successors, node, credit):
    good = [i for i, q in enumerate(credit) if q > 0]
    bad = [i for i, q in enumerate(credit) if q == 0 and
           (labels[i] in ('destroying', 'unavailable') or successors[i] == node)]
    if not good or not bad:
        return None
    positive = max(good, key=lambda i: (credit[i], probabilities[i], -i))
    negative = max(bad, key=lambda i: (probabilities[i], -i))
    return positive, negative


def add_gradient(coefficients, pair, probabilities, state_weight):
    if pair is None:
        return None
    positive, negative = pair
    p, n = probabilities[positive], probabilities[negative]
    if not (p > 0 and n > 0 and math.isfinite(p+n)):
        return None
    # sigmoid(log n - log p) is stable even at the observed 1e-14 action mass.
    gradient = state_weight * (n / (p+n))
    coefficients[positive] -= gradient
    coefficients[negative] += gradient
    return gradient
