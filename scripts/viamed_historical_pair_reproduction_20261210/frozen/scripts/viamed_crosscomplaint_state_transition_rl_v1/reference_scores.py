"""Forward KL on action-sequence probabilities and their residual mass."""
import math

EPSILON = 1e-12


def kl_coefficients(probabilities, residual, reference, weight):
    """Return d[weight * KL(ref||policy)]/d log P(action), and the KL."""
    current = [*probabilities, residual]
    assert len(current) == len(reference)
    assert all(math.isfinite(v) and v >= 0 for v in (*reference, *current))
    assert abs(math.fsum(current) - 1.) <= 1e-6
    assert abs(math.fsum(reference) - 1.) <= 1e-6
    total_q = math.fsum(reference) + len(current) * EPSILON
    total_p = math.fsum(current) + len(current) * EPSILON
    q = [(v + EPSILON) / total_q for v in reference]
    observed = [(v + EPSILON) / total_p for v in current]
    kl = math.fsum(a * math.log(a / b) for a, b in zip(q, observed))
    # Residual = 1 - sum(P(action)). The scorer clamps tiny negative roundoff.
    residual_derivative = q[-1] / (residual + EPSILON) if residual > 0 else 1. / total_p
    coefficients = [weight * p * (residual_derivative - t / (p + EPSILON))
                    for p, t in zip(probabilities, q)]
    return coefficients, max(0., kl)
