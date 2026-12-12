"""FIS-prioritized state sampling with an unbiased trajectory-sum weight.

This module does not change action credit or add a FIS penalty. It only
changes which visited pre-action state is selected for the existing update.
"""
from __future__ import annotations

import math


def _validate_rollouts(rollouts, horizon):
    if len(rollouts) < 2 or horizon < 1:
        raise ValueError("At least two rollouts and a positive horizon are required")
    indexed = []
    for trajectory, rollout in enumerate(rollouts):
        decisions = rollout.get("decisions")
        if not decisions:
            raise ValueError("Every rollout must contain decisions")
        residual = rollout.get("outcome") == "unscored_output"
        if residual != (decisions[-1].get("action") == "__RESIDUAL_OUTPUT__"):
            raise ValueError("Residual terminal decision must be recorded")
        fis = rollout.get("first_irreversible_step")
        if fis is not None:
            if type(fis) is not int or fis < 1 or fis > len(decisions):
                raise ValueError("FIS step must be a one-based decision index")
        first_destroying = next((step for step, decision in enumerate(decisions, 1)
                                 if decision.get("label") == "destroying"), None)
        if fis != first_destroying:
            raise ValueError("FIS metadata must mark the first destroying decision")
        for step, decision in enumerate(decisions):
            if step >= horizon:
                raise ValueError("Rollout decision count exceeds the frozen horizon")
            indexed.append({
                "trajectory": trajectory,
                "step": step,
                "decision": decision,
                "fis_candidate": fis is not None and step == fis - 1,
                "fis_step": fis,
            })
    if not indexed:
        raise ValueError("No visited pre-action states")
    return indexed


def select_state(rollouts, horizon, rng, *, fis_multiplier=4.0):
    """Select one state while preserving the original trajectory-sum objective.

    A FIS candidate is the pre-action state whose one-based decision index is
    first_irreversible_step. Its sampling weight is multiplied by a frozen
    fis_multiplier. The returned state_weight is 1 / (G * p_selected);
    therefore the expected update remains the uniform sum over visited states
    divided by the rollout count G.
    """
    if not math.isfinite(fis_multiplier) or fis_multiplier < 1.0:
        raise ValueError("fis_multiplier must be finite and at least one")
    indexed = _validate_rollouts(rollouts, horizon)
    has_fis = any(item["fis_candidate"] for item in indexed)
    multiplier = fis_multiplier if has_fis else 1.0
    weights = [multiplier if item["fis_candidate"] else 1.0 for item in indexed]
    total = math.fsum(weights)
    draw = rng.random()
    if not 0.0 <= draw < 1.0:
        raise ValueError("rng.random() must return a value in [0, 1)")
    threshold = draw * total
    cumulative = 0.0
    selected_index = len(indexed) - 1
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            selected_index = index
            break
    selected = indexed[selected_index]
    probability = weights[selected_index] / total
    return {
        "decision": selected["decision"],
        "trajectory": selected["trajectory"],
        "step": selected["step"],
        "remaining_horizon": horizon - selected["step"],
        "state_weight": 1.0 / (len(rollouts) * probability),
        "sampling_probability": probability,
        "sampling_weight": weights[selected_index],
        "sampling_mode": "fis_prioritized" if has_fis else "uniform_fallback",
        "fis_candidate": selected["fis_candidate"],
        "fis_first_irreversible_step": selected["fis_step"],
        "decision_count": len(indexed),
        "rollout_count": len(rollouts),
        "fis_candidate_count": sum(item["fis_candidate"] for item in indexed),
    }
