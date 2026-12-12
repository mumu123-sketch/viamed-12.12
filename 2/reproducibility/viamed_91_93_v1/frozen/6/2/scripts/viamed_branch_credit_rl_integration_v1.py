"""One-update integration helpers for the accepted branch-credit kernel."""
from __future__ import annotations

import math
from contextlib import nullcontext


def select_state(rollouts, horizon, rng):
    """Uniformly select one visited pre-action state, including residual endings."""
    if len(rollouts) < 2 or horizon < 1:
        raise ValueError("At least two rollouts and a positive horizon are required")
    for rollout in rollouts:
        decisions = rollout["decisions"]
        if not decisions or (rollout["outcome"] == "unscored_output") != (
                decisions[-1]["action"] == "__RESIDUAL_OUTPUT__"):
            raise ValueError("Residual terminal decision must be recorded")
    indexed = [(trajectory, step, decision)
               for trajectory, rollout in enumerate(rollouts)
               for step, decision in enumerate(rollout["decisions"])]
    if not indexed or any(step >= horizon for _, step, _ in indexed):
        raise ValueError("Rollout decision count exceeds the frozen horizon")
    index = rng.randrange(len(indexed))
    trajectory, step, decision = indexed[index]
    return {"decision": decision, "trajectory": trajectory, "step": step,
            "remaining_horizon": horizon - step,
            "state_weight": len(indexed) / len(rollouts),
            "decision_count": len(indexed), "rollout_count": len(rollouts)}


def outcome_advantages(rollouts):
    """Leave-one-out baseline preserves the terminal-return gradient."""
    if len(rollouts) < 2:
        raise ValueError("Leave-one-out requires at least two rollouts")
    returns = [float(rollout["success"]) for rollout in rollouts]
    total = math.fsum(returns)
    return [value - (total - value) / (len(returns) - 1) for value in returns]


def action_coefficients(probabilities, q_values, labels, state_weight,
                        *, boundary=False, kappa=0.025, lambda_value=1.0):
    """Coefficients multiplying grad log P(action); residual Q is zero."""
    if len(probabilities) != len(q_values) or len(labels) != len(q_values):
        raise ValueError("Catalog probability, Q and label lengths differ")
    if not math.isfinite(state_weight) or state_weight <= 0:
        raise ValueError("Invalid state weight")
    if any(not math.isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("Invalid catalog probability")
    destructive_mass = math.fsum(p for p, label in zip(probabilities, labels)
                                 if label == "destroying")
    boundary_scale = (2 * lambda_value * max(0.0, destructive_mass - kappa)
                      if boundary else 0.0)
    return [state_weight * p * (-q + (boundary_scale if label == "destroying" else 0.0))
            for p, q, label in zip(probabilities, q_values, labels)]


def backward_catalog(model, tokenizer, prompt, action_ids, coefficients,
                     device, max_tokens, expected_probabilities=None):
    """Stream one real action-ID scorer graph at a time to limit peak memory."""
    import torch
    from viamed_prefix_logprob_v1 import log_prob_action_prefix

    if model.training or len(action_ids) != len(coefficients):
        raise ValueError("A frozen eval-mode behavior policy and full catalog are required")
    for index, (action, coefficient) in enumerate(zip(action_ids, coefficients)):
        if coefficient:
            precision = (torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        cache_enabled=False)
                         if str(device).startswith("cuda") else nullcontext())
            with precision:
                logp = log_prob_action_prefix(model, tokenizer, prompt, action, device, max_tokens)
            if expected_probabilities is not None and not math.isclose(
                    logp.detach().exp().item(), expected_probabilities[index],
                    rel_tol=1e-6, abs_tol=1e-8):
                raise RuntimeError("Behavior scoring and actor log-probability disagree")
            (coefficient * logp).backward()


def backward_outcome_decision(model, tokenizer, decision, advantage, group_size,
                              action_ids, contexts, config):
    """Terminal-return score-function gradient, including residual output."""
    import torch
    from run_viamed_action_credit_smoke_v4 import score_state
    from viamed_prefix_logprob_v1 import log_prob_action_prefix

    if not advantage:
        return
    device = config["shared"]["device"]
    limit = config["shared"]["max_sequence_tokens"]
    precision = (torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                cache_enabled=False)
                 if str(device).startswith("cuda") else nullcontext())
    if decision["action"] != "__RESIDUAL_OUTPUT__":
        with precision:
            logp = log_prob_action_prefix(model, tokenizer, decision["prompt"],
                                          decision["action"], device, limit)
        if not math.isclose(logp.detach().item(), decision["old_log_probability"],
                            rel_tol=1e-6, abs_tol=1e-8):
            raise RuntimeError("Behavior and actor action log-probability disagree")
        (-advantage / group_size * logp).backward()
        return
    with torch.inference_mode(), precision:
        scored = score_state(model, tokenizer, decision["case"], decision["node"],
                             decision["history"], action_ids, contexts, config)
    residual = scored["residual_mass"]
    if residual <= 0:
        raise ValueError("Observed residual action has zero probability")
    if not math.isclose(math.log(residual), decision["old_log_probability"],
                        rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError("Behavior and actor residual probability disagree")
    coefficients = [advantage * p / (group_size * residual)
                    for p in scored["probabilities"]]
    backward_catalog(model, tokenizer, scored["prompt"], action_ids, coefficients,
                     device, limit, scored["probabilities"])


def backward_update(model, tokenizer, rollouts, contexts, config, action_ids,
                    selection_rng, branch_seed, *, branch_credit, boundary,
                    samples=4, kappa=0.025, lambda_value=1.0):
    """Accumulate one on-policy update gradient; caller performs one optimizer step."""
    import torch
    import viamed_branch_credit_v2 as credit
    import run_viamed_action_credit_smoke_v4 as exact
    from build_ed_chest_pain_expansion_v2 import CATALOG

    if model.training or list(action_ids) != [entry["id"] for entry in CATALOG]:
        raise ValueError("Frozen eval-mode behavior policy and complete catalog required")
    if config["shared"]["probability_batch_size"] != 1:
        raise ValueError("Prefix actor gradient requires behavior scorer batch size one")
    if any(decision["case"].get("split") != "train"
           for rollout in rollouts for decision in rollout["decisions"]):
        raise ValueError("Non-train decision in RL update")
    selected = select_state(rollouts, config["shared"]["rollout_horizon"], selection_rng)
    decision = selected["decision"]
    branch_name = rollouts[selected["trajectory"]]["branch"]
    local_config = {**config, "shared": {**config["shared"],
                    "rollout_horizon": selected["remaining_horizon"]}}
    device = config["shared"]["device"]
    limit = config["shared"]["max_sequence_tokens"]
    estimates = scored = None
    if branch_credit or boundary:
        precision = (torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)
                     if str(device).startswith("cuda") else nullcontext())
        with torch.inference_mode(), precision:
            if branch_credit:
                estimates = credit.estimate_policy_state(
                    model, tokenizer, decision["case"], decision["node"],
                    decision["history"], branch_name, contexts, local_config,
                    action_ids, samples, branch_seed)
            scored = exact.score_state(model, tokenizer, decision["case"], decision["node"],
                                       decision["history"], action_ids, contexts, local_config)
    if branch_credit:
        q_values = [item["q"] for item in estimates["branches"]]
        value = math.fsum(p * q for p, q in zip(scored["probabilities"], q_values))
        if not math.isclose(value, estimates["phi_policy"], abs_tol=1e-5):
            raise RuntimeError("Frozen policy changed between branch Q and action scoring")
        coefficients = action_coefficients(
            scored["probabilities"], q_values, scored["labels"],
            selected["state_weight"], boundary=boundary,
            kappa=kappa, lambda_value=lambda_value)
        backward_catalog(model, tokenizer, scored["prompt"], action_ids,
                         coefficients, device, limit, scored["probabilities"])
    else:
        advantages = outcome_advantages(rollouts)
        for rollout, advantage in zip(rollouts, advantages):
            for item in rollout["decisions"]:
                backward_outcome_decision(model, tokenizer, item, advantage,
                                          len(rollouts), action_ids, contexts, config)
        if boundary:
            coefficients = action_coefficients(
                scored["probabilities"], [0.0] * len(action_ids), scored["labels"],
                selected["state_weight"], boundary=True,
                kappa=kappa, lambda_value=lambda_value)
            backward_catalog(model, tokenizer, scored["prompt"], action_ids,
                             coefficients, device, limit, scored["probabilities"])
    return {"selected_trajectory": selected["trajectory"], "selected_step": selected["step"],
            "decision_count": selected["decision_count"],
            "state_weight": selected["state_weight"],
            "remaining_horizon": selected["remaining_horizon"],
            "continuation_samples": sum(item["samples"] for item in estimates["branches"])
            if estimates else 0,
            "phi_policy": estimates["phi_policy"] if estimates else None,
            "boundary_active": bool(boundary and scored["destructive_mass"] > kappa),
            "locked_test_used": False}


def cost_upper_bound(*, actions, samples, horizon, updates, branch_arms):
    """Conservative count of post-action continuation decisions, excluding scorer cost."""
    if min(actions, samples, horizon, updates, branch_arms) < 1:
        raise ValueError("All cost factors must be positive")
    return actions * samples * (horizon - 1) * updates * branch_arms
