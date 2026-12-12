"""Complete-action finite-horizon task credit; no optimizer or patient scan."""
from __future__ import annotations

from collections import Counter
import math
import random


def summarize(probabilities, residual, branches):
    """Combine all catalog branches and unscored output without renormalization."""
    if len(probabilities) != len(branches) or not probabilities:
        raise ValueError("One branch is required for each catalog action")
    if any(not math.isfinite(p) or p < 0 for p in (*probabilities, residual)):
        raise ValueError("Invalid action probability")
    if not math.isclose(math.fsum(probabilities) + residual, 1.0, abs_tol=1e-6):
        raise ValueError("Catalog plus residual must sum to one")
    value = math.fsum(p * branch["q"] for p, branch in zip(probabilities, branches))
    return {"phi_policy": value, "residual_mass": residual,
            "advantages": [branch["q"] - value for branch in branches] + [-value],
            "branches": branches}


def estimate(probabilities, residual, statuses, continue_after, samples, horizon):
    """continue_after(index, replicate, h-1) returns 'qualified' or an outcome label."""
    if len(probabilities) != len(statuses) or samples < 1 or horizon < 1:
        raise ValueError("Invalid catalog, sample count, or horizon")
    branches = []
    for index, status in enumerate(statuses):
        if status in ("qualified", "graph_unreachable", "unavailable"):
            branches.append({"status": status, "q": float(status == "qualified"),
                             "successes": 0, "samples": 0, "outcomes": {}})
            continue
        if status not in ("continue", "unknown"):
            raise ValueError("Unrecognized branch status")
        if horizon == 1:
            branches.append({"status": status, "q": 0.0, "successes": 0,
                             "samples": 0, "outcomes": {"truncated": 1}})
            continue
        outcomes = Counter(continue_after(index, rep, horizon - 1) for rep in range(samples))
        successes = outcomes["qualified"]
        branches.append({"status": status, "q": successes / samples,
                         "successes": successes, "samples": samples,
                         "outcomes": dict(outcomes),
                         "zero_kind": "sampled_zero" if successes == 0 else None})
    return summarize(probabilities, residual, branches)


def actor_surrogate(catalog_log_probs, q_values, phi_old):
    """Differentiable centered full-action surrogate; q and phi are fixed targets."""
    import torch

    if len(catalog_log_probs) != len(q_values):
        raise ValueError("Catalog log-probabilities and Q values differ")
    probabilities = torch.stack([value.exp() for value in catalog_log_probs])
    residual = 1 - probabilities.sum()
    if residual.detach().item() < -1e-5:
        raise ValueError("Catalog mass exceeds one")
    q = torch.as_tensor(q_values, dtype=probabilities.dtype, device=probabilities.device).detach()
    baseline = torch.as_tensor(phi_old, dtype=probabilities.dtype,
                               device=probabilities.device).detach()
    return -(probabilities * (q - baseline)).sum() + residual * baseline


def estimate_policy_state(model, tokenizer, case, node, history, branch, contexts,
                          config, action_ids, samples, seed):
    """Adapter to the frozen ED scorer/sampler; call only on certified train states."""
    import run_viamed_action_credit_smoke_v4 as exact
    from build_ed_chest_pain_expansion_v2 import CATALOG
    from ed_chest_pain_environment_v2 import actions, qualified

    if list(action_ids) != [item["id"] for item in CATALOG] or len(action_ids) != 22:
        raise ValueError("Branch credit requires the complete frozen 22-action catalog")
    scored = exact.score_state(model, tokenizer, case, node, history,
                               action_ids, contexts, config)
    horizon = config["shared"]["rollout_horizon"]
    statuses = []
    for label, successor in zip(scored["labels"], scored["successors"]):
        if label == "unavailable":
            statuses.append("unavailable")
        elif label in ("destroying", "already_unreachable"):
            statuses.append("graph_unreachable")
        elif successor is None:
            raise RuntimeError("Legal action has no frozen successor")
        elif qualified(case, successor):
            statuses.append("qualified")
        else:
            statuses.append("unknown" if label == "unknown" else "continue")

    def continue_after(index, replicate, remaining):
        successor = scored["successors"][index]
        if not actions(successor):
            return "no_actions"
        continuation = {**config, "shared": {**config["shared"], "rollout_horizon": remaining}}
        run = exact.sample_rollout(model, tokenizer, case, successor,
                                   list(history) + [action_ids[index]], branch,
                                   action_ids, contexts, continuation,
                                   random.Random(seed + index * 1000003 + replicate))
        return run["outcome"]

    result = estimate(scored["probabilities"], scored["residual_mass"],
                      statuses, continue_after, samples, horizon)
    result["horizon"] = horizon
    result["samples_per_continuing_action"] = samples
    result["action_ids"] = list(action_ids)
    result["history_action_ids"] = list(history)
    result["branch"] = branch
    result["policy_config"] = config
    result["continuation_seeds"] = {
        action_ids[index]: [seed + index * 1000003 + rep for rep in range(samples)]
        for index, status in enumerate(statuses)
        if status in ("continue", "unknown") and horizon > 1
    }
    return result
