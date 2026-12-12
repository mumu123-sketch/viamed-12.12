#!/usr/bin/env python3
"""Frozen text interface for process-2 SFT examples."""
from __future__ import annotations

import json


INSTRUCTION = (
    "Select the single next action for the structured clinical evidence task. "
    "Use only the visible patient evidence and policy history. "
    "Return exactly one action_id from the provided action catalog and no explanation."
)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def format_prompt(model_input: dict) -> str:
    return f"{INSTRUCTION}\nSTATE_JSON:{canonical(model_input)}\nNEXT_ACTION_ID:"


def format_target(target_action: dict) -> str:
    return target_action["action_id"]
