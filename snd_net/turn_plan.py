"""Turn-end lookahead planner: simulate TARGETING candidates to the end of the turn
(including the deterministic enemy response) and rank leaves with the turn-value head.

No intermediate action is valued by the network: Java rolls out each candidate to the
post-enemy-turn, pre-next-roll leaf state, and Python scores only those leaf states.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from snd_net.env import SNDGymEnv
from snd_net.model import SNDEntityTransformer
from snd_net.tokenizer import collate_obs, encode_obs


TERMINAL_SCORE = 50.0


def score_turn_leaves(
    model: SNDEntityTransformer,
    device: torch.device,
    leaves: list[dict[str, Any]],
) -> np.ndarray:
    """Score leaf observations with `model`'s turn_value head; terminal leaves are fixed."""
    if not leaves:
        return np.zeros((0,), dtype=np.float32)
    encs = [encode_obs(leaf["obs"]) for leaf in leaves]
    batch = collate_obs(encs, device)
    with torch.no_grad():
        out = model(batch)
        scores = out["turn_value"].detach().cpu().numpy().astype(np.float32)
    for i, leaf in enumerate(leaves):
        terminal = int(leaf.get("terminal", 0))
        if terminal > 0:
            scores[i] = TERMINAL_SCORE
        elif terminal < 0:
            scores[i] = -TERMINAL_SCORE
    return scores


def plan_turn_action(
    env: SNDGymEnv,
    model: SNDEntityTransformer,
    device: torch.device,
    candidate_indices: list[int] | None = None,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[int | None, list[dict[str, Any]], np.ndarray]:
    """Choose the first TARGETING action by evaluating deterministic turn-end leaves."""
    leaves = env.simulate_turn_candidates(candidate_indices)
    if not leaves:
        return None, leaves, np.zeros((0,), dtype=np.float32)
    scores = score_turn_leaves(model, device, leaves)
    if stochastic:
        generator = rng if rng is not None else np.random.default_rng()
        temp = 0.5
        logits = scores / temp
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs = probs / probs.sum()
        choice = int(generator.choice(len(leaves), p=probs))
    else:
        choice = int(np.argmax(scores))
    return int(leaves[choice]["act_idx"]), leaves, scores
