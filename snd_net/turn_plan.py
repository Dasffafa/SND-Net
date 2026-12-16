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


def _find_end_turn_idx(
    act_mask: np.ndarray,
    act_kind: np.ndarray | None = None,
) -> int | None:
    mask = np.asarray(act_mask, dtype=bool)
    if act_kind is not None:
        kind = np.asarray(act_kind, dtype=np.int64)
        hits = np.where(mask & (kind == 2))[0]
        if hits.size > 0:
            return int(hits[0])
    if mask.size > 0 and bool(mask[-1]):
        return int(mask.size - 1)
    return None


def select_candidate_indices(
    act_logits: np.ndarray,
    act_mask: np.ndarray,
    top_k: int = 4,
    include_end_turn: bool = True,
    act_kind: np.ndarray | None = None,
) -> list[int]:
    """Use the policy prior to prune legal TARGETING actions for search."""
    mask = np.asarray(act_mask, dtype=bool)
    logits = np.asarray(act_logits, dtype=np.float64)
    valid = np.where(mask & np.isfinite(logits))[0]
    if valid.size == 0:
        return []
    k = max(1, min(int(top_k), int(valid.size)))
    order = valid[np.argsort(logits[valid])[::-1]]
    chosen = [int(i) for i in order[:k]]
    if include_end_turn:
        end_idx = _find_end_turn_idx(mask, act_kind)
        if end_idx is not None and end_idx not in chosen:
            chosen.append(end_idx)
    return chosen


def policy_target_from_leaves(
    model: SNDEntityTransformer,
    device: torch.device,
    leaves: list[dict[str, Any]],
    temperature: float = 0.05,
) -> tuple[list[int], np.ndarray]:
    """Convert leaf values into a teacher action distribution (ExIt / KataGo-style)."""
    if not leaves:
        return [], np.zeros((0,), dtype=np.float32)
    scores = score_turn_leaves(model, device, leaves)
    temp = max(float(temperature), 1e-4)
    shifted = (scores - float(np.max(scores))) / temp
    probs = np.exp(shifted.astype(np.float64))
    probs = probs / max(float(probs.sum()), 1e-12)
    return [int(leaf["act_idx"]) for leaf in leaves], probs.astype(np.float32)


def _score_obs_list(
    model: SNDEntityTransformer,
    device: torch.device,
    obs_list: list[dict[str, Any]],
) -> np.ndarray:
    if not obs_list:
        return np.zeros((0,), dtype=np.float32)
    batch = collate_obs([encode_obs(o) for o in obs_list], device)
    with torch.no_grad():
        return model(batch)["turn_value"].detach().cpu().numpy().astype(np.float32)


def beam_search_turn(
    env: SNDGymEnv,
    model: SNDEntityTransformer,
    device: torch.device,
    root_obs: dict[str, Any],
    beam_width: int = 2,
    branch_k: int = 2,
    max_depth: int = 8,
    temperature: float = 0.05,
) -> dict[str, Any]:
    """Multi-step deterministic beam search over TARGETING action sequences.

    Each node keeps the model policy prior for Top-K pruning; each edge is an exact
    Java engine transition. Sequences terminate at END_TURN (or battle end), where
    the leaf observation is scored by `turn_value`. Intermediate nodes are ranked by
    the scripted state prior (plus a small log-prior term) for beam pruning only.
    """
    empty = {
        "best_action": None,
        "best_seq": [],
        "best_score": -1e9,
        "leaves": [],
        "candidate_indices": [],
        "teacher_probs": np.zeros((0,), dtype=np.float32),
    }
    root_state_id = env.search_begin()
    if root_state_id is None:
        return empty
    beam_width = max(1, int(beam_width))
    branch_k = max(1, int(branch_k))
    max_depth = max(1, int(max_depth))
    frontier = [{"state_id": root_state_id, "obs": root_obs, "seq": []}]
    leaves: list[dict[str, Any]] = []
    try:
        for _depth in range(max_depth):
            if not frontier:
                break
            requests = []
            for node in frontier:
                enc = encode_obs(node["obs"])
                batch = collate_obs([enc], device)
                with torch.no_grad():
                    logits = model(batch)["act_logits"][0].detach().cpu().numpy()
                candidates = select_candidate_indices(
                    logits, enc.act_mask, top_k=branch_k, include_end_turn=True, act_kind=enc.act_kind
                )
                if candidates:
                    requests.append((node, candidates, logits))
            if not requests:
                break
            next_frontier: list[dict[str, Any]] = []
            leaf_obs: list[dict[str, Any]] = []
            leaf_meta: list[tuple[list[int], int]] = []
            for node, candidates, logits in requests:
                results = env.search_expand(int(node["state_id"]), candidates)
                if not results:
                    continue
                # Stable per-node log-softmax for prior tie-breaking.
                finite_logits = np.where(np.isfinite(logits), logits, -1e9)
                m = float(np.max(finite_logits))
                lse = m + float(np.log(np.exp(finite_logits - m).sum()))
                for res in results:
                    act_idx = int(res["act_idx"])
                    seq = node["seq"] + [act_idx]
                    if res.get("type") == "leaf":
                        leaf_obs.append(res["obs"])
                        leaf_meta.append((seq, int(res.get("terminal", 0))))
                    else:
                        child_enc = encode_obs(res["obs"])
                        script_score = float(
                            (
                                torch.from_numpy(child_enc.turn_script_features).to(device)
                                * model.turn_script_w
                            ).sum().item()
                        )
                        log_prior = float(finite_logits[act_idx] - lse) if act_idx < len(finite_logits) else 0.0
                        next_frontier.append({
                            "state_id": int(res["state_id"]),
                            "obs": res["obs"],
                            "seq": seq,
                            "priority": script_score + 0.005 * log_prior,
                        })
            if leaf_obs:
                scores = _score_obs_list(model, device, leaf_obs)
                for sc, (seq, terminal) in zip(scores, leaf_meta):
                    val = float(sc)
                    if terminal > 0:
                        val = TERMINAL_SCORE
                    elif terminal < 0:
                        val = -TERMINAL_SCORE
                    leaves.append({"score": val, "seq": seq})
            next_frontier.sort(key=lambda n: n["priority"], reverse=True)
            frontier = next_frontier[:beam_width]
        # Force END_TURN on any frontier paths that hit max_depth without terminating.
        if frontier:
            tail_obs: list[dict[str, Any]] = []
            tail_meta: list[tuple[list[int], int]] = []
            for node in frontier:
                enc = encode_obs(node["obs"])
                end_idx = _find_end_turn_idx(enc.act_mask, enc.act_kind)
                if end_idx is None:
                    continue
                results = env.search_expand(int(node["state_id"]), [end_idx])
                for res in results:
                    if res.get("type") == "leaf":
                        tail_obs.append(res["obs"])
                        tail_meta.append((node["seq"] + [end_idx], int(res.get("terminal", 0))))
            if tail_obs:
                scores = _score_obs_list(model, device, tail_obs)
                for sc, (seq, terminal) in zip(scores, tail_meta):
                    val = float(sc)
                    if terminal > 0:
                        val = TERMINAL_SCORE
                    elif terminal < 0:
                        val = -TERMINAL_SCORE
                    leaves.append({"score": val, "seq": seq})
    finally:
        env.search_clear()

    if not leaves:
        return empty
    best_leaf = max(leaves, key=lambda l: l["score"])
    best_by_first: dict[int, float] = {}
    for leaf in leaves:
        if not leaf["seq"]:
            continue
        first = int(leaf["seq"][0])
        if first not in best_by_first or leaf["score"] > best_by_first[first]:
            best_by_first[first] = leaf["score"]
    candidate_indices = [a for a, _ in sorted(best_by_first.items(), key=lambda kv: (-kv[1], kv[0]))]
    scores = np.array([best_by_first[a] for a in candidate_indices], dtype=np.float32)
    temp = max(float(temperature), 1e-4)
    shifted = (scores - float(np.max(scores))) / temp
    probs = np.exp(shifted.astype(np.float64))
    probs = probs / max(float(probs.sum()), 1e-12)
    return {
        "best_action": int(best_leaf["seq"][0]),
        "best_seq": list(best_leaf["seq"]),
        "best_score": float(best_leaf["score"]),
        "leaves": leaves,
        "candidate_indices": candidate_indices,
        "teacher_probs": probs.astype(np.float32),
    }


def plan_turn_action(
    env: SNDGymEnv,
    model: SNDEntityTransformer,
    device: torch.device,
    candidate_indices: list[int] | None = None,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
    root_obs: dict[str, Any] | None = None,
    beam_width: int = 3,
    branch_k: int = 3,
    max_depth: int = 8,
) -> tuple[int | None, list[dict[str, Any]], np.ndarray]:
    """Choose a TARGETING action via multi-step beam search and turn-value leaves."""
    if root_obs is None:
        # Fallback for callers that did not pass root_obs: only single-step search is possible.
        leaves = env.simulate_turn_candidates(candidate_indices)
        if not leaves:
            return None, leaves, np.zeros((0,), dtype=np.float32)
        scores = score_turn_leaves(model, device, leaves)
        choice = int(np.argmax(scores))
        return int(leaves[choice]["act_idx"]), leaves, scores
    result = beam_search_turn(
        env, model, device, root_obs,
        beam_width=beam_width, branch_k=branch_k, max_depth=max_depth,
    )
    if result["best_action"] is None:
        return None, [], np.zeros((0,), dtype=np.float32)
    cand = result["candidate_indices"]
    probs = result["teacher_probs"]
    if stochastic:
        generator = rng if rng is not None else np.random.default_rng()
        choice = int(generator.choice(len(cand), p=probs / max(float(probs.sum()), 1e-12)))
        action = int(cand[choice])
    else:
        action = int(result["best_action"])
    leaves_out = [{"act_idx": int(a), "obs": None, "terminal": 0} for a in cand]
    return action, leaves_out, probs
