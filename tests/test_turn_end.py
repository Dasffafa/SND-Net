"""Tests for turn-end leaf observations, tokenizer flag, and turn_value head."""

from __future__ import annotations

import torch

from snd_net.model import ModelConfig, SNDEntityTransformer, set_turn_script_prior
from snd_net.tokenizer import collate_obs, encode_obs
from snd_net.turn_plan import beam_search_turn, select_candidate_indices


def _eff(t: int = 1, v: int = 2) -> dict:
    return {"t": t, "v": v, "kw": [], "fr": 0, "tgt": 0, "nb": 1}


def _hero() -> dict:
    return {
        "hp": 5, "max_hp": 6, "shields": 0, "poison": 0, "incoming": 0,
        "future_hp": 5, "future_dead": 0, "in_buffs": 0, "buffs": 0,
        "col": 0, "size": 1, "tier": 1, "dead": 0, "used": 0, "locked": 0,
        "can_reroll": 1, "up_idx": 0, "slot": 0, "party_size": 5,
        "is_equip_target": 0, "open_slots": 2, "eq_cnt": 0, "eq_tier": 0,
        "has_forced": 0, "is_perma": 0, "died_penalty": 0, "cantrip_up": 0,
        "regen": 0, "in_poison": 0, "future_buffs_d": 0, "stunned": 0,
        "dodge": 0, "keep_shields": 0, "back_row": 0, "cleansable": 0,
        "sides": [{**_eff(1, 2), "val": 2.0} for _ in range(6)], "traits": [],
    }


def _monster() -> dict:
    return {
        "hp": 3, "max_hp": 5, "shields": 0, "poison": 0, "dead": 0,
        "size": 1, "slot": 0, "team_size": 1, "back_row": 0, "stunned": 0,
        "imm_phys": 0, "imm_spell": 0, "trig_pip": 0, "summon_cnt": 0,
        "summon_hp": 0, "summon_sz": 0, "is_reinforcement": 0,
        "up_eff": _eff(1, 2), "up_desc": "伤害(2)", "tgt_heroes": [0],
        "sides": [{**_eff(1, 2), "val": 2.0} for _ in range(6)], "traits": [],
    }


def _obs(is_turn_end: int) -> dict:
    return {
        "phase": "TARGETING", "is_turn_end": is_turn_end,
        "level": 3, "total_levels": 20, "is_boss": 0,
        "turn": 2, "rerolls": 0, "mana": 0, "max_mana": 3,
        "dice_used": 0, "spells_used": 0, "last_pip": -1,
        "choice_style": 0, "picks_left": 0, "budget_left": 0,
        "num_future_dead": 0, "future_wipe": 0, "modifiers": [],
        "heroes": [_hero()], "monsters": [_monster()],
        "abilities": [], "options": [], "actions": [],
    }


def test_turn_end_masks_current_rolls_and_outputs_value() -> None:
    leaf = encode_obs(_obs(1))
    normal = encode_obs(_obs(0))
    assert leaf.is_turn_end is True and normal.is_turn_end is False
    # Monster current intent must be masked for post-turn leaves.
    assert leaf.mon_up_t.sum() == 0
    assert normal.mon_up_t.sum() > 0
    batch = collate_obs([leaf, normal], torch.device("cpu"))
    assert batch["is_turn_end"].tolist() == [True, False]
    model = SNDEntityTransformer(ModelConfig.cpu_test())
    out = model(batch)
    assert out["turn_value"].shape == (2,)
    assert torch.isfinite(out["turn_value"]).all()


def test_turn_script_prior_linear_formula() -> None:
    obs = _obs(1)
    batch = collate_obs([encode_obs(obs)], torch.device("cpu"))
    model = SNDEntityTransformer(ModelConfig.cpu_test())
    # hero_hp=5, hero_die_mean=2.0, monster_hp=3, monster_die_mean=2.0
    set_turn_script_prior(model, [0.1, 0.2, 0.3, 0.4], freeze=True)
    with torch.no_grad():
        value = float(model(batch)["turn_value"][0].item())
    expected = (
        0.1 * 5.0 + 0.2 * 2.0 - 0.3 * 3.0 - 0.4 * 2.0
        + 0.15 * 1.0  # hero_alive
        + 0.02 * 0.0  # shields
        - 0.02 * 0.0  # poison
        + (1.5 * 0.2) * 0.0  # mana/5 == 0
    )
    assert abs(value - expected) < 1e-5
    assert model.turn_script_w.requires_grad is False


def test_turn_script_prior_values_retained_mana_at_1_5x() -> None:
    obs = _obs(1)
    obs["mana"] = 3
    batch = collate_obs([encode_obs(obs)], torch.device("cpu"))
    model = SNDEntityTransformer(ModelConfig.cpu_test())
    set_turn_script_prior(model, [0.0, 0.2, 0.0, 0.0], freeze=True)
    with torch.no_grad():
        value = float(model(batch)["turn_value"][0].item())
    # mana/5 = 0.6, weight = 1.5*0.2 = 0.3 -> 0.18; plus hero_die_mean_sum*0.2 = 0.4; hero_alive=0.15
    expected = 0.18 + 0.4 + 0.15
    assert abs(value - expected) < 1e-5
    # Overflow above max_mana is clipped at end of turn and must not add scripted value.
    obs_over = _obs(1)
    obs_over["mana"] = 6
    obs_over["max_mana"] = 3
    batch_over = collate_obs([encode_obs(obs_over)], torch.device("cpu"))
    with torch.no_grad():
        value_over = float(model(batch_over)["turn_value"][0].item())
    assert abs(value_over - value) < 1e-5


def test_select_candidate_indices_respects_act_kind() -> None:
    import numpy as np

    logits = np.array([1.0, -5.0, 3.0, 2.0], dtype=np.float32)
    mask = np.array([True, True, True, True], dtype=bool)
    act_kind = np.array([0, 2, 0, 1], dtype=np.int64)  # END_TURN at index 1
    chosen = select_candidate_indices(logits, mask, top_k=2, include_end_turn=True, act_kind=act_kind)
    assert chosen[:2] == [2, 3]
    assert 1 in chosen


def test_beam_search_max_depth_forces_end_turn_leaf() -> None:
    root = _obs(0)
    root["actions"] = [
        {"kind": 0, "src_type": 1, "src_idx": 0, "tgt_type": 2, "tgt_idx": 0, "hit_h": [], "hit_m": [0], "preview": [0.0] * 16},
        {"kind": 2, "src_type": 0, "src_idx": 0, "tgt_type": 0, "tgt_idx": 0, "hit_h": [], "hit_m": [], "preview": [0.0] * 16},
    ]
    mid = _obs(0)
    mid["actions"] = [
        {"kind": 2, "src_type": 0, "src_idx": 0, "tgt_type": 0, "tgt_idx": 0, "hit_h": [], "hit_m": [], "preview": [0.0] * 16},
    ]
    leaf = _obs(1)

    class _FakeSearchEnv:
        def __init__(self) -> None:
            self.cleared = False

        def search_begin(self) -> int:
            return 1

        def search_expand(self, state_id: int, candidate_indices: list[int]) -> list[dict]:
            if state_id == 1:
                return [
                    {
                        "act_idx": int(i),
                        "type": "leaf" if i == 1 else "node",
                        "state_id": 2,
                        "terminal": -1 if i == 1 else 0,
                        "obs": leaf if i == 1 else mid,
                    }
                    for i in candidate_indices
                ]
            return [{"act_idx": 0, "type": "leaf", "state_id": -1, "terminal": 1, "obs": leaf}]

        def search_clear(self) -> None:
            self.cleared = True

    env = _FakeSearchEnv()
    model = SNDEntityTransformer(ModelConfig.cpu_test())
    res = beam_search_turn(env, model, torch.device("cpu"), root, beam_width=2, branch_k=2, max_depth=1)
    assert env.cleared is True
    assert res["best_action"] == 0
    assert res["best_seq"] == [0, 0]
    assert abs(float(res["teacher_probs"].sum()) - 1.0) < 1e-5
