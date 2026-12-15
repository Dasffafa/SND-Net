"""Observation tokenizer & batch collator for SND-Net Entity Transformer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


PHASES = ("ROLLING", "TARGETING", "LEVEL_END_HERO", "LEVEL_END_ITEM", "PARTY_SELECT", "EQUIP_PHASE")
PHASE_TO_ID = {p: i for i, p in enumerate(PHASES)}

# Token types in the unified entity table
TOK_PAD = 0
TOK_GLOBAL = 1
TOK_HERO = 2
TOK_MONSTER = 3
TOK_ABILITY = 4
TOK_OPTION = 5

NUM_GLOBAL_SCALARS = 17
NUM_HERO_SCALARS = 28
NUM_MONSTER_SCALARS = 19
NUM_ABILITY_SCALARS = 18
NUM_OPTION_SCALARS = 8
NUM_OPT_DETAIL_SCALARS = 14
NUM_ACT_PREVIEW = 16
NUM_TACTIC_COST_TYPES = 13

MAX_SIDES = 6
MAX_KW = 8
MAX_TRAITS = 12
MAX_MODS = 16
MAX_COST_HEROES = 6
MAX_ACT_TGTS = 8
MAX_MON_TGTS = 6
MAX_OPT_MODS = 8


# 线性截断归一化：保留小整数精确等距与可加减性，同时防止极端指数值打爆梯度
def norm_lin(x: float, scale: float, lo: float = 0.0, hi: float = 100.0) -> float:
    v = float(x)
    if v < lo:
        v = lo
    elif v > hi:
        v = hi
    return v / scale


@dataclass
class EncodedObs:
    """Single-step encoded observation ready for batch collation."""

    phase_id: int
    tok_type: np.ndarray        # [T]
    tok_mask: np.ndarray        # [T] bool
    global_vec: np.ndarray      # [NUM_GLOBAL_SCALARS]
    mod_ids: np.ndarray         # [MAX_MODS]
    mod_mask: np.ndarray        # [MAX_MODS] bool

    # Per-token index into type-specific tables (-1 if not that type)
    hero_scalars: np.ndarray    # [T, NUM_HERO_SCALARS]
    hero_col: np.ndarray        # [T]
    hero_size: np.ndarray       # [T]
    hero_up_idx: np.ndarray     # [T]
    hero_sides_t: np.ndarray    # [T, 6]
    hero_sides_v: np.ndarray    # [T, 6]
    hero_sides_fr: np.ndarray   # [T, 6]
    hero_sides_tgt: np.ndarray  # [T, 6]
    hero_sides_orig_t: np.ndarray  # [T, 6]
    hero_sides_orig_v: np.ndarray  # [T, 6]
    hero_sides_base_val: np.ndarray  # [T, 6]
    hero_sides_kw: np.ndarray   # [T, 6, MAX_KW]
    hero_sides_kw_mask: np.ndarray  # [T, 6, MAX_KW] bool
    hero_traits: np.ndarray     # [T, MAX_TRAITS]
    hero_trait_vals: np.ndarray # [T, MAX_TRAITS, 4]
    hero_trait_mask: np.ndarray # [T, MAX_TRAITS] bool

    mon_scalars: np.ndarray     # [T, NUM_MONSTER_SCALARS]
    mon_size: np.ndarray        # [T]
    mon_up_t: np.ndarray        # [T]
    mon_up_v: np.ndarray        # [T]
    mon_up_fr: np.ndarray       # [T]
    mon_up_tgt: np.ndarray      # [T]
    mon_up_kw: np.ndarray       # [T, MAX_KW]
    mon_up_kw_mask: np.ndarray  # [T, MAX_KW] bool
    mon_tgt_toks: np.ndarray    # [T, MAX_MON_TGTS]
    mon_tgt_mask: np.ndarray    # [T, MAX_MON_TGTS] bool
    mon_traits: np.ndarray      # [T, MAX_TRAITS]
    mon_trait_vals: np.ndarray  # [T, MAX_TRAITS, 4]
    mon_trait_mask: np.ndarray  # [T, MAX_TRAITS] bool

    ab_scalars: np.ndarray      # [T, NUM_ABILITY_SCALARS]
    ab_t: np.ndarray            # [T]
    ab_v: np.ndarray            # [T]
    ab_fr: np.ndarray           # [T]
    ab_tgt: np.ndarray          # [T]
    ab_kw: np.ndarray           # [T, MAX_KW]
    ab_kw_mask: np.ndarray      # [T, MAX_KW] bool
    ab_or_f_t: np.ndarray       # [T]
    ab_or_f_v: np.ndarray       # [T]
    ab_or_f_fr: np.ndarray      # [T]
    ab_or_f_tgt: np.ndarray     # [T]
    ab_or_f_kw: np.ndarray      # [T, MAX_KW]
    ab_or_f_kw_mask: np.ndarray # [T, MAX_KW] bool
    ab_or_t_t: np.ndarray       # [T]
    ab_or_t_v: np.ndarray       # [T]
    ab_or_t_fr: np.ndarray      # [T]
    ab_or_t_tgt: np.ndarray     # [T]
    ab_or_t_kw: np.ndarray      # [T, MAX_KW]
    ab_or_t_kw_mask: np.ndarray # [T, MAX_KW] bool
    ab_bonus_t: np.ndarray      # [T]
    ab_bonus_v: np.ndarray      # [T]
    ab_bonus_fr: np.ndarray     # [T]
    ab_bonus_tgt: np.ndarray    # [T]
    ab_bonus_kw: np.ndarray     # [T, MAX_KW]
    ab_bonus_kw_mask: np.ndarray  # [T, MAX_KW] bool
    ab_cost_toks: np.ndarray    # [T, MAX_COST_HEROES]
    ab_cost_mask: np.ndarray    # [T, MAX_COST_HEROES] bool

    opt_scalars: np.ndarray     # [T, NUM_OPTION_SCALARS]
    opt_col: np.ndarray         # [T]
    opt_hero_tok: np.ndarray    # [T] token index of hero if EQUIP_ITEM else 0
    opt_detail_scalars: np.ndarray  # [T, NUM_OPT_DETAIL_SCALARS]
    opt_ctype: np.ndarray           # [T]
    opt_mod_side_mask: np.ndarray   # [T, 6] float32 (which hero sides this item modifies)
    opt_sides_t: np.ndarray         # [T, 6]
    opt_sides_v: np.ndarray         # [T, 6]
    opt_sides_fr: np.ndarray        # [T, 6]
    opt_sides_tgt: np.ndarray       # [T, 6]
    opt_sides_kw: np.ndarray        # [T, 6, MAX_KW]
    opt_sides_kw_mask: np.ndarray   # [T, 6, MAX_KW] bool
    opt_traits: np.ndarray          # [T, MAX_TRAITS]
    opt_trait_vals: np.ndarray      # [T, MAX_TRAITS, 4]
    opt_trait_mask: np.ndarray      # [T, MAX_TRAITS] bool
    opt_kw: np.ndarray              # [T, MAX_KW]
    opt_kw_mask: np.ndarray         # [T, MAX_KW] bool
    opt_mods: np.ndarray            # [T, MAX_OPT_MODS]
    opt_mod_mask: np.ndarray        # [T, MAX_OPT_MODS] bool
    opt_ab_t: np.ndarray            # [T]
    opt_ab_v: np.ndarray            # [T]
    opt_ab_fr: np.ndarray           # [T]
    opt_ab_tgt: np.ndarray          # [T]
    opt_ab_kw: np.ndarray           # [T, MAX_KW]
    opt_ab_kw_mask: np.ndarray      # [T, MAX_KW] bool
    opt_ab_cost: np.ndarray         # [T]
    opt_ab_tactic_costs: np.ndarray  # [T, 1 + NUM_TACTIC_COST_TYPES]

    # Action rows (for TARGETING / LEVEL_END / EQUIP_ITEM)
    act_kind: np.ndarray        # [A]
    act_src_tok: np.ndarray     # [A]
    act_src_is_hero: np.ndarray  # [A] bool (True for USE_DIE hero die actions)
    act_tgt_tok: np.ndarray     # [A]
    act_tgt_toks: np.ndarray    # [A, MAX_ACT_TGTS] all hit entity token indices (cleave/all/group/single)
    act_prior: np.ndarray       # [A]
    act_preview: np.ndarray     # [A, NUM_ACT_PREVIEW]
    act_mask: np.ndarray        # [A] bool

    # Rolling info (for ROLLING phase)
    hero_tok_indices: np.ndarray  # [H] token indices of heroes
    hero_alive_mask: np.ndarray   # [H] bool (alive heroes eligible for lock)


# 把单条 Eff 字典转为 (效果类型ID, 线性截断数值, 友方极性, 目标类型, 关键词ID与掩码)
def _fill_eff(eff: dict[str, Any] | None, kw_out: np.ndarray, kw_mask_out: np.ndarray) -> tuple[int, float, int, int]:
    if not eff:
        return 0, 0.0, 0, 0
    t = int(eff.get("t", 0))
    v = norm_lin(float(eff.get("v", 0)), 10.0, -30.0, 30.0)
    fr = int(eff.get("fr", 0))
    tgt = int(eff.get("tgt", 0)) + 1  # 0 reserved for pad
    kws = eff.get("kw", [])
    for k_i, k in enumerate(kws[:MAX_KW]):
        kw_out[k_i] = int(k) + 1  # 0 reserved for pad
        kw_mask_out[k_i] = True
    return t, v, fr, tgt


def _fill_traits(traits: list[Any], id_out: np.ndarray, val_out: np.ndarray, mask_out: np.ndarray) -> None:
    for tr_i, tr in enumerate(traits[:MAX_TRAITS]):
        if isinstance(tr, (list, tuple)):
            id_out[tr_i] = int(tr[0]) + 1
            has_v = float(tr[1]) if len(tr) > 1 else 0.0
            v = norm_lin(float(tr[2]), 5.0, -20.0, 20.0) if len(tr) > 2 else 0.0
            is_tmp = float(tr[3]) if len(tr) > 3 else 0.0
            turns = norm_lin(float(tr[4]), 5.0, 0.0, 20.0) if len(tr) > 4 else 0.0
            val_out[tr_i, 0] = has_v
            val_out[tr_i, 1] = v
            val_out[tr_i, 2] = is_tmp
            val_out[tr_i, 3] = turns
        else:
            id_out[tr_i] = int(tr) + 1
        mask_out[tr_i] = True


# 核心编码函数：将 JSON 局面组装为统一变长实体表，并把动作/意图索引转为实体表指针
def encode_obs(obs: dict[str, Any]) -> EncodedObs:
    phase_id = PHASE_TO_ID[obs["phase"]]
    heroes = obs.get("heroes", [])
    monsters = obs.get("monsters", [])
    abilities = obs.get("abilities", [])
    options = obs.get("options", [])
    actions = obs.get("actions", [])

    n_h = len(heroes)
    n_m = len(monsters)
    n_a = len(abilities)
    n_o = len(options)
    T = 1 + n_h + n_m + n_a + n_o

    tok_type = np.zeros(T, dtype=np.int64)
    tok_mask = np.ones(T, dtype=bool)
    tok_type[0] = TOK_GLOBAL

    h_offset = 1
    m_offset = 1 + n_h
    a_offset = m_offset + n_m
    o_offset = a_offset + n_a

    # 1. 编码全局状态与回合末死亡汇总、预留词缀
    lvl = float(obs.get("level", 1))
    tot = max(1.0, float(obs.get("total_levels", 20)))
    global_vec = np.zeros(NUM_GLOBAL_SCALARS, dtype=np.float32)
    global_vec[0] = norm_lin(lvl, 20.0, 0.0, 40.0)
    global_vec[1] = norm_lin(tot, 20.0, 1.0, 40.0)
    global_vec[2] = lvl / tot
    global_vec[3] = float(obs.get("is_boss", 0))
    if phase_id < 5:
        global_vec[4 + phase_id] = 1.0
    else:
        global_vec[13] = 1.0
    global_vec[9] = norm_lin(float(obs.get("turn", 0)), 10.0, 0.0, 30.0)
    global_vec[10] = float(obs.get("rerolls", 0)) / 2.0
    global_vec[11] = norm_lin(float(obs.get("mana", 0)), 5.0, 0.0, 20.0)
    global_vec[12] = norm_lin(float(obs.get("max_mana", 0)), 5.0, 0.0, 20.0)
    global_vec[14] = float(obs.get("any_future_dead", 0))
    global_vec[15] = float(obs.get("num_future_dead", 0)) / 5.0
    global_vec[16] = float(obs.get("future_wipe", 0))

    mod_ids = np.zeros(MAX_MODS, dtype=np.int64)
    mod_mask = np.zeros(MAX_MODS, dtype=bool)
    for i, m in enumerate(obs.get("modifiers", [])[:MAX_MODS]):
        mod_ids[i] = int(m) + 1
        mod_mask[i] = True

    # 2. 编码所有英雄（当前/未来双快照状态 + 6个骰面 + 可恢复原面 + 特质四元组）
    hero_scalars = np.zeros((T, NUM_HERO_SCALARS), dtype=np.float32)
    hero_col = np.zeros(T, dtype=np.int64)
    hero_size = np.zeros(T, dtype=np.int64)
    hero_up_idx = np.zeros(T, dtype=np.int64)
    hero_sides_t = np.zeros((T, MAX_SIDES), dtype=np.int64)
    hero_sides_v = np.zeros((T, MAX_SIDES), dtype=np.float32)
    hero_sides_fr = np.zeros((T, MAX_SIDES), dtype=np.int64)
    hero_sides_tgt = np.zeros((T, MAX_SIDES), dtype=np.int64)
    hero_sides_orig_t = np.zeros((T, MAX_SIDES), dtype=np.int64)
    hero_sides_orig_v = np.zeros((T, MAX_SIDES), dtype=np.float32)
    hero_sides_base_val = np.zeros((T, MAX_SIDES), dtype=np.float32)
    hero_sides_kw = np.zeros((T, MAX_SIDES, MAX_KW), dtype=np.int64)
    hero_sides_kw_mask = np.zeros((T, MAX_SIDES, MAX_KW), dtype=bool)
    hero_traits = np.zeros((T, MAX_TRAITS), dtype=np.int64)
    hero_trait_vals = np.zeros((T, MAX_TRAITS, 4), dtype=np.float32)
    hero_trait_mask = np.zeros((T, MAX_TRAITS), dtype=bool)

    hero_tok_indices = np.arange(h_offset, h_offset + n_h, dtype=np.int64)
    hero_alive_mask = np.zeros(n_h, dtype=bool)

    for i, h in enumerate(heroes):
        ti = h_offset + i
        tok_type[ti] = TOK_HERO
        hp = float(h["hp"])
        max_hp = max(1.0, float(h["max_hp"]))
        hero_scalars[ti, 0] = norm_lin(hp, 10.0, 0.0, 40.0)
        hero_scalars[ti, 1] = norm_lin(max_hp, 10.0, 1.0, 40.0)
        hero_scalars[ti, 2] = max(0.0, hp) / max_hp
        hero_scalars[ti, 3] = norm_lin(float(h["shields"]), 10.0, 0.0, 40.0)
        hero_scalars[ti, 4] = norm_lin(float(h["poison"]), 10.0, 0.0, 40.0)
        hero_scalars[ti, 5] = norm_lin(float(h["incoming"]), 10.0, 0.0, 40.0)
        hero_scalars[ti, 6] = norm_lin(float(h["future_hp"]), 10.0, 0.0, 40.0)
        hero_scalars[ti, 7] = float(h["future_dead"])
        hero_scalars[ti, 8] = float(h["in_buffs"])
        hero_scalars[ti, 9] = norm_lin(float(h["buffs"]), 5.0, 0.0, 20.0)
        hero_scalars[ti, 10] = float(h["tier"]) / 3.0
        hero_scalars[ti, 11] = float(h["dead"])
        hero_scalars[ti, 12] = float(h["used"])
        hero_scalars[ti, 13] = float(h["locked"])
        hero_scalars[ti, 14] = float(h.get("is_equip_target", 0))
        hero_scalars[ti, 15] = float(h.get("open_slots", 0)) / 3.0
        hero_scalars[ti, 16] = norm_lin(float(h.get("regen", 0)), 5.0, 0.0, 20.0)
        hero_scalars[ti, 17] = norm_lin(float(h.get("in_poison", 0)), 5.0, 0.0, 20.0)
        hero_scalars[ti, 18] = norm_lin(float(h.get("future_buffs_d", 0)), 5.0, -10.0, 10.0)
        hero_scalars[ti, 19] = float(h.get("stunned", 0))
        hero_scalars[ti, 20] = float(h.get("dodge", 0))
        hero_scalars[ti, 21] = float(h.get("keep_shields", 0))
        hero_scalars[ti, 22] = float(h.get("back_row", 0))
        hero_scalars[ti, 23] = float(h.get("cleansable", 0))
        hero_scalars[ti, 24] = norm_lin(float(h.get("self_dmg", 0)), 10.0, 0.0, 40.0)
        hero_scalars[ti, 25] = float(h.get("self_lethal", 0))
        up_idx = int(h.get("up_idx", 0))
        hero_up_idx[ti] = max(0, min(5, up_idx))
        hero_col[ti] = int(h["col"]) + 1
        hero_size[ti] = int(h["size"]) + 1
        hero_alive_mask[i] = (int(h["dead"]) == 0)

        for s_i, s in enumerate(h.get("sides", [])[:MAX_SIDES]):
            st, sv, sfr, stgt = _fill_eff(s, hero_sides_kw[ti, s_i], hero_sides_kw_mask[ti, s_i])
            hero_sides_t[ti, s_i] = st + 1
            hero_sides_v[ti, s_i] = sv
            hero_sides_fr[ti, s_i] = sfr
            hero_sides_tgt[ti, s_i] = stgt
            ot = int(s.get("orig_t", 0))
            ov = float(s.get("orig_v", 0))
            hero_sides_orig_t[ti, s_i] = (ot + 1) if ot > 0 or ov != 0 else 0
            hero_sides_orig_v[ti, s_i] = norm_lin(ov, 10.0, -30.0, 30.0)
            hero_sides_base_val[ti, s_i] = float(np.clip(float(s.get("val", 0.0)), -3.0, 5.0))
        _fill_traits(h.get("traits", []), hero_traits[ti], hero_trait_vals[ti], hero_trait_mask[ti])

    # 3. 编码所有敌人（免疫/锁血/召唤预览 + 当前意图 + 多目标受击英雄指针）
    mon_scalars = np.zeros((T, NUM_MONSTER_SCALARS), dtype=np.float32)
    mon_size = np.zeros(T, dtype=np.int64)
    mon_up_t = np.zeros(T, dtype=np.int64)
    mon_up_v = np.zeros(T, dtype=np.float32)
    mon_up_fr = np.zeros(T, dtype=np.int64)
    mon_up_tgt = np.zeros(T, dtype=np.int64)
    mon_up_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    mon_up_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    mon_tgt_toks = np.zeros((T, MAX_MON_TGTS), dtype=np.int64)
    mon_tgt_mask = np.zeros((T, MAX_MON_TGTS), dtype=bool)
    mon_traits = np.zeros((T, MAX_TRAITS), dtype=np.int64)
    mon_trait_vals = np.zeros((T, MAX_TRAITS, 4), dtype=np.float32)
    mon_trait_mask = np.zeros((T, MAX_TRAITS), dtype=bool)

    for i, m in enumerate(monsters):
        ti = m_offset + i
        tok_type[ti] = TOK_MONSTER
        hp = float(m["hp"])
        max_hp = max(1.0, float(m["max_hp"]))
        mon_scalars[ti, 0] = norm_lin(hp, 20.0, 0.0, 100.0)
        mon_scalars[ti, 1] = norm_lin(max_hp, 20.0, 1.0, 100.0)
        mon_scalars[ti, 2] = max(0.0, hp) / max_hp
        mon_scalars[ti, 3] = norm_lin(float(m["shields"]), 20.0, 0.0, 100.0)
        mon_scalars[ti, 4] = norm_lin(float(m["poison"]), 20.0, 0.0, 100.0)
        mon_scalars[ti, 5] = float(m["dead"])
        mon_scalars[ti, 6] = float(m["imm_phys"])
        mon_scalars[ti, 7] = float(m["imm_spell"])
        mon_scalars[ti, 8] = norm_lin(float(m["trig_pip"]), 20.0, 0.0, 100.0)
        mon_scalars[ti, 9] = norm_lin(float(m.get("total_dmg", 0)), 10.0, 0.0, 60.0)
        mon_scalars[ti, 10] = float(m.get("threatens_lethal", 0))
        mon_scalars[ti, 11] = norm_lin(float(m.get("summon_cnt", 0)), 5.0, 0.0, 10.0)
        mon_scalars[ti, 12] = norm_lin(float(m.get("summon_hp", 0)), 20.0, 0.0, 60.0)
        mon_scalars[ti, 13] = float(m.get("summon_sz", 0)) / 3.0
        mon_scalars[ti, 14] = float(m.get("is_reinforcement", 0))
        mon_scalars[ti, 15] = norm_lin(max(0.0, hp - float(m["trig_pip"])), 20.0, 0.0, 100.0)
        mon_size[ti] = int(m["size"]) + 1
        mt, mv, mfr, mtgt = _fill_eff(m.get("up_eff"), mon_up_kw[ti], mon_up_kw_mask[ti])
        mon_up_t[ti] = mt + 1
        mon_up_v[ti] = mv
        mon_up_fr[ti] = mfr
        mon_up_tgt[ti] = mtgt
        tgt_heroes = m.get("tgt_heroes")
        if tgt_heroes is None:
            th = int(m.get("tgt_hero", -1))
            tgt_heroes = [th] if th >= 0 else []
        for th_i, th in enumerate(tgt_heroes[:MAX_MON_TGTS]):
            if 0 <= int(th) < n_h:
                mon_tgt_toks[ti, th_i] = h_offset + int(th)
                mon_tgt_mask[ti, th_i] = True
        _fill_traits(m.get("traits", []), mon_traits[ti], mon_trait_vals[ti], mon_trait_mask[ti])

    # 4. 编码可用法术（含 Or 双分支与 Bonus 副效果）与战后选项
    ab_scalars = np.zeros((T, NUM_ABILITY_SCALARS), dtype=np.float32)
    ab_t = np.zeros(T, dtype=np.int64)
    ab_v = np.zeros(T, dtype=np.float32)
    ab_fr = np.zeros(T, dtype=np.int64)
    ab_tgt = np.zeros(T, dtype=np.int64)
    ab_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    ab_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    ab_or_f_t = np.zeros(T, dtype=np.int64)
    ab_or_f_v = np.zeros(T, dtype=np.float32)
    ab_or_f_fr = np.zeros(T, dtype=np.int64)
    ab_or_f_tgt = np.zeros(T, dtype=np.int64)
    ab_or_f_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    ab_or_f_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    ab_or_t_t = np.zeros(T, dtype=np.int64)
    ab_or_t_v = np.zeros(T, dtype=np.float32)
    ab_or_t_fr = np.zeros(T, dtype=np.int64)
    ab_or_t_tgt = np.zeros(T, dtype=np.int64)
    ab_or_t_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    ab_or_t_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    ab_bonus_t = np.zeros(T, dtype=np.int64)
    ab_bonus_v = np.zeros(T, dtype=np.float32)
    ab_bonus_fr = np.zeros(T, dtype=np.int64)
    ab_bonus_tgt = np.zeros(T, dtype=np.int64)
    ab_bonus_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    ab_bonus_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    ab_cost_toks = np.zeros((T, MAX_COST_HEROES), dtype=np.int64)
    ab_cost_mask = np.zeros((T, MAX_COST_HEROES), dtype=bool)

    for i, a in enumerate(abilities):
        ti = a_offset + i
        tok_type[ti] = TOK_ABILITY
        is_tac = float(a.get("is_tactic", 0))
        cost_heroes = a.get("cost_heroes", [])
        ab_scalars[ti, 0] = norm_lin(float(a["cost"]), 5.0, 0.0, 20.0)
        ab_scalars[ti, 1] = float(a["can_cast"])
        ab_scalars[ti, 2] = is_tac
        ab_scalars[ti, 3] = float(len(cost_heroes)) / 5.0
        ab_scalars[ti, 4] = 1.0 - is_tac
        t_costs = a.get("tactic_costs") or ()
        for tc_i in range(min(NUM_TACTIC_COST_TYPES, len(t_costs))):
            ab_scalars[ti, 5 + tc_i] = float(t_costs[tc_i]) / 4.0
        for ch_i, ch in enumerate(cost_heroes[:MAX_COST_HEROES]):
            if 0 <= int(ch) < n_h:
                ab_cost_toks[ti, ch_i] = h_offset + int(ch)
                ab_cost_mask[ti, ch_i] = True
        at, av, afr, atgt = _fill_eff(a.get("eff"), ab_kw[ti], ab_kw_mask[ti])
        ab_t[ti] = at + 1
        ab_v[ti] = av
        ab_fr[ti] = afr
        ab_tgt[ti] = atgt
        if a.get("or_f"):
            ot, ov, ofr, otgt = _fill_eff(a["or_f"], ab_or_f_kw[ti], ab_or_f_kw_mask[ti])
            ab_or_f_t[ti], ab_or_f_v[ti], ab_or_f_fr[ti], ab_or_f_tgt[ti] = ot + 1, ov, ofr, otgt
        if a.get("or_t"):
            ot, ov, ofr, otgt = _fill_eff(a["or_t"], ab_or_t_kw[ti], ab_or_t_kw_mask[ti])
            ab_or_t_t[ti], ab_or_t_v[ti], ab_or_t_fr[ti], ab_or_t_tgt[ti] = ot + 1, ov, ofr, otgt
        if a.get("bonus"):
            bt, bv, bfr, btgt = _fill_eff(a["bonus"], ab_bonus_kw[ti], ab_bonus_kw_mask[ti])
            ab_bonus_t[ti], ab_bonus_v[ti], ab_bonus_fr[ti], ab_bonus_tgt[ti] = bt + 1, bv, bfr, btgt

    opt_scalars = np.zeros((T, NUM_OPTION_SCALARS), dtype=np.float32)
    opt_col = np.zeros(T, dtype=np.int64)
    opt_hero_tok = np.zeros(T, dtype=np.int64)
    opt_detail_scalars = np.zeros((T, NUM_OPT_DETAIL_SCALARS), dtype=np.float32)
    opt_ctype = np.zeros(T, dtype=np.int64)
    opt_mod_side_mask = np.zeros((T, MAX_SIDES), dtype=np.float32)
    opt_sides_t = np.zeros((T, MAX_SIDES), dtype=np.int64)
    opt_sides_v = np.zeros((T, MAX_SIDES), dtype=np.float32)
    opt_sides_fr = np.zeros((T, MAX_SIDES), dtype=np.int64)
    opt_sides_tgt = np.zeros((T, MAX_SIDES), dtype=np.int64)
    opt_sides_kw = np.zeros((T, MAX_SIDES, MAX_KW), dtype=np.int64)
    opt_sides_kw_mask = np.zeros((T, MAX_SIDES, MAX_KW), dtype=bool)
    opt_traits = np.zeros((T, MAX_TRAITS), dtype=np.int64)
    opt_trait_vals = np.zeros((T, MAX_TRAITS, 4), dtype=np.float32)
    opt_trait_mask = np.zeros((T, MAX_TRAITS), dtype=bool)
    opt_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    opt_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    opt_mods = np.zeros((T, MAX_OPT_MODS), dtype=np.int64)
    opt_mod_mask = np.zeros((T, MAX_OPT_MODS), dtype=bool)
    opt_ab_t = np.zeros(T, dtype=np.int64)
    opt_ab_v = np.zeros(T, dtype=np.float32)
    opt_ab_fr = np.zeros(T, dtype=np.int64)
    opt_ab_tgt = np.zeros(T, dtype=np.int64)
    opt_ab_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    opt_ab_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    opt_ab_cost = np.zeros(T, dtype=np.float32)
    opt_ab_tactic_costs = np.zeros((T, 1 + NUM_TACTIC_COST_TYPES), dtype=np.float32)

    for i, o in enumerate(options):
        ti = o_offset + i
        tok_type[ti] = TOK_OPTION
        otype = int(o["type"])
        if 0 <= otype <= 4:
            opt_scalars[ti, otype] = 1.0
        elif otype == 5:
            opt_scalars[ti, 1] = 1.0
        opt_scalars[ti, 5] = float(o["tier"]) / 3.0
        opt_scalars[ti, 6] = float(o["slot_idx"]) / 3.0
        opt_scalars[ti, 7] = float(np.clip(float(o["prior"]), -5.0, 5.0))
        opt_col[ti] = max(0, int(o["col"]) + 1)
        h_idx = int(o["hero_idx"])
        opt_hero_tok[ti] = (h_offset + h_idx) if (0 <= h_idx < n_h) else 0
        opt_ctype[ti] = max(0, int(o.get("choosable_type", -1)) + 1)
        opt_sides = o.get("sides") or []
        opt_ab = o.get("ab")
        opt_detail_scalars[ti, 0] = float(o.get("is_potion", 0))
        opt_detail_scalars[ti, 1] = norm_lin(float(o.get("mod_tier", 0.0)), 5.0, -15.0, 15.0)
        opt_detail_scalars[ti, 2] = norm_lin(float(o.get("max_hp", 0)), 10.0, -20.0, 40.0)
        opt_detail_scalars[ti, 3] = 1.0 if opt_sides else 0.0
        opt_detail_scalars[ti, 4] = 1.0 if opt_ab else 0.0
        sub_c = o.get("sub_counts") or []
        for sc_i in range(min(9, len(sub_c))):
            val_sc = float(sub_c[sc_i])
            opt_detail_scalars[ti, 5 + sc_i] = norm_lin(val_sc, 5.0, 0.0, 20.0) if sc_i < 7 else val_sc
        msm = o.get("mod_side_mask") or ()
        for ms_i in range(min(MAX_SIDES, len(msm))):
            opt_mod_side_mask[ti, ms_i] = 1.0 if float(msm[ms_i]) > 0.0 else 0.0
        for s_i, s in enumerate(opt_sides[:MAX_SIDES]):
            if not s:
                continue
            st, sv, sfr, stgt = _fill_eff(s, opt_sides_kw[ti, s_i], opt_sides_kw_mask[ti, s_i])
            opt_sides_t[ti, s_i] = st + 1
            opt_sides_v[ti, s_i] = sv
            opt_sides_fr[ti, s_i] = sfr
            opt_sides_tgt[ti, s_i] = stgt
        _fill_traits(o.get("traits") or [], opt_traits[ti], opt_trait_vals[ti], opt_trait_mask[ti])
        for k_i, k in enumerate((o.get("kw") or [])[:MAX_KW]):
            opt_kw[ti, k_i] = int(k) + 1
            opt_kw_mask[ti, k_i] = True
        for m_i, m_id in enumerate((o.get("mods") or [])[:MAX_OPT_MODS]):
            opt_mods[ti, m_i] = int(m_id) + 1
            opt_mod_mask[ti, m_i] = True
        if opt_ab:
            at, av, afr, atgt = _fill_eff(opt_ab.get("eff"), opt_ab_kw[ti], opt_ab_kw_mask[ti])
            opt_ab_t[ti] = at + 1
            opt_ab_v[ti] = av
            opt_ab_fr[ti] = afr
            opt_ab_tgt[ti] = atgt
            opt_ab_cost[ti] = norm_lin(float(opt_ab.get("cost", 0)), 5.0, 0.0, 20.0)
            opt_ab_tactic_costs[ti, 0] = float(opt_ab.get("is_tactic", 0))
            o_t_costs = opt_ab.get("tactic_costs") or ()
            for tc_i in range(min(NUM_TACTIC_COST_TYPES, len(o_t_costs))):
                opt_ab_tactic_costs[ti, 1 + tc_i] = float(o_t_costs[tc_i]) / 4.0

    # 5. 编码合法动作指针 (src_tok, tgt_tok)、物品先验值与 1 步原生快照差分预览
    n_act = max(1, len(actions))
    act_kind = np.zeros(n_act, dtype=np.int64)
    act_src_tok = np.zeros(n_act, dtype=np.int64)
    act_src_is_hero = np.zeros(n_act, dtype=bool)
    act_tgt_tok = np.zeros(n_act, dtype=np.int64)
    act_tgt_toks = np.zeros((n_act, MAX_ACT_TGTS), dtype=np.int64)
    act_prior = np.zeros(n_act, dtype=np.float32)
    act_preview = np.zeros((n_act, NUM_ACT_PREVIEW), dtype=np.float32)
    act_mask = np.zeros(n_act, dtype=bool)

    _PREVIEW_SCALES = (10.0, 10.0, 1.0, 10.0, 10.0, 5.0, 5.0, 5.0, 10.0, 10.0, 5.0, 10.0, 5.0, 5.0, 10.0, 1.0)
    for i, act in enumerate(actions):
        act_mask[i] = True
        act_kind[i] = int(act["kind"])
        st = int(act["src_type"])
        si = int(act["src_idx"])
        if st == 1:
            act_src_tok[i] = h_offset + si
            act_src_is_hero[i] = True
        elif st == 2:
            act_src_tok[i] = a_offset + si
        elif st == 3:
            act_src_tok[i] = o_offset + si
            if si < len(options):
                act_prior[i] = float(np.clip(float(options[si]["prior"]), -2.0, 2.0))
        else:
            act_src_tok[i] = 0

        tt = int(act["tgt_type"])
        ti = int(act["tgt_idx"])
        if tt == 1 and 0 <= ti < n_h:
            act_tgt_tok[i] = h_offset + ti
        elif tt == 2 and 0 <= ti < n_m:
            act_tgt_tok[i] = m_offset + ti
        else:
            act_tgt_tok[i] = 0

        hits = [h_offset + int(hi) for hi in act.get("hit_h", ()) if 0 <= int(hi) < n_h]
        hits.extend(m_offset + int(mi) for mi in act.get("hit_m", ()) if 0 <= int(mi) < n_m)
        if not hits and act_tgt_tok[i] > 0:
            hits = [int(act_tgt_tok[i])]
        for h_i, tok_i in enumerate(hits[:MAX_ACT_TGTS]):
            act_tgt_toks[i, h_i] = tok_i

        prev = act.get("preview")
        if prev:
            for p_i in range(min(NUM_ACT_PREVIEW, len(prev))):
                sc = _PREVIEW_SCALES[p_i]
                act_preview[i, p_i] = norm_lin(float(prev[p_i]), sc, -30.0, 30.0)

    return EncodedObs(
        phase_id=phase_id,
        tok_type=tok_type,
        tok_mask=tok_mask,
        global_vec=global_vec,
        mod_ids=mod_ids,
        mod_mask=mod_mask,
        hero_scalars=hero_scalars,
        hero_col=hero_col,
        hero_size=hero_size,
        hero_up_idx=hero_up_idx,
        hero_sides_t=hero_sides_t,
        hero_sides_v=hero_sides_v,
        hero_sides_fr=hero_sides_fr,
        hero_sides_tgt=hero_sides_tgt,
        hero_sides_orig_t=hero_sides_orig_t,
        hero_sides_orig_v=hero_sides_orig_v,
        hero_sides_base_val=hero_sides_base_val,
        hero_sides_kw=hero_sides_kw,
        hero_sides_kw_mask=hero_sides_kw_mask,
        hero_traits=hero_traits,
        hero_trait_vals=hero_trait_vals,
        hero_trait_mask=hero_trait_mask,
        mon_scalars=mon_scalars,
        mon_size=mon_size,
        mon_up_t=mon_up_t,
        mon_up_v=mon_up_v,
        mon_up_fr=mon_up_fr,
        mon_up_tgt=mon_up_tgt,
        mon_up_kw=mon_up_kw,
        mon_up_kw_mask=mon_up_kw_mask,
        mon_tgt_toks=mon_tgt_toks,
        mon_tgt_mask=mon_tgt_mask,
        mon_traits=mon_traits,
        mon_trait_vals=mon_trait_vals,
        mon_trait_mask=mon_trait_mask,
        ab_scalars=ab_scalars,
        ab_t=ab_t,
        ab_v=ab_v,
        ab_fr=ab_fr,
        ab_tgt=ab_tgt,
        ab_kw=ab_kw,
        ab_kw_mask=ab_kw_mask,
        ab_or_f_t=ab_or_f_t,
        ab_or_f_v=ab_or_f_v,
        ab_or_f_fr=ab_or_f_fr,
        ab_or_f_tgt=ab_or_f_tgt,
        ab_or_f_kw=ab_or_f_kw,
        ab_or_f_kw_mask=ab_or_f_kw_mask,
        ab_or_t_t=ab_or_t_t,
        ab_or_t_v=ab_or_t_v,
        ab_or_t_fr=ab_or_t_fr,
        ab_or_t_tgt=ab_or_t_tgt,
        ab_or_t_kw=ab_or_t_kw,
        ab_or_t_kw_mask=ab_or_t_kw_mask,
        ab_bonus_t=ab_bonus_t,
        ab_bonus_v=ab_bonus_v,
        ab_bonus_fr=ab_bonus_fr,
        ab_bonus_tgt=ab_bonus_tgt,
        ab_bonus_kw=ab_bonus_kw,
        ab_bonus_kw_mask=ab_bonus_kw_mask,
        ab_cost_toks=ab_cost_toks,
        ab_cost_mask=ab_cost_mask,
        opt_scalars=opt_scalars,
        opt_col=opt_col,
        opt_hero_tok=opt_hero_tok,
        opt_detail_scalars=opt_detail_scalars,
        opt_ctype=opt_ctype,
        opt_mod_side_mask=opt_mod_side_mask,
        opt_sides_t=opt_sides_t,
        opt_sides_v=opt_sides_v,
        opt_sides_fr=opt_sides_fr,
        opt_sides_tgt=opt_sides_tgt,
        opt_sides_kw=opt_sides_kw,
        opt_sides_kw_mask=opt_sides_kw_mask,
        opt_traits=opt_traits,
        opt_trait_vals=opt_trait_vals,
        opt_trait_mask=opt_trait_mask,
        opt_kw=opt_kw,
        opt_kw_mask=opt_kw_mask,
        opt_mods=opt_mods,
        opt_mod_mask=opt_mod_mask,
        opt_ab_t=opt_ab_t,
        opt_ab_v=opt_ab_v,
        opt_ab_fr=opt_ab_fr,
        opt_ab_tgt=opt_ab_tgt,
        opt_ab_kw=opt_ab_kw,
        opt_ab_kw_mask=opt_ab_kw_mask,
        opt_ab_cost=opt_ab_cost,
        opt_ab_tactic_costs=opt_ab_tactic_costs,
        act_kind=act_kind,
        act_src_tok=act_src_tok,
        act_src_is_hero=act_src_is_hero,
        act_tgt_tok=act_tgt_tok,
        act_tgt_toks=act_tgt_toks,
        act_prior=act_prior,
        act_preview=act_preview,
        act_mask=act_mask,
        hero_tok_indices=hero_tok_indices,
        hero_alive_mask=hero_alive_mask,
    )


def collate_obs(batch: list[EncodedObs], device: torch.device) -> dict[str, torch.Tensor]:
    """Pad a list of EncodedObs into batched tensors on `device`."""
    B = len(batch)
    max_T = max(o.tok_type.shape[0] for o in batch)
    max_A = max(o.act_mask.shape[0] for o in batch)
    max_H = max(1, max(o.hero_tok_indices.shape[0] for o in batch))

    def pad_1d(arrs: list[np.ndarray], length: int, dtype: np.dtype) -> torch.Tensor:
        shape = (B, length) + arrs[0].shape[1:]
        out = np.zeros(shape, dtype=dtype)
        for i, a in enumerate(arrs):
            out[i, : a.shape[0]] = a
        return torch.from_numpy(out).to(device)

    def pad_tok(arrs: list[np.ndarray], dtype: np.dtype) -> torch.Tensor:
        shape = (B, max_T) + arrs[0].shape[1:]
        out = np.zeros(shape, dtype=dtype)
        for i, a in enumerate(arrs):
            out[i, : a.shape[0]] = a
        return torch.from_numpy(out).to(device)

    return {
        "phase_id": torch.tensor([o.phase_id for o in batch], dtype=torch.long, device=device),
        "tok_type": pad_tok([o.tok_type for o in batch], np.int64),
        "tok_mask": pad_tok([o.tok_mask for o in batch], bool),
        "global_vec": torch.from_numpy(np.stack([o.global_vec for o in batch])).to(device),
        "mod_ids": torch.from_numpy(np.stack([o.mod_ids for o in batch])).to(device),
        "mod_mask": torch.from_numpy(np.stack([o.mod_mask for o in batch])).to(device),
        "hero_scalars": pad_tok([o.hero_scalars for o in batch], np.float32),
        "hero_col": pad_tok([o.hero_col for o in batch], np.int64),
        "hero_size": pad_tok([o.hero_size for o in batch], np.int64),
        "hero_up_idx": pad_tok([o.hero_up_idx for o in batch], np.int64),
        "hero_sides_t": pad_tok([o.hero_sides_t for o in batch], np.int64),
        "hero_sides_v": pad_tok([o.hero_sides_v for o in batch], np.float32),
        "hero_sides_fr": pad_tok([o.hero_sides_fr for o in batch], np.int64),
        "hero_sides_tgt": pad_tok([o.hero_sides_tgt for o in batch], np.int64),
        "hero_sides_orig_t": pad_tok([o.hero_sides_orig_t for o in batch], np.int64),
        "hero_sides_orig_v": pad_tok([o.hero_sides_orig_v for o in batch], np.float32),
        "hero_sides_base_val": pad_tok([o.hero_sides_base_val for o in batch], np.float32),
        "hero_sides_kw": pad_tok([o.hero_sides_kw for o in batch], np.int64),
        "hero_sides_kw_mask": pad_tok([o.hero_sides_kw_mask for o in batch], bool),
        "hero_traits": pad_tok([o.hero_traits for o in batch], np.int64),
        "hero_trait_vals": pad_tok([o.hero_trait_vals for o in batch], np.float32),
        "hero_trait_mask": pad_tok([o.hero_trait_mask for o in batch], bool),
        "mon_scalars": pad_tok([o.mon_scalars for o in batch], np.float32),
        "mon_size": pad_tok([o.mon_size for o in batch], np.int64),
        "mon_up_t": pad_tok([o.mon_up_t for o in batch], np.int64),
        "mon_up_v": pad_tok([o.mon_up_v for o in batch], np.float32),
        "mon_up_fr": pad_tok([o.mon_up_fr for o in batch], np.int64),
        "mon_up_tgt": pad_tok([o.mon_up_tgt for o in batch], np.int64),
        "mon_up_kw": pad_tok([o.mon_up_kw for o in batch], np.int64),
        "mon_up_kw_mask": pad_tok([o.mon_up_kw_mask for o in batch], bool),
        "mon_tgt_toks": pad_tok([o.mon_tgt_toks for o in batch], np.int64),
        "mon_tgt_mask": pad_tok([o.mon_tgt_mask for o in batch], bool),
        "mon_traits": pad_tok([o.mon_traits for o in batch], np.int64),
        "mon_trait_vals": pad_tok([o.mon_trait_vals for o in batch], np.float32),
        "mon_trait_mask": pad_tok([o.mon_trait_mask for o in batch], bool),
        "ab_scalars": pad_tok([o.ab_scalars for o in batch], np.float32),
        "ab_t": pad_tok([o.ab_t for o in batch], np.int64),
        "ab_v": pad_tok([o.ab_v for o in batch], np.float32),
        "ab_fr": pad_tok([o.ab_fr for o in batch], np.int64),
        "ab_tgt": pad_tok([o.ab_tgt for o in batch], np.int64),
        "ab_kw": pad_tok([o.ab_kw for o in batch], np.int64),
        "ab_kw_mask": pad_tok([o.ab_kw_mask for o in batch], bool),
        "ab_or_f_t": pad_tok([o.ab_or_f_t for o in batch], np.int64),
        "ab_or_f_v": pad_tok([o.ab_or_f_v for o in batch], np.float32),
        "ab_or_f_fr": pad_tok([o.ab_or_f_fr for o in batch], np.int64),
        "ab_or_f_tgt": pad_tok([o.ab_or_f_tgt for o in batch], np.int64),
        "ab_or_f_kw": pad_tok([o.ab_or_f_kw for o in batch], np.int64),
        "ab_or_f_kw_mask": pad_tok([o.ab_or_f_kw_mask for o in batch], bool),
        "ab_or_t_t": pad_tok([o.ab_or_t_t for o in batch], np.int64),
        "ab_or_t_v": pad_tok([o.ab_or_t_v for o in batch], np.float32),
        "ab_or_t_fr": pad_tok([o.ab_or_t_fr for o in batch], np.int64),
        "ab_or_t_tgt": pad_tok([o.ab_or_t_tgt for o in batch], np.int64),
        "ab_or_t_kw": pad_tok([o.ab_or_t_kw for o in batch], np.int64),
        "ab_or_t_kw_mask": pad_tok([o.ab_or_t_kw_mask for o in batch], bool),
        "ab_bonus_t": pad_tok([o.ab_bonus_t for o in batch], np.int64),
        "ab_bonus_v": pad_tok([o.ab_bonus_v for o in batch], np.float32),
        "ab_bonus_fr": pad_tok([o.ab_bonus_fr for o in batch], np.int64),
        "ab_bonus_tgt": pad_tok([o.ab_bonus_tgt for o in batch], np.int64),
        "ab_bonus_kw": pad_tok([o.ab_bonus_kw for o in batch], np.int64),
        "ab_bonus_kw_mask": pad_tok([o.ab_bonus_kw_mask for o in batch], bool),
        "ab_cost_toks": pad_tok([o.ab_cost_toks for o in batch], np.int64),
        "ab_cost_mask": pad_tok([o.ab_cost_mask for o in batch], bool),
        "opt_scalars": pad_tok([o.opt_scalars for o in batch], np.float32),
        "opt_col": pad_tok([o.opt_col for o in batch], np.int64),
        "opt_hero_tok": pad_tok([o.opt_hero_tok for o in batch], np.int64),
        "opt_detail_scalars": pad_tok([o.opt_detail_scalars for o in batch], np.float32),
        "opt_ctype": pad_tok([o.opt_ctype for o in batch], np.int64),
        "opt_mod_side_mask": pad_tok([o.opt_mod_side_mask for o in batch], np.float32),
        "opt_sides_t": pad_tok([o.opt_sides_t for o in batch], np.int64),
        "opt_sides_v": pad_tok([o.opt_sides_v for o in batch], np.float32),
        "opt_sides_fr": pad_tok([o.opt_sides_fr for o in batch], np.int64),
        "opt_sides_tgt": pad_tok([o.opt_sides_tgt for o in batch], np.int64),
        "opt_sides_kw": pad_tok([o.opt_sides_kw for o in batch], np.int64),
        "opt_sides_kw_mask": pad_tok([o.opt_sides_kw_mask for o in batch], bool),
        "opt_traits": pad_tok([o.opt_traits for o in batch], np.int64),
        "opt_trait_vals": pad_tok([o.opt_trait_vals for o in batch], np.float32),
        "opt_trait_mask": pad_tok([o.opt_trait_mask for o in batch], bool),
        "opt_kw": pad_tok([o.opt_kw for o in batch], np.int64),
        "opt_kw_mask": pad_tok([o.opt_kw_mask for o in batch], bool),
        "opt_mods": pad_tok([o.opt_mods for o in batch], np.int64),
        "opt_mod_mask": pad_tok([o.opt_mod_mask for o in batch], bool),
        "opt_ab_t": pad_tok([o.opt_ab_t for o in batch], np.int64),
        "opt_ab_v": pad_tok([o.opt_ab_v for o in batch], np.float32),
        "opt_ab_fr": pad_tok([o.opt_ab_fr for o in batch], np.int64),
        "opt_ab_tgt": pad_tok([o.opt_ab_tgt for o in batch], np.int64),
        "opt_ab_kw": pad_tok([o.opt_ab_kw for o in batch], np.int64),
        "opt_ab_kw_mask": pad_tok([o.opt_ab_kw_mask for o in batch], bool),
        "opt_ab_cost": pad_tok([o.opt_ab_cost for o in batch], np.float32),
        "opt_ab_tactic_costs": pad_tok([o.opt_ab_tactic_costs for o in batch], np.float32),
        "act_kind": pad_1d([o.act_kind for o in batch], max_A, np.int64),
        "act_src_tok": pad_1d([o.act_src_tok for o in batch], max_A, np.int64),
        "act_src_is_hero": pad_1d([o.act_src_is_hero for o in batch], max_A, bool),
        "act_tgt_tok": pad_1d([o.act_tgt_tok for o in batch], max_A, np.int64),
        "act_tgt_toks": pad_1d([o.act_tgt_toks for o in batch], max_A, np.int64),
        "act_prior": pad_1d([o.act_prior for o in batch], max_A, np.float32),
        "act_preview": pad_1d([o.act_preview for o in batch], max_A, np.float32),
        "act_mask": pad_1d([o.act_mask for o in batch], max_A, bool),
        "hero_tok_indices": pad_1d([o.hero_tok_indices for o in batch], max_H, np.int64),
        "hero_alive_mask": pad_1d([o.hero_alive_mask for o in batch], max_H, bool),
    }
