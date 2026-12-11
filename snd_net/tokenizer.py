"""Observation tokenizer & batch collator for SND-Net Entity Transformer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


PHASES = ("ROLLING", "TARGETING", "LEVEL_END_HERO", "LEVEL_END_ITEM", "PARTY_SELECT")
PHASE_TO_ID = {p: i for i, p in enumerate(PHASES)}

# Token types in the unified entity table
TOK_PAD = 0
TOK_GLOBAL = 1
TOK_HERO = 2
TOK_MONSTER = 3
TOK_ABILITY = 4
TOK_OPTION = 5

NUM_GLOBAL_SCALARS = 13
NUM_HERO_SCALARS = 18
NUM_MONSTER_SCALARS = 14
NUM_ABILITY_SCALARS = 5
NUM_OPTION_SCALARS = 8

MAX_SIDES = 6
MAX_KW = 8
MAX_TRAITS = 12
MAX_MODS = 16
MAX_COST_HEROES = 6


# 对数压缩：把无上限增长的数值压缩到平滑区间，防止梯度爆炸
def symlog(x: float | np.ndarray) -> np.ndarray | float:
    return np.sign(x) * np.log1p(np.abs(x))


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
    hero_sides_kw: np.ndarray   # [T, 6, MAX_KW]
    hero_sides_kw_mask: np.ndarray  # [T, 6, MAX_KW] bool
    hero_traits: np.ndarray     # [T, MAX_TRAITS]
    hero_trait_mask: np.ndarray # [T, MAX_TRAITS] bool

    mon_scalars: np.ndarray     # [T, NUM_MONSTER_SCALARS]
    mon_size: np.ndarray        # [T]
    mon_up_t: np.ndarray        # [T]
    mon_up_v: np.ndarray        # [T]
    mon_up_kw: np.ndarray       # [T, MAX_KW]
    mon_up_kw_mask: np.ndarray  # [T, MAX_KW] bool
    mon_tgt_tok: np.ndarray     # [T] token index of target hero (0 if none)
    mon_traits: np.ndarray      # [T, MAX_TRAITS]
    mon_trait_mask: np.ndarray  # [T, MAX_TRAITS] bool

    ab_scalars: np.ndarray      # [T, NUM_ABILITY_SCALARS]
    ab_t: np.ndarray            # [T]
    ab_v: np.ndarray            # [T]
    ab_kw: np.ndarray           # [T, MAX_KW]
    ab_kw_mask: np.ndarray      # [T, MAX_KW] bool
    ab_cost_toks: np.ndarray    # [T, MAX_COST_HEROES]
    ab_cost_mask: np.ndarray    # [T, MAX_COST_HEROES] bool

    opt_scalars: np.ndarray     # [T, NUM_OPTION_SCALARS]
    opt_col: np.ndarray         # [T]
    opt_hero_tok: np.ndarray    # [T] token index of hero if EQUIP_ITEM else 0

    # Action rows (for TARGETING / LEVEL_END / EQUIP_ITEM)
    act_kind: np.ndarray        # [A]
    act_src_tok: np.ndarray     # [A]
    act_tgt_tok: np.ndarray     # [A]
    act_prior: np.ndarray       # [A]
    act_mask: np.ndarray        # [A] bool

    # Rolling info (for ROLLING phase)
    hero_tok_indices: np.ndarray  # [H] token indices of heroes
    hero_alive_mask: np.ndarray   # [H] bool (alive heroes eligible for lock)


# 把单条 Eff 字典转为 (效果类型ID, symlog数值, 填充后的关键词ID与掩码)
def _fill_eff(eff: dict[str, Any] | None, kw_out: np.ndarray, kw_mask_out: np.ndarray) -> tuple[int, float]:
    if not eff:
        return 0, 0.0
    t = int(eff.get("t", 0))
    v = float(symlog(float(eff.get("v", 0))))
    kws = eff.get("kw", [])
    for k_i, k in enumerate(kws[:MAX_KW]):
        kw_out[k_i] = int(k) + 1  # 0 reserved for pad
        kw_mask_out[k_i] = True
    return t, v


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

    # 1. 编码全局状态与预留词缀
    lvl = float(obs.get("level", 1))
    tot = max(1.0, float(obs.get("total_levels", 20)))
    global_vec = np.zeros(NUM_GLOBAL_SCALARS, dtype=np.float32)
    global_vec[0] = float(symlog(lvl))
    global_vec[1] = float(symlog(tot))
    global_vec[2] = lvl / tot
    global_vec[3] = float(obs.get("is_boss", 0))
    global_vec[4 + phase_id] = 1.0
    global_vec[9] = float(symlog(float(obs.get("turn", 0))))
    global_vec[10] = float(obs.get("rerolls", 0)) / 2.0
    global_vec[11] = float(symlog(float(obs.get("mana", 0))))
    global_vec[12] = float(symlog(float(obs.get("max_mana", 0))))

    mod_ids = np.zeros(MAX_MODS, dtype=np.int64)
    mod_mask = np.zeros(MAX_MODS, dtype=bool)
    for i, m in enumerate(obs.get("modifiers", [])[:MAX_MODS]):
        mod_ids[i] = int(m) + 1
        mod_mask[i] = True

    # 2. 编码所有英雄（当前/未来双快照状态 + 6个骰面 + 特质）
    hero_scalars = np.zeros((T, NUM_HERO_SCALARS), dtype=np.float32)
    hero_col = np.zeros(T, dtype=np.int64)
    hero_size = np.zeros(T, dtype=np.int64)
    hero_up_idx = np.zeros(T, dtype=np.int64)
    hero_sides_t = np.zeros((T, MAX_SIDES), dtype=np.int64)
    hero_sides_v = np.zeros((T, MAX_SIDES), dtype=np.float32)
    hero_sides_kw = np.zeros((T, MAX_SIDES, MAX_KW), dtype=np.int64)
    hero_sides_kw_mask = np.zeros((T, MAX_SIDES, MAX_KW), dtype=bool)
    hero_traits = np.zeros((T, MAX_TRAITS), dtype=np.int64)
    hero_trait_mask = np.zeros((T, MAX_TRAITS), dtype=bool)

    hero_tok_indices = np.arange(h_offset, h_offset + n_h, dtype=np.int64)
    hero_alive_mask = np.zeros(n_h, dtype=bool)

    for i, h in enumerate(heroes):
        ti = h_offset + i
        tok_type[ti] = TOK_HERO
        hp = float(h["hp"])
        max_hp = max(1.0, float(h["max_hp"]))
        hero_scalars[ti, 0] = float(symlog(hp))
        hero_scalars[ti, 1] = float(symlog(max_hp))
        hero_scalars[ti, 2] = max(0.0, hp) / max_hp
        hero_scalars[ti, 3] = float(symlog(float(h["shields"])))
        hero_scalars[ti, 4] = float(symlog(float(h["poison"])))
        hero_scalars[ti, 5] = float(symlog(float(h["incoming"])))
        hero_scalars[ti, 6] = float(symlog(float(h["future_hp"])))
        hero_scalars[ti, 7] = float(h["future_dead"])
        hero_scalars[ti, 8] = float(h["in_buffs"])
        hero_scalars[ti, 9] = float(symlog(float(h["buffs"])))
        hero_scalars[ti, 10] = float(h["tier"]) / 3.0
        hero_scalars[ti, 11] = float(h["dead"])
        hero_scalars[ti, 12] = float(h["used"])
        hero_scalars[ti, 13] = float(h["locked"])
        up_idx = int(h.get("up_idx", 0))
        hero_up_idx[ti] = max(0, min(5, up_idx))
        hero_col[ti] = int(h["col"]) + 1
        hero_size[ti] = int(h["size"]) + 1
        hero_alive_mask[i] = (int(h["dead"]) == 0)

        for s_i, s in enumerate(h.get("sides", [])[:MAX_SIDES]):
            st, sv = _fill_eff(s, hero_sides_kw[ti, s_i], hero_sides_kw_mask[ti, s_i])
            hero_sides_t[ti, s_i] = st + 1
            hero_sides_v[ti, s_i] = sv
        for tr_i, tr in enumerate(h.get("traits", [])[:MAX_TRAITS]):
            hero_traits[ti, tr_i] = int(tr) + 1
            hero_trait_mask[ti, tr_i] = True

    # 3. 编码所有敌人（免疫/锁血状态 + 当前意图 + 攻击目标英雄指针）
    mon_scalars = np.zeros((T, NUM_MONSTER_SCALARS), dtype=np.float32)
    mon_size = np.zeros(T, dtype=np.int64)
    mon_up_t = np.zeros(T, dtype=np.int64)
    mon_up_v = np.zeros(T, dtype=np.float32)
    mon_up_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    mon_up_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    mon_tgt_tok = np.zeros(T, dtype=np.int64)
    mon_traits = np.zeros((T, MAX_TRAITS), dtype=np.int64)
    mon_trait_mask = np.zeros((T, MAX_TRAITS), dtype=bool)

    for i, m in enumerate(monsters):
        ti = m_offset + i
        tok_type[ti] = TOK_MONSTER
        hp = float(m["hp"])
        max_hp = max(1.0, float(m["max_hp"]))
        mon_scalars[ti, 0] = float(symlog(hp))
        mon_scalars[ti, 1] = float(symlog(max_hp))
        mon_scalars[ti, 2] = max(0.0, hp) / max_hp
        mon_scalars[ti, 3] = float(symlog(float(m["shields"])))
        mon_scalars[ti, 4] = float(symlog(float(m["poison"])))
        mon_scalars[ti, 5] = float(m["dead"])
        mon_scalars[ti, 6] = float(m["imm_phys"])
        mon_scalars[ti, 7] = float(m["imm_spell"])
        mon_scalars[ti, 8] = float(symlog(float(m["trig_pip"])))
        mon_size[ti] = int(m["size"]) + 1
        mt, mv = _fill_eff(m.get("up_eff"), mon_up_kw[ti], mon_up_kw_mask[ti])
        mon_up_t[ti] = mt + 1
        mon_up_v[ti] = mv
        tgt_h = int(m.get("tgt_hero", -1))
        mon_tgt_tok[ti] = (h_offset + tgt_h) if (0 <= tgt_h < n_h) else 0
        for tr_i, tr in enumerate(m.get("traits", [])[:MAX_TRAITS]):
            mon_traits[ti, tr_i] = int(tr) + 1
            mon_trait_mask[ti, tr_i] = True

    # 4. 编码可用法术与战后升阶/选装/穿装选项
    ab_scalars = np.zeros((T, NUM_ABILITY_SCALARS), dtype=np.float32)
    ab_t = np.zeros(T, dtype=np.int64)
    ab_v = np.zeros(T, dtype=np.float32)
    ab_kw = np.zeros((T, MAX_KW), dtype=np.int64)
    ab_kw_mask = np.zeros((T, MAX_KW), dtype=bool)
    ab_cost_toks = np.zeros((T, MAX_COST_HEROES), dtype=np.int64)
    ab_cost_mask = np.zeros((T, MAX_COST_HEROES), dtype=bool)

    for i, a in enumerate(abilities):
        ti = a_offset + i
        tok_type[ti] = TOK_ABILITY
        is_tac = float(a.get("is_tactic", 0))
        cost_heroes = a.get("cost_heroes", [])
        ab_scalars[ti, 0] = float(symlog(float(a["cost"])))
        ab_scalars[ti, 1] = float(a["can_cast"])
        ab_scalars[ti, 2] = is_tac
        ab_scalars[ti, 3] = float(len(cost_heroes)) / 5.0
        ab_scalars[ti, 4] = 1.0 - is_tac
        for ch_i, ch in enumerate(cost_heroes[:MAX_COST_HEROES]):
            if 0 <= int(ch) < n_h:
                ab_cost_toks[ti, ch_i] = h_offset + int(ch)
                ab_cost_mask[ti, ch_i] = True
        at, av = _fill_eff(a.get("eff"), ab_kw[ti], ab_kw_mask[ti])
        ab_t[ti] = at + 1
        ab_v[ti] = av

    opt_scalars = np.zeros((T, NUM_OPTION_SCALARS), dtype=np.float32)
    opt_col = np.zeros(T, dtype=np.int64)
    opt_hero_tok = np.zeros(T, dtype=np.int64)

    for i, o in enumerate(options):
        ti = o_offset + i
        tok_type[ti] = TOK_OPTION
        otype = int(o["type"])
        if 0 <= otype <= 4:
            opt_scalars[ti, otype] = 1.0
        opt_scalars[ti, 5] = float(o["tier"]) / 3.0
        opt_scalars[ti, 6] = float(o["slot_idx"]) / 3.0
        opt_scalars[ti, 7] = float(np.clip(float(o["prior"]), -5.0, 5.0))
        opt_col[ti] = max(0, int(o["col"]) + 1)
        h_idx = int(o["hero_idx"])
        opt_hero_tok[ti] = (h_offset + h_idx) if (0 <= h_idx < n_h) else 0

    # 5. 编码合法动作指针 (src_tok, tgt_tok) 与物品先验值
    n_act = max(1, len(actions))
    act_kind = np.zeros(n_act, dtype=np.int64)
    act_src_tok = np.zeros(n_act, dtype=np.int64)
    act_tgt_tok = np.zeros(n_act, dtype=np.int64)
    act_prior = np.zeros(n_act, dtype=np.float32)
    act_mask = np.zeros(n_act, dtype=bool)

    for i, act in enumerate(actions):
        act_mask[i] = True
        act_kind[i] = int(act["kind"])
        st = int(act["src_type"])
        si = int(act["src_idx"])
        if st == 1:
            act_src_tok[i] = h_offset + si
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
        hero_sides_kw=hero_sides_kw,
        hero_sides_kw_mask=hero_sides_kw_mask,
        hero_traits=hero_traits,
        hero_trait_mask=hero_trait_mask,
        mon_scalars=mon_scalars,
        mon_size=mon_size,
        mon_up_t=mon_up_t,
        mon_up_v=mon_up_v,
        mon_up_kw=mon_up_kw,
        mon_up_kw_mask=mon_up_kw_mask,
        mon_tgt_tok=mon_tgt_tok,
        mon_traits=mon_traits,
        mon_trait_mask=mon_trait_mask,
        ab_scalars=ab_scalars,
        ab_t=ab_t,
        ab_v=ab_v,
        ab_kw=ab_kw,
        ab_kw_mask=ab_kw_mask,
        ab_cost_toks=ab_cost_toks,
        ab_cost_mask=ab_cost_mask,
        opt_scalars=opt_scalars,
        opt_col=opt_col,
        opt_hero_tok=opt_hero_tok,
        act_kind=act_kind,
        act_src_tok=act_src_tok,
        act_tgt_tok=act_tgt_tok,
        act_prior=act_prior,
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
        out = np.zeros((B, length), dtype=dtype)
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
        "hero_sides_kw": pad_tok([o.hero_sides_kw for o in batch], np.int64),
        "hero_sides_kw_mask": pad_tok([o.hero_sides_kw_mask for o in batch], bool),
        "hero_traits": pad_tok([o.hero_traits for o in batch], np.int64),
        "hero_trait_mask": pad_tok([o.hero_trait_mask for o in batch], bool),
        "mon_scalars": pad_tok([o.mon_scalars for o in batch], np.float32),
        "mon_size": pad_tok([o.mon_size for o in batch], np.int64),
        "mon_up_t": pad_tok([o.mon_up_t for o in batch], np.int64),
        "mon_up_v": pad_tok([o.mon_up_v for o in batch], np.float32),
        "mon_up_kw": pad_tok([o.mon_up_kw for o in batch], np.int64),
        "mon_up_kw_mask": pad_tok([o.mon_up_kw_mask for o in batch], bool),
        "mon_tgt_tok": pad_tok([o.mon_tgt_tok for o in batch], np.int64),
        "mon_traits": pad_tok([o.mon_traits for o in batch], np.int64),
        "mon_trait_mask": pad_tok([o.mon_trait_mask for o in batch], bool),
        "ab_scalars": pad_tok([o.ab_scalars for o in batch], np.float32),
        "ab_t": pad_tok([o.ab_t for o in batch], np.int64),
        "ab_v": pad_tok([o.ab_v for o in batch], np.float32),
        "ab_kw": pad_tok([o.ab_kw for o in batch], np.int64),
        "ab_kw_mask": pad_tok([o.ab_kw_mask for o in batch], bool),
        "ab_cost_toks": pad_tok([o.ab_cost_toks for o in batch], np.int64),
        "ab_cost_mask": pad_tok([o.ab_cost_mask for o in batch], bool),
        "opt_scalars": pad_tok([o.opt_scalars for o in batch], np.float32),
        "opt_col": pad_tok([o.opt_col for o in batch], np.int64),
        "opt_hero_tok": pad_tok([o.opt_hero_tok for o in batch], np.int64),
        "act_kind": pad_1d([o.act_kind for o in batch], max_A, np.int64),
        "act_src_tok": pad_1d([o.act_src_tok for o in batch], max_A, np.int64),
        "act_tgt_tok": pad_1d([o.act_tgt_tok for o in batch], max_A, np.int64),
        "act_prior": pad_1d([o.act_prior for o in batch], max_A, np.float32),
        "act_mask": pad_1d([o.act_mask for o in batch], max_A, bool),
        "hero_tok_indices": pad_1d([o.hero_tok_indices for o in batch], max_H, np.int64),
        "hero_alive_mask": pad_1d([o.hero_alive_mask for o in batch], max_H, bool),
    }
