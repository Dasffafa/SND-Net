"""Observation tokenizer & batch collator for SND-Net Entity Transformer.

Design highlights:
1. Type-Segmented Compact Tensors: Heroes [N_H], Monsters [N_M], Abilities [N_A],
   and Options [N_O] are stored in dense per-type tables instead of [T, ...] wide
   sparse matrices, eliminating 80%+ zero-padding overhead.
2. Dynamic Ragged Padding (Zero Hard Truncation): Variable-length sub-lists
   (keywords, AST trigger primitives, modifiers, monster targets, tactic cost
   heroes, action hit targets) are never truncated to fixed MAX_* caps; collate_obs()
   dynamically pads each tensor to the actual maximum length in the batch.
3. Game-Engine AST Trigger Primitives: Traits, buffs, items, and global modifiers
   are encoded from 13-element engine AST tuples rather than hashCode() % 512 IDs.
4. Strict Phase Validation & Clean Aux Masks: Unknown phases fail fast with
   ValueError instead of silently falling back to TARGETING, and hero_sides_nonblank
   excludes blank/petrified/exerted/spent faces from auxiliary side-value loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


PHASES = (
    "ROLLING",
    "TARGETING",
    "LEVEL_END_HERO",
    "LEVEL_END_ITEM",
    "PARTY_SELECT",
    "EQUIP_PHASE",
    "LEVEL_END_EVENT",
)
PHASE_TO_ID = {p: i for i, p in enumerate(PHASES)}

# Token types in the unified entity sequence [T]
TOK_PAD = 0
TOK_GLOBAL = 1
TOK_HERO = 2
TOK_MONSTER = 3
TOK_ABILITY = 4
TOK_OPTION = 5

NUM_GLOBAL_SCALARS = 26
GLOBAL_REROLLS_IDX = 12
GLOBAL_IN_BATTLE_IDX = 25
NUM_HERO_SCALARS = 32
NUM_MONSTER_SCALARS = 16
NUM_ABILITY_SCALARS = 18
NUM_OPTION_SCALARS = 27
NUM_ACT_PREVIEW = 16
NUM_TACTIC_COST_TYPES = 13

# 13-int AST trigger primitive schema dimensions
NUM_TRIG_IDS = 8       # [scope, when, cond, op, eff_t, eff_fr, eff_tgt, kw_id]
NUM_TRIG_VALS = 5      # [filter_arg, val, is_temp, turns, eff_v]
NUM_TRIG_SCOPES = 10   # 0=PAD, 1..8
NUM_TRIG_WHENS = 14    # 0=PAD, 1..12
NUM_TRIG_CONDS = 13    # 0=PAD, 1..11 (cond + 1)
NUM_TRIG_OPS = 32      # 0=PAD, 1..28

# Fixed game-engine structural constants (a die always has 6 sides; board slots 1..16)
MAX_SIDES = 6
MAX_SLOTS = 16


def norm_lin(x: float, scale: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Linear clamped normalization preserving exact small-integer additivity."""
    v = float(x)
    if v < lo:
        v = lo
    elif v > hi:
        v = hi
    return v / scale


@dataclass
class EncodedObs:
    """Single-step compact type-segmented observation ready for dynamic batch collation."""

    phase_id: int
    is_turn_end: bool
    tok_type: np.ndarray              # [T] int64
    tok_mask: np.ndarray              # [T] bool (dead unreferenced monsters masked False)

    # Global state + decomposed modifier AST primitives [M_mod, ...]
    global_vec: np.ndarray            # [NUM_GLOBAL_SCALARS] float32
    mod_trig_ids: np.ndarray          # [M_mod, NUM_TRIG_IDS] int64
    mod_trig_sides: np.ndarray        # [M_mod, 6] float32
    mod_trig_vals: np.ndarray         # [M_mod, NUM_TRIG_VALS] float32
    mod_trig_mask: np.ndarray         # [M_mod] bool

    # Heroes table [N_H, ...]
    hero_tok_indices: np.ndarray      # [N_H] int64
    hero_alive_mask: np.ndarray       # [N_H] bool
    hero_reroll_mask: np.ndarray      # [N_H] bool (alive & not auto-locked)
    hero_scalars: np.ndarray          # [N_H, NUM_HERO_SCALARS] float32
    hero_col: np.ndarray              # [N_H] int64
    hero_size: np.ndarray             # [N_H] int64
    hero_slot: np.ndarray             # [N_H] int64 (1..16, 0=PAD)
    hero_up_idx: np.ndarray           # [N_H] int64 (0..5)
    hero_sides_t: np.ndarray          # [N_H, 6] int64 (1-based, 0=PAD)
    hero_sides_v: np.ndarray          # [N_H, 6] float32
    hero_sides_fr: np.ndarray         # [N_H, 6] int64
    hero_sides_tgt: np.ndarray        # [N_H, 6] int64 (1-based, 0=PAD)
    hero_sides_orig_t: np.ndarray     # [N_H, 6] int64 (1-based, 0=PAD)
    hero_sides_orig_v: np.ndarray     # [N_H, 6] float32
    hero_sides_base_val: np.ndarray   # [N_H, 6] float32
    hero_sides_nonblank: np.ndarray   # [N_H, 6] bool
    hero_sides_kw: np.ndarray         # [N_H, 6, K_h] int64
    hero_sides_kw_mask: np.ndarray    # [N_H, 6, K_h] bool
    hero_trig_ids: np.ndarray         # [N_H, T_h, NUM_TRIG_IDS] int64
    hero_trig_sides: np.ndarray       # [N_H, T_h, 6] float32
    hero_trig_vals: np.ndarray        # [N_H, T_h, NUM_TRIG_VALS] float32
    hero_trig_mask: np.ndarray        # [N_H, T_h] bool

    # Monsters table [N_M, ...]
    mon_tok_indices: np.ndarray       # [N_M] int64
    mon_scalars: np.ndarray           # [N_M, NUM_MONSTER_SCALARS] float32
    mon_size: np.ndarray              # [N_M] int64
    mon_slot: np.ndarray              # [N_M] int64 (1..16, 0=PAD)
    mon_up_t: np.ndarray              # [N_M] int64 (1-based, 0=PAD when null/dead/preview)
    mon_up_v: np.ndarray              # [N_M] float32
    mon_up_fr: np.ndarray             # [N_M] int64
    mon_up_tgt: np.ndarray            # [N_M] int64
    mon_up_kw: np.ndarray             # [N_M, K_mu] int64
    mon_up_kw_mask: np.ndarray        # [N_M, K_mu] bool
    mon_sides_t: np.ndarray           # [N_M, 6] int64 (1-based, 0=PAD)
    mon_sides_v: np.ndarray           # [N_M, 6] float32
    mon_sides_fr: np.ndarray          # [N_M, 6] int64
    mon_sides_tgt: np.ndarray         # [N_M, 6] int64
    mon_sides_kw: np.ndarray          # [N_M, 6, K_ms] int64
    mon_sides_kw_mask: np.ndarray     # [N_M, 6, K_ms] bool
    mon_tgt_toks: np.ndarray          # [N_M, G_m] int64
    mon_tgt_mask: np.ndarray          # [N_M, G_m] bool
    mon_trig_ids: np.ndarray          # [N_M, T_m, NUM_TRIG_IDS] int64
    mon_trig_sides: np.ndarray        # [N_M, T_m, 6] float32
    mon_trig_vals: np.ndarray         # [N_M, T_m, NUM_TRIG_VALS] float32
    mon_trig_mask: np.ndarray         # [N_M, T_m] bool

    # Abilities table [N_A, ...]
    ab_tok_indices: np.ndarray        # [N_A] int64
    ab_scalars: np.ndarray            # [N_A, NUM_ABILITY_SCALARS] float32
    ab_t: np.ndarray                  # [N_A] int64
    ab_v: np.ndarray                  # [N_A] float32
    ab_fr: np.ndarray                 # [N_A] int64
    ab_tgt: np.ndarray                # [N_A] int64
    ab_kw: np.ndarray                 # [N_A, K_a] int64
    ab_kw_mask: np.ndarray            # [N_A, K_a] bool
    ab_or_f_t: np.ndarray             # [N_A] int64
    ab_or_f_v: np.ndarray             # [N_A] float32
    ab_or_f_fr: np.ndarray            # [N_A] int64
    ab_or_f_tgt: np.ndarray           # [N_A] int64
    ab_or_f_kw: np.ndarray            # [N_A, K_af] int64
    ab_or_f_kw_mask: np.ndarray       # [N_A, K_af] bool
    ab_or_t_t: np.ndarray             # [N_A] int64
    ab_or_t_v: np.ndarray             # [N_A] float32
    ab_or_t_fr: np.ndarray            # [N_A] int64
    ab_or_t_tgt: np.ndarray           # [N_A] int64
    ab_or_t_kw: np.ndarray            # [N_A, K_at] int64
    ab_or_t_kw_mask: np.ndarray       # [N_A, K_at] bool
    ab_bonus_t: np.ndarray            # [N_A] int64
    ab_bonus_v: np.ndarray            # [N_A] float32
    ab_bonus_fr: np.ndarray           # [N_A] int64
    ab_bonus_tgt: np.ndarray          # [N_A] int64
    ab_bonus_kw: np.ndarray           # [N_A, K_ab] int64
    ab_bonus_kw_mask: np.ndarray      # [N_A, K_ab] bool
    ab_cost_toks: np.ndarray          # [N_A, C_a] int64
    ab_cost_mask: np.ndarray          # [N_A, C_a] bool

    # Options table [N_O, ...] (empty [0, ...] during combat!)
    opt_tok_indices: np.ndarray       # [N_O] int64
    opt_scalars: np.ndarray           # [N_O, NUM_OPTION_SCALARS] float32
    opt_col: np.ndarray               # [N_O] int64
    opt_ctype: np.ndarray             # [N_O] int64
    opt_hero_tok: np.ndarray          # [N_O] int64
    opt_hero2_tok: np.ndarray         # [N_O] int64
    opt_mod_side_mask: np.ndarray     # [N_O, 6] float32
    opt_sides_t: np.ndarray           # [N_O, 6] int64
    opt_sides_v: np.ndarray           # [N_O, 6] float32
    opt_sides_fr: np.ndarray          # [N_O, 6] int64
    opt_sides_tgt: np.ndarray         # [N_O, 6] int64
    opt_sides_kw: np.ndarray          # [N_O, 6, K_os] int64
    opt_sides_kw_mask: np.ndarray     # [N_O, 6, K_os] bool
    opt_trig_ids: np.ndarray          # [N_O, T_o, NUM_TRIG_IDS] int64
    opt_trig_sides: np.ndarray        # [N_O, T_o, 6] float32
    opt_trig_vals: np.ndarray         # [N_O, T_o, NUM_TRIG_VALS] float32
    opt_trig_mask: np.ndarray         # [N_O, T_o] bool
    opt_kw: np.ndarray                # [N_O, K_o] int64
    opt_kw_mask: np.ndarray           # [N_O, K_o] bool
    opt_ab_t: np.ndarray              # [N_O] int64
    opt_ab_v: np.ndarray              # [N_O] float32
    opt_ab_fr: np.ndarray             # [N_O] int64
    opt_ab_tgt: np.ndarray            # [N_O] int64
    opt_ab_kw: np.ndarray             # [N_O, K_oa] int64
    opt_ab_kw_mask: np.ndarray        # [N_O, K_oa] bool
    opt_ab_cost: np.ndarray           # [N_O] float32
    opt_ab_tactic_costs: np.ndarray   # [N_O, 1 + NUM_TACTIC_COST_TYPES] float32

    # Hand-crafted scripted-prior features for turn-level value [9]
    turn_script_features: np.ndarray  # [9] float32

    # Legal actions [A, ...]
    act_kind: np.ndarray              # [A] int64
    act_src_tok: np.ndarray           # [A] int64
    act_src_hero_idx: np.ndarray      # [A] int64
    act_src_is_hero: np.ndarray       # [A] bool
    act_tgt_tok: np.ndarray           # [A] int64
    act_tgt_toks: np.ndarray          # [A, G_act] int64
    act_prior: np.ndarray             # [A] float32
    act_preview: np.ndarray           # [A, NUM_ACT_PREVIEW] float32
    act_mask: np.ndarray              # [A] bool


def _eff_kw_len(eff: dict[str, Any] | None) -> int:
    if not eff:
        return 0
    return len(eff.get("kw") or ())


def _fill_eff(
    eff: dict[str, Any] | None,
    kw_out: np.ndarray,
    kw_mask_out: np.ndarray,
) -> tuple[int, float, int, int]:
    """Convert an Eff dict to 1-based (t_id, norm_v, fr, tgt_id); returns all 0s (PAD) if None."""
    if not eff:
        return 0, 0.0, 0, 0
    t_id = int(eff.get("t", 0)) + 1  # 0 strictly reserved for PAD / null eff
    v = norm_lin(float(eff.get("v", 0)), 10.0, -30.0, 30.0)
    fr = int(eff.get("fr", 0))
    tgt_id = int(eff.get("tgt", 0)) + 1  # 0 strictly reserved for PAD
    kws = eff.get("kw") or ()
    for k_i, k in enumerate(kws):
        kw_out[k_i] = int(k) + 1  # 0 strictly reserved for PAD
        kw_mask_out[k_i] = True
    return t_id, v, fr, tgt_id


def _fill_triggers(
    raw_list: list[Any] | None,
    ids_out: np.ndarray,
    sides_out: np.ndarray,
    vals_out: np.ndarray,
    mask_out: np.ndarray,
    default_scope: int = 1,
) -> None:
    """Encode 13-int engine AST trigger primitive tuples into dense arrays."""
    if not raw_list:
        return
    for idx, item in enumerate(raw_list):
        if isinstance(item, (list, tuple)) and len(item) >= 13:
            scope = max(0, min(NUM_TRIG_SCOPES - 1, int(item[0])))
            f_arg = float(item[1])
            when = max(0, min(NUM_TRIG_WHENS - 1, int(item[2])))
            cond = max(0, min(NUM_TRIG_CONDS - 1, int(item[3]) + 1))  # 1=ALWAYS, 0=PAD
            s_bits = int(item[4])
            op = max(0, min(NUM_TRIG_OPS - 1, int(item[5])))
            val = float(item[6])
            turns = float(item[7])
            eff_t = max(0, int(item[8]))     # already 1-based from Java (0 = no embedded Eff)
            eff_v = float(item[9])
            eff_fr = 1 if int(item[10]) > 0 else 0
            eff_tgt = max(0, int(item[11]))  # already 1-based from Java (0 = none)
            kw_id = max(0, int(item[12]))    # already 1-based from Java (0 = none)

            ids_out[idx, 0] = scope
            ids_out[idx, 1] = when
            ids_out[idx, 2] = cond
            ids_out[idx, 3] = op
            ids_out[idx, 4] = eff_t
            ids_out[idx, 5] = eff_fr
            ids_out[idx, 6] = eff_tgt
            ids_out[idx, 7] = kw_id

            if s_bits > 0:
                for b in range(MAX_SIDES):
                    if (s_bits >> b) & 1:
                        sides_out[idx, b] = 1.0

            vals_out[idx, 0] = norm_lin(f_arg, 5.0, -10.0, 20.0)
            vals_out[idx, 1] = norm_lin(val, 5.0, -20.0, 20.0)
            vals_out[idx, 2] = 1.0 if turns > 0.0 else 0.0
            vals_out[idx, 3] = norm_lin(max(0.0, turns), 5.0, 0.0, 20.0)
            vals_out[idx, 4] = norm_lin(eff_v, 10.0, -30.0, 30.0)
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            ids_out[idx, 0] = default_scope
            ids_out[idx, 1] = 2
            ids_out[idx, 2] = 1
            ids_out[idx, 3] = 18
            val = float(item[2]) if len(item) > 2 else 0.0
            is_tmp = float(item[3]) if len(item) > 3 else 0.0
            turns = float(item[4]) if len(item) > 4 else 0.0
            vals_out[idx, 1] = norm_lin(val, 5.0, -20.0, 20.0)
            vals_out[idx, 2] = 1.0 if (is_tmp > 0.0 or turns > 0.0) else 0.0
            vals_out[idx, 3] = norm_lin(max(0.0, turns), 5.0, 0.0, 20.0)
        else:
            ids_out[idx, 0] = default_scope
            ids_out[idx, 1] = 2
            ids_out[idx, 2] = 1
            ids_out[idx, 3] = 28 if default_scope == 8 else 18
        mask_out[idx] = True


def encode_obs(obs: dict[str, Any]) -> EncodedObs:
    """Encode raw NDJSON observation dict into compact, dynamically sized numpy arrays."""
    phase_name = obs.get("phase")
    if phase_name not in PHASE_TO_ID:
        raise ValueError(f"Unknown phase {phase_name!r}; expected one of {PHASES}")
    phase_id = PHASE_TO_ID[phase_name]
    in_battle = phase_id in (0, 1)
    is_turn_end = bool(int(obs.get("is_turn_end", 0) or 0))

    heroes = obs.get("heroes") or []
    monsters = obs.get("monsters") or []
    abilities = obs.get("abilities") or []
    options = obs.get("options") or []
    actions = obs.get("actions") or []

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

    # 1. Global state vector & dynamic modifier primitives
    lvl = float(obs.get("level", 1))
    tot = max(1.0, float(obs.get("total_levels", 20)))
    last_pip = int(obs.get("last_pip", -1))
    c_style = int(obs.get("choice_style", 0))

    global_vec = np.zeros(NUM_GLOBAL_SCALARS, dtype=np.float32)
    global_vec[0] = norm_lin(lvl, 20.0, 0.0, 40.0)
    global_vec[1] = norm_lin(tot, 20.0, 1.0, 40.0)
    global_vec[2] = lvl / tot
    global_vec[3] = float(obs.get("is_boss", 0))
    global_vec[4 + phase_id] = 1.0
    global_vec[11] = norm_lin(float(obs.get("turn", 0)), 10.0, 0.0, 30.0)
    global_vec[12] = norm_lin(float(obs.get("rerolls", 0)), 2.0, 0.0, 10.0)
    global_vec[13] = norm_lin(float(obs.get("mana", 0)), 5.0, 0.0, 20.0)
    global_vec[14] = norm_lin(float(obs.get("max_mana", 0)), 5.0, 0.0, 20.0)
    global_vec[15] = float(obs.get("num_future_dead", 0)) / 5.0
    global_vec[16] = float(obs.get("future_wipe", 0))
    global_vec[17] = norm_lin(float(obs.get("dice_used", 0)), 5.0, 0.0, 20.0)
    global_vec[18] = norm_lin(float(obs.get("spells_used", 0)), 5.0, 0.0, 20.0)
    global_vec[19] = 1.0 if last_pip >= 0 else 0.0
    global_vec[20] = norm_lin(float(max(0, last_pip)), 10.0, 0.0, 30.0)
    global_vec[21] = 1.0 if c_style in (1, 2) else 0.0
    global_vec[22] = 1.0 if c_style >= 3 else 0.0
    global_vec[23] = norm_lin(float(obs.get("picks_left", 0)), 5.0, 0.0, 15.0)
    global_vec[24] = norm_lin(float(obs.get("budget_left", 0)), 10.0, -30.0, 30.0)
    global_vec[25] = 1.0 if in_battle else 0.0

    raw_mods = obs.get("modifiers") or []
    m_mods = max(1, len(raw_mods))
    mod_trig_ids = np.zeros((m_mods, NUM_TRIG_IDS), dtype=np.int64)
    mod_trig_sides = np.zeros((m_mods, MAX_SIDES), dtype=np.float32)
    mod_trig_vals = np.zeros((m_mods, NUM_TRIG_VALS), dtype=np.float32)
    mod_trig_mask = np.zeros(m_mods, dtype=bool)
    _fill_triggers(raw_mods, mod_trig_ids, mod_trig_sides, mod_trig_vals, mod_trig_mask, default_scope=8)

    # 2. Heroes table [N_H, ...]
    k_h = max(1, max((_eff_kw_len(s) for h in heroes for s in (h.get("sides") or ())[:MAX_SIDES]), default=0))
    t_h = max(1, max((len(h.get("traits") or ()) for h in heroes if int(h.get("dead", 0)) == 0), default=0))

    hero_tok_indices = np.arange(h_offset, h_offset + n_h, dtype=np.int64)
    hero_alive_mask = np.zeros(n_h, dtype=bool)
    hero_reroll_mask = np.zeros(n_h, dtype=bool)
    hero_scalars = np.zeros((n_h, NUM_HERO_SCALARS), dtype=np.float32)
    hero_col = np.zeros(n_h, dtype=np.int64)
    hero_size = np.zeros(n_h, dtype=np.int64)
    hero_slot = np.zeros(n_h, dtype=np.int64)
    hero_up_idx = np.zeros(n_h, dtype=np.int64)
    hero_sides_t = np.zeros((n_h, MAX_SIDES), dtype=np.int64)
    hero_sides_v = np.zeros((n_h, MAX_SIDES), dtype=np.float32)
    hero_sides_fr = np.zeros((n_h, MAX_SIDES), dtype=np.int64)
    hero_sides_tgt = np.zeros((n_h, MAX_SIDES), dtype=np.int64)
    hero_sides_orig_t = np.zeros((n_h, MAX_SIDES), dtype=np.int64)
    hero_sides_orig_v = np.zeros((n_h, MAX_SIDES), dtype=np.float32)
    hero_sides_base_val = np.zeros((n_h, MAX_SIDES), dtype=np.float32)
    hero_sides_nonblank = np.zeros((n_h, MAX_SIDES), dtype=bool)
    hero_sides_kw = np.zeros((n_h, MAX_SIDES, k_h), dtype=np.int64)
    hero_sides_kw_mask = np.zeros((n_h, MAX_SIDES, k_h), dtype=bool)
    hero_trig_ids = np.zeros((n_h, t_h, NUM_TRIG_IDS), dtype=np.int64)
    hero_trig_sides = np.zeros((n_h, t_h, MAX_SIDES), dtype=np.float32)
    hero_trig_vals = np.zeros((n_h, t_h, NUM_TRIG_VALS), dtype=np.float32)
    hero_trig_mask = np.zeros((n_h, t_h), dtype=bool)

    for i, h in enumerate(heroes):
        tok_type[h_offset + i] = TOK_HERO
        dead = int(h.get("dead", 0)) != 0
        can_reroll = int(h.get("can_reroll", 0 if dead else 1)) != 0
        hp = 0.0 if dead else float(h.get("hp", 0))
        max_hp = max(1.0, float(h.get("max_hp", 1)))
        slot = int(h.get("slot", i))
        p_size = max(1, int(h.get("party_size", n_h if n_h > 0 else 1)))

        hero_scalars[i, 0] = norm_lin(hp, 10.0, 0.0, 40.0)
        hero_scalars[i, 1] = norm_lin(max_hp, 10.0, 1.0, 40.0)
        hero_scalars[i, 2] = max(0.0, hp) / max_hp
        hero_scalars[i, 3] = 0.0 if dead else norm_lin(float(h.get("shields", 0)), 10.0, 0.0, 40.0)
        hero_scalars[i, 4] = 0.0 if dead else norm_lin(float(h.get("poison", 0)), 10.0, 0.0, 40.0)
        hero_scalars[i, 5] = 0.0 if dead else norm_lin(float(h.get("incoming", 0)), 10.0, 0.0, 40.0)
        hero_scalars[i, 6] = 0.0 if dead else norm_lin(float(h.get("future_hp", hp)), 10.0, -30.0, 40.0)
        hero_scalars[i, 7] = 1.0 if dead else float(h.get("future_dead", 0))
        hero_scalars[i, 8] = 0.0 if dead else float(h.get("in_buffs", 0))
        hero_scalars[i, 9] = 0.0 if dead else norm_lin(float(h.get("buffs", 0)), 5.0, 0.0, 20.0)
        hero_scalars[i, 10] = float(h.get("tier", 1)) / 3.0
        hero_scalars[i, 11] = 1.0 if dead else 0.0
        hero_scalars[i, 12] = 0.0 if dead else float(h.get("used", 0))
        hero_scalars[i, 13] = 0.0 if dead else float(h.get("locked", 0))
        hero_scalars[i, 14] = 1.0 if (not dead and can_reroll) else 0.0
        hero_scalars[i, 15] = float(h.get("is_equip_target", 0))
        hero_scalars[i, 16] = float(h.get("open_slots", 0)) / 3.0
        hero_scalars[i, 17] = float(h.get("eq_cnt", 0)) / 3.0
        hero_scalars[i, 18] = norm_lin(float(h.get("eq_tier", 0)), 10.0, -10.0, 30.0)
        hero_scalars[i, 19] = float(h.get("has_forced", 0))
        hero_scalars[i, 20] = float(h.get("is_perma", 0))
        hero_scalars[i, 21] = float(h.get("died_penalty", 0))
        hero_scalars[i, 22] = 0.0 if dead else float(h.get("cantrip_up", 0))
        hero_scalars[i, 23] = 0.0 if dead else norm_lin(float(h.get("regen", 0)), 5.0, 0.0, 20.0)
        hero_scalars[i, 24] = 0.0 if dead else norm_lin(float(h.get("in_poison", 0)), 5.0, 0.0, 20.0)
        hero_scalars[i, 25] = 0.0 if dead else norm_lin(float(h.get("future_buffs_d", 0)), 5.0, -10.0, 10.0)
        hero_scalars[i, 26] = 0.0 if dead else float(h.get("stunned", 0))
        hero_scalars[i, 27] = 0.0 if dead else float(h.get("dodge", 0))
        hero_scalars[i, 28] = 0.0 if dead else float(h.get("keep_shields", 0))
        hero_scalars[i, 29] = 0.0 if dead else float(h.get("back_row", 0))
        hero_scalars[i, 30] = 0.0 if dead else float(h.get("cleansable", 0))
        hero_scalars[i, 31] = float(slot) / float(max(1, p_size - 1)) if p_size > 1 else 0.0

        hero_col[i] = max(0, int(h.get("col", 0)) + 1)
        hero_size[i] = max(0, int(h.get("size", 0)) + 1)
        hero_slot[i] = max(1, min(MAX_SLOTS, slot + 1))
        hero_up_idx[i] = 0 if is_turn_end else max(0, min(5, int(h.get("up_idx", 0))))
        hero_alive_mask[i] = not dead
        hero_reroll_mask[i] = (not dead) and can_reroll

        for s_i, s in enumerate((h.get("sides") or ())[:MAX_SIDES]):
            if not s:
                continue
            st, sv, sfr, stgt = _fill_eff(s, hero_sides_kw[i, s_i], hero_sides_kw_mask[i, s_i])
            hero_sides_t[i, s_i] = st
            hero_sides_v[i, s_i] = sv
            hero_sides_fr[i, s_i] = sfr
            hero_sides_tgt[i, s_i] = stgt
            ot = int(s.get("orig_t", -1))
            ov = float(s.get("orig_v", 0))
            hero_sides_orig_t[i, s_i] = (ot + 1) if ot >= 0 else 0
            hero_sides_orig_v[i, s_i] = norm_lin(ov, 10.0, -30.0, 30.0) if ot >= 0 else 0.0
            bval = float(np.clip(float(s.get("val", 0.0)), -3.0, 5.0))
            hero_sides_base_val[i, s_i] = bval
            if "nb" in s:
                hero_sides_nonblank[i, s_i] = int(s["nb"]) != 0
            else:
                hero_sides_nonblank[i, s_i] = abs(bval) > 1e-6 or float(s.get("v", 0)) != 0

        if not dead:
            _fill_triggers(
                h.get("traits"),
                hero_trig_ids[i],
                hero_trig_sides[i],
                hero_trig_vals[i],
                hero_trig_mask[i],
                default_scope=1,
            )

    # 3. Monsters table [N_M, ...]
    k_mu = max(1, max((_eff_kw_len(m.get("up_eff")) for m in monsters if int(m.get("dead", 0)) == 0), default=0))
    k_ms = max(1, max((_eff_kw_len(s) for m in monsters if int(m.get("dead", 0)) == 0 for s in (m.get("sides") or ())[:MAX_SIDES]), default=0))
    g_m = max(1, max((len(m.get("tgt_heroes") if m.get("tgt_heroes") is not None else ([m["tgt_hero"]] if int(m.get("tgt_hero", -1)) >= 0 else ())) for m in monsters if int(m.get("dead", 0)) == 0), default=0))
    t_m = max(1, max((len(m.get("traits") or ()) for m in monsters if int(m.get("dead", 0)) == 0), default=0))

    mon_tok_indices = np.arange(m_offset, m_offset + n_m, dtype=np.int64)
    mon_scalars = np.zeros((n_m, NUM_MONSTER_SCALARS), dtype=np.float32)
    mon_size = np.zeros(n_m, dtype=np.int64)
    mon_slot = np.zeros(n_m, dtype=np.int64)
    mon_up_t = np.zeros(n_m, dtype=np.int64)
    mon_up_v = np.zeros(n_m, dtype=np.float32)
    mon_up_fr = np.zeros(n_m, dtype=np.int64)
    mon_up_tgt = np.zeros(n_m, dtype=np.int64)
    mon_up_kw = np.zeros((n_m, k_mu), dtype=np.int64)
    mon_up_kw_mask = np.zeros((n_m, k_mu), dtype=bool)
    mon_sides_t = np.zeros((n_m, MAX_SIDES), dtype=np.int64)
    mon_sides_v = np.zeros((n_m, MAX_SIDES), dtype=np.float32)
    mon_sides_fr = np.zeros((n_m, MAX_SIDES), dtype=np.int64)
    mon_sides_tgt = np.zeros((n_m, MAX_SIDES), dtype=np.int64)
    mon_sides_kw = np.zeros((n_m, MAX_SIDES, k_ms), dtype=np.int64)
    mon_sides_kw_mask = np.zeros((n_m, MAX_SIDES, k_ms), dtype=bool)
    mon_tgt_toks = np.zeros((n_m, g_m), dtype=np.int64)
    mon_tgt_mask = np.zeros((n_m, g_m), dtype=bool)
    mon_trig_ids = np.zeros((n_m, t_m, NUM_TRIG_IDS), dtype=np.int64)
    mon_trig_sides = np.zeros((n_m, t_m, MAX_SIDES), dtype=np.float32)
    mon_trig_vals = np.zeros((n_m, t_m, NUM_TRIG_VALS), dtype=np.float32)
    mon_trig_mask = np.zeros((n_m, t_m), dtype=bool)

    for i, m in enumerate(monsters):
        ti = m_offset + i
        tok_type[ti] = TOK_MONSTER
        dead = int(m.get("dead", 0)) != 0
        if dead:
            tok_mask[ti] = False
        hp = 0.0 if dead else float(m.get("hp", 0))
        max_hp = max(1.0, float(m.get("max_hp", 1)))
        slot = int(m.get("slot", i))
        t_size = max(1, int(m.get("team_size", n_m if n_m > 0 else 1)))

        mon_scalars[i, 0] = norm_lin(hp, 20.0, 0.0, 100.0)
        mon_scalars[i, 1] = norm_lin(max_hp, 20.0, 1.0, 100.0)
        mon_scalars[i, 2] = max(0.0, hp) / max_hp
        mon_scalars[i, 3] = 0.0 if dead else norm_lin(float(m.get("shields", 0)), 20.0, 0.0, 100.0)
        mon_scalars[i, 4] = 0.0 if dead else norm_lin(float(m.get("poison", 0)), 20.0, 0.0, 100.0)
        mon_scalars[i, 5] = 1.0 if dead else 0.0
        mon_scalars[i, 6] = 0.0 if dead else float(m.get("back_row", 0))
        mon_scalars[i, 7] = 0.0 if dead else float(m.get("stunned", 0))
        mon_scalars[i, 8] = 0.0 if dead else float(m.get("imm_phys", 0))
        mon_scalars[i, 9] = 0.0 if dead else float(m.get("imm_spell", 0))
        mon_scalars[i, 10] = 0.0 if dead else norm_lin(float(m.get("trig_pip", 0)), 20.0, 0.0, 100.0)
        mon_scalars[i, 11] = 0.0 if dead else norm_lin(float(m.get("summon_cnt", 0)), 5.0, 0.0, 10.0)
        mon_scalars[i, 12] = 0.0 if dead else norm_lin(float(m.get("summon_hp", 0)), 20.0, 0.0, 60.0)
        mon_scalars[i, 13] = 0.0 if dead else float(m.get("summon_sz", 0)) / 3.0
        mon_scalars[i, 14] = float(m.get("is_reinforcement", 0))
        mon_scalars[i, 15] = float(slot) / float(max(1, t_size - 1)) if t_size > 1 else 0.0

        mon_size[i] = max(0, int(m.get("size", 0)) + 1)
        mon_slot[i] = max(1, min(MAX_SLOTS, slot + 1))

        if not dead and not is_turn_end:
            mt, mv, mfr, mtgt = _fill_eff(m.get("up_eff"), mon_up_kw[i], mon_up_kw_mask[i])
            mon_up_t[i] = mt
            mon_up_v[i] = mv
            mon_up_fr[i] = mfr
            mon_up_tgt[i] = mtgt

            for s_i, s in enumerate((m.get("sides") or ())[:MAX_SIDES]):
                if not s:
                    continue
                st, sv, sfr, stgt = _fill_eff(s, mon_sides_kw[i, s_i], mon_sides_kw_mask[i, s_i])
                mon_sides_t[i, s_i] = st
                mon_sides_v[i, s_i] = sv
                mon_sides_fr[i, s_i] = sfr
                mon_sides_tgt[i, s_i] = stgt

            tgt_heroes = m.get("tgt_heroes")
            if tgt_heroes is None:
                th = int(m.get("tgt_hero", -1))
                tgt_heroes = [th] if th >= 0 else []
            for th_i, th in enumerate(tgt_heroes):
                if 0 <= int(th) < n_h:
                    mon_tgt_toks[i, th_i] = h_offset + int(th)
                    mon_tgt_mask[i, th_i] = True

            _fill_triggers(
                m.get("traits"),
                mon_trig_ids[i],
                mon_trig_sides[i],
                mon_trig_vals[i],
                mon_trig_mask[i],
                default_scope=1,
            )

    # 4. Abilities table [N_A, ...]
    k_a = max(1, max((_eff_kw_len(a.get("eff")) for a in abilities), default=0))
    k_af = max(1, max((_eff_kw_len(a.get("or_f")) for a in abilities), default=0))
    k_at = max(1, max((_eff_kw_len(a.get("or_t")) for a in abilities), default=0))
    k_ab = max(1, max((_eff_kw_len(a.get("bonus")) for a in abilities), default=0))
    c_a = max(1, max((len(a.get("cost_heroes") or ()) for a in abilities), default=0))

    ab_tok_indices = np.arange(a_offset, a_offset + n_a, dtype=np.int64)
    ab_scalars = np.zeros((n_a, NUM_ABILITY_SCALARS), dtype=np.float32)
    ab_t = np.zeros(n_a, dtype=np.int64)
    ab_v = np.zeros(n_a, dtype=np.float32)
    ab_fr = np.zeros(n_a, dtype=np.int64)
    ab_tgt = np.zeros(n_a, dtype=np.int64)
    ab_kw = np.zeros((n_a, k_a), dtype=np.int64)
    ab_kw_mask = np.zeros((n_a, k_a), dtype=bool)
    ab_or_f_t = np.zeros(n_a, dtype=np.int64)
    ab_or_f_v = np.zeros(n_a, dtype=np.float32)
    ab_or_f_fr = np.zeros(n_a, dtype=np.int64)
    ab_or_f_tgt = np.zeros(n_a, dtype=np.int64)
    ab_or_f_kw = np.zeros((n_a, k_af), dtype=np.int64)
    ab_or_f_kw_mask = np.zeros((n_a, k_af), dtype=bool)
    ab_or_t_t = np.zeros(n_a, dtype=np.int64)
    ab_or_t_v = np.zeros(n_a, dtype=np.float32)
    ab_or_t_fr = np.zeros(n_a, dtype=np.int64)
    ab_or_t_tgt = np.zeros(n_a, dtype=np.int64)
    ab_or_t_kw = np.zeros((n_a, k_at), dtype=np.int64)
    ab_or_t_kw_mask = np.zeros((n_a, k_at), dtype=bool)
    ab_bonus_t = np.zeros(n_a, dtype=np.int64)
    ab_bonus_v = np.zeros(n_a, dtype=np.float32)
    ab_bonus_fr = np.zeros(n_a, dtype=np.int64)
    ab_bonus_tgt = np.zeros(n_a, dtype=np.int64)
    ab_bonus_kw = np.zeros((n_a, k_ab), dtype=np.int64)
    ab_bonus_kw_mask = np.zeros((n_a, k_ab), dtype=bool)
    ab_cost_toks = np.zeros((n_a, c_a), dtype=np.int64)
    ab_cost_mask = np.zeros((n_a, c_a), dtype=bool)

    for i, a in enumerate(abilities):
        tok_type[a_offset + i] = TOK_ABILITY
        is_tac = float(a.get("is_tactic", 0))
        cost_heroes = a.get("cost_heroes") or ()
        ab_scalars[i, 0] = norm_lin(float(a.get("cost", 0)), 5.0, 0.0, 20.0)
        ab_scalars[i, 1] = float(a.get("can_cast", 0))
        ab_scalars[i, 2] = is_tac
        ab_scalars[i, 3] = float(len(cost_heroes)) / 5.0
        ab_scalars[i, 4] = norm_lin(float(a.get("used_turn", 0)), 5.0, 0.0, 20.0)
        t_costs = a.get("tactic_costs") or ()
        for tc_i in range(min(NUM_TACTIC_COST_TYPES, len(t_costs))):
            ab_scalars[i, 5 + tc_i] = float(t_costs[tc_i]) / 4.0

        for ch_i, ch in enumerate(cost_heroes):
            if 0 <= int(ch) < n_h:
                ab_cost_toks[i, ch_i] = h_offset + int(ch)
                ab_cost_mask[i, ch_i] = True

        at, av, afr, atgt = _fill_eff(a.get("eff"), ab_kw[i], ab_kw_mask[i])
        ab_t[i], ab_v[i], ab_fr[i], ab_tgt[i] = at, av, afr, atgt
        if a.get("or_f"):
            ot, ov, ofr, otgt = _fill_eff(a["or_f"], ab_or_f_kw[i], ab_or_f_kw_mask[i])
            ab_or_f_t[i], ab_or_f_v[i], ab_or_f_fr[i], ab_or_f_tgt[i] = ot, ov, ofr, otgt
        if a.get("or_t"):
            ot, ov, ofr, otgt = _fill_eff(a["or_t"], ab_or_t_kw[i], ab_or_t_kw_mask[i])
            ab_or_t_t[i], ab_or_t_v[i], ab_or_t_fr[i], ab_or_t_tgt[i] = ot, ov, ofr, otgt
        if a.get("bonus"):
            bt, bv, bfr, btgt = _fill_eff(a["bonus"], ab_bonus_kw[i], ab_bonus_kw_mask[i])
            ab_bonus_t[i], ab_bonus_v[i], ab_bonus_fr[i], ab_bonus_tgt[i] = bt, bv, bfr, btgt

    # 5. Options table [N_O, ...] (0 rows during combat!)
    k_os = max(1, max((_eff_kw_len(s) for o in options for s in (o.get("sides") or ())[:MAX_SIDES]), default=0))
    t_o = max(1, max((len(o.get("traits") or ()) for o in options), default=0))
    k_o = max(1, max((len(o.get("kw") or ()) for o in options), default=0))
    k_oa = max(1, max((_eff_kw_len((o.get("ab") or o.get("ability") or {}).get("eff")) for o in options), default=0))

    opt_tok_indices = np.arange(o_offset, o_offset + n_o, dtype=np.int64)
    opt_scalars = np.zeros((n_o, NUM_OPTION_SCALARS), dtype=np.float32)
    opt_col = np.zeros(n_o, dtype=np.int64)
    opt_ctype = np.zeros(n_o, dtype=np.int64)
    opt_hero_tok = np.zeros(n_o, dtype=np.int64)
    opt_hero2_tok = np.zeros(n_o, dtype=np.int64)
    opt_mod_side_mask = np.zeros((n_o, MAX_SIDES), dtype=np.float32)
    opt_sides_t = np.zeros((n_o, MAX_SIDES), dtype=np.int64)
    opt_sides_v = np.zeros((n_o, MAX_SIDES), dtype=np.float32)
    opt_sides_fr = np.zeros((n_o, MAX_SIDES), dtype=np.int64)
    opt_sides_tgt = np.zeros((n_o, MAX_SIDES), dtype=np.int64)
    opt_sides_kw = np.zeros((n_o, MAX_SIDES, k_os), dtype=np.int64)
    opt_sides_kw_mask = np.zeros((n_o, MAX_SIDES, k_os), dtype=bool)
    opt_trig_ids = np.zeros((n_o, t_o, NUM_TRIG_IDS), dtype=np.int64)
    opt_trig_sides = np.zeros((n_o, t_o, MAX_SIDES), dtype=np.float32)
    opt_trig_vals = np.zeros((n_o, t_o, NUM_TRIG_VALS), dtype=np.float32)
    opt_trig_mask = np.zeros((n_o, t_o), dtype=bool)
    opt_kw = np.zeros((n_o, k_o), dtype=np.int64)
    opt_kw_mask = np.zeros((n_o, k_o), dtype=bool)
    opt_ab_t = np.zeros(n_o, dtype=np.int64)
    opt_ab_v = np.zeros(n_o, dtype=np.float32)
    opt_ab_fr = np.zeros(n_o, dtype=np.int64)
    opt_ab_tgt = np.zeros(n_o, dtype=np.int64)
    opt_ab_kw = np.zeros((n_o, k_oa), dtype=np.int64)
    opt_ab_kw_mask = np.zeros((n_o, k_oa), dtype=bool)
    opt_ab_cost = np.zeros(n_o, dtype=np.float32)
    opt_ab_tactic_costs = np.zeros((n_o, 1 + NUM_TACTIC_COST_TYPES), dtype=np.float32)

    _SUB_SCALES = (5.0, 10.0, 5.0, 10.0, 5.0, 10.0, 5.0, 5.0, 5.0, 5.0, 20.0)
    for i, o in enumerate(options):
        tok_type[o_offset + i] = TOK_OPTION
        otype = int(o.get("type", 3))
        if 0 <= otype < 9:
            opt_scalars[i, otype] = 1.0
        opt_sides = o.get("sides") or ()
        any_opt_side = any(bool(s) for s in opt_sides)
        opt_ab = o.get("ab") or o.get("ability")

        opt_scalars[i, 9] = norm_lin(float(o.get("tier", 0)), 3.0, -10.0, 15.0)
        opt_scalars[i, 10] = float(o.get("slot_idx", 0)) / 3.0
        opt_scalars[i, 11] = float(o.get("is_potion", 0))
        opt_scalars[i, 12] = norm_lin(float(o.get("mod_tier", 0.0)), 5.0, -15.0, 15.0)
        opt_scalars[i, 13] = norm_lin(float(o.get("max_hp", 0)), 10.0, -20.0, 40.0)
        opt_scalars[i, 14] = 1.0 if any_opt_side else 0.0
        opt_scalars[i, 15] = 1.0 if opt_ab else 0.0

        sub_c = o.get("sub_counts") or ()
        for sc_i in range(min(11, len(sub_c))):
            opt_scalars[i, 16 + sc_i] = norm_lin(float(sub_c[sc_i]), _SUB_SCALES[sc_i], -20.0, 100.0)

        opt_col[i] = max(0, int(o.get("col", -1)) + 1)
        opt_ctype[i] = max(0, int(o.get("choosable_type", -1)) + 1)
        h_idx = int(o.get("hero_idx", -1))
        h2_idx = int(o.get("hero2_idx", -1))
        opt_hero_tok[i] = (h_offset + h_idx) if (0 <= h_idx < n_h) else 0
        opt_hero2_tok[i] = (h_offset + h2_idx) if (0 <= h2_idx < n_h) else 0

        msm = o.get("mod_side_mask") or ()
        for ms_i in range(min(MAX_SIDES, len(msm))):
            opt_mod_side_mask[i, ms_i] = 1.0 if float(msm[ms_i]) > 0.0 else 0.0

        for s_i, s in enumerate(opt_sides[:MAX_SIDES]):
            if not s:
                continue
            st, sv, sfr, stgt = _fill_eff(s, opt_sides_kw[i, s_i], opt_sides_kw_mask[i, s_i])
            opt_sides_t[i, s_i] = st
            opt_sides_v[i, s_i] = sv
            opt_sides_fr[i, s_i] = sfr
            opt_sides_tgt[i, s_i] = stgt

        _fill_triggers(
            o.get("traits"),
            opt_trig_ids[i],
            opt_trig_sides[i],
            opt_trig_vals[i],
            opt_trig_mask[i],
            default_scope=8 if otype == 2 else 1,
        )
        for k_i, k in enumerate(o.get("kw") or ()):
            opt_kw[i, k_i] = int(k) + 1
            opt_kw_mask[i, k_i] = True

        if opt_ab:
            at, av, afr, atgt = _fill_eff(opt_ab.get("eff"), opt_ab_kw[i], opt_ab_kw_mask[i])
            opt_ab_t[i], opt_ab_v[i], opt_ab_fr[i], opt_ab_tgt[i] = at, av, afr, atgt
            opt_ab_cost[i] = norm_lin(float(opt_ab.get("cost", 0)), 5.0, 0.0, 20.0)
            opt_ab_tactic_costs[i, 0] = float(opt_ab.get("is_tactic", 0))
            o_t_costs = opt_ab.get("tactic_costs") or ()
            for tc_i in range(min(NUM_TACTIC_COST_TYPES, len(o_t_costs))):
                opt_ab_tactic_costs[i, 1 + tc_i] = float(o_t_costs[tc_i]) / 4.0

    # 6. Legal actions [A, ...]
    n_act = max(1, len(actions))
    g_act = max(1, max((len(a.get("hit_h") or ()) + len(a.get("hit_m") or ()) for a in actions), default=0))
    act_kind = np.zeros(n_act, dtype=np.int64)
    act_src_tok = np.zeros(n_act, dtype=np.int64)
    act_src_hero_idx = np.zeros(n_act, dtype=np.int64)
    act_src_is_hero = np.zeros(n_act, dtype=bool)
    act_tgt_tok = np.zeros(n_act, dtype=np.int64)
    act_tgt_toks = np.zeros((n_act, g_act), dtype=np.int64)
    act_prior = np.zeros(n_act, dtype=np.float32)
    act_preview = np.zeros((n_act, NUM_ACT_PREVIEW), dtype=np.float32)
    act_mask = np.zeros(n_act, dtype=bool)

    _PREVIEW_SCALES = (
        10.0, 10.0, 1.0, 10.0, 10.0, 5.0, 5.0, 5.0,
        10.0, 10.0, 5.0, 10.0, 5.0, 5.0, 10.0, 1.0,
    )
    for i, act in enumerate(actions):
        act_mask[i] = True
        act_kind[i] = int(act.get("kind", 0))
        st = int(act.get("src_type", 0))
        si = int(act.get("src_idx", 0))
        if st == 1 and 0 <= si < n_h:
            act_src_tok[i] = h_offset + si
            act_src_hero_idx[i] = si
            act_src_is_hero[i] = True
        elif st == 2 and 0 <= si < n_a:
            act_src_tok[i] = a_offset + si
        elif st == 3 and 0 <= si < n_o:
            act_src_tok[i] = o_offset + si
            prior_v = float(options[si].get("prior", 0.0))
            act_prior[i] = float(np.clip(prior_v, -2.5, 2.5)) if math.isfinite(prior_v) else 0.0
        else:
            act_src_tok[i] = 0

        tt = int(act.get("tgt_type", 0))
        ti = int(act.get("tgt_idx", -1))
        if tt == 1 and 0 <= ti < n_h:
            act_tgt_tok[i] = h_offset + ti
        elif tt == 2 and 0 <= ti < n_m:
            act_tgt_tok[i] = m_offset + ti
            tok_mask[m_offset + ti] = True
        else:
            act_tgt_tok[i] = 0

        hits = [h_offset + int(hi) for hi in act.get("hit_h", ()) if 0 <= int(hi) < n_h]
        for mi in act.get("hit_m", ()):
            if 0 <= int(mi) < n_m:
                hits.append(m_offset + int(mi))
                tok_mask[m_offset + int(mi)] = True
        if not hits and act_tgt_tok[i] > 0:
            hits = [int(act_tgt_tok[i])]
        for h_i, tok_i in enumerate(hits):
            act_tgt_toks[i, h_i] = tok_i

        prev = act.get("preview")
        if prev:
            for p_i in range(min(NUM_ACT_PREVIEW, len(prev))):
                act_preview[i, p_i] = norm_lin(float(prev[p_i]), _PREVIEW_SCALES[p_i], -30.0, 30.0)

    # Scripted value features: raw-state linear terms for turn_value prior.
    hero_hp_total = 0.0
    hero_die_mean_sum = 0.0
    hero_alive = 0.0
    hero_shields_total = 0.0
    hero_poison_total = 0.0
    for h in heroes:
        if int(h.get("dead", 0) or 0) != 0:
            continue
        hero_alive += 1.0
        hero_hp_total += max(0.0, float(h.get("hp", 0) or 0))
        hero_shields_total += max(0.0, float(h.get("shields", 0) or 0))
        hero_poison_total += max(0.0, float(h.get("poison", 0) or 0))
        hsides = h.get("sides") or []
        if hsides:
            hero_die_mean_sum += float(np.mean([float(s.get("val", 0.0) or 0.0) for s in hsides]))
    mon_hp_total = 0.0
    mon_die_mean_sum = 0.0
    mon_alive = 0.0
    for m in monsters:
        if int(m.get("dead", 0) or 0) != 0 or int(m.get("is_reinforcement", 0) or 0) != 0:
            continue
        mon_alive += 1.0
        mon_hp_total += max(0.0, float(m.get("hp", 0) or 0))
        msides = m.get("sides") or []
        if msides:
            mon_die_mean_sum += float(np.mean([float(s.get("val", 0.0) or 0.0) for s in msides]))
    # Mana is clipped to max_mana at end of turn; value stored mana up to the cap only.
    mana_now = max(0.0, float(obs.get("mana", 0) or 0))
    mana_cap = max(1.0, float(obs.get("max_mana", 3) or 3))
    retained_mana = min(mana_now, mana_cap)
    turn_script_features = np.array(
        [
            hero_hp_total,
            hero_die_mean_sum,
            mon_hp_total,
            mon_die_mean_sum,
            hero_alive,
            mon_alive,
            hero_shields_total,
            hero_poison_total,
            retained_mana / 5.0,
        ],
        dtype=np.float32,
    )

    return EncodedObs(
        phase_id=phase_id,
        is_turn_end=is_turn_end,
        tok_type=tok_type,
        tok_mask=tok_mask,
        global_vec=global_vec,
        mod_trig_ids=mod_trig_ids,
        mod_trig_sides=mod_trig_sides,
        mod_trig_vals=mod_trig_vals,
        mod_trig_mask=mod_trig_mask,
        hero_tok_indices=hero_tok_indices,
        hero_alive_mask=hero_alive_mask,
        hero_reroll_mask=hero_reroll_mask,
        hero_scalars=hero_scalars,
        hero_col=hero_col,
        hero_size=hero_size,
        hero_slot=hero_slot,
        hero_up_idx=hero_up_idx,
        hero_sides_t=hero_sides_t,
        hero_sides_v=hero_sides_v,
        hero_sides_fr=hero_sides_fr,
        hero_sides_tgt=hero_sides_tgt,
        hero_sides_orig_t=hero_sides_orig_t,
        hero_sides_orig_v=hero_sides_orig_v,
        hero_sides_base_val=hero_sides_base_val,
        hero_sides_nonblank=hero_sides_nonblank,
        hero_sides_kw=hero_sides_kw,
        hero_sides_kw_mask=hero_sides_kw_mask,
        hero_trig_ids=hero_trig_ids,
        hero_trig_sides=hero_trig_sides,
        hero_trig_vals=hero_trig_vals,
        hero_trig_mask=hero_trig_mask,
        mon_tok_indices=mon_tok_indices,
        mon_scalars=mon_scalars,
        mon_size=mon_size,
        mon_slot=mon_slot,
        mon_up_t=mon_up_t,
        mon_up_v=mon_up_v,
        mon_up_fr=mon_up_fr,
        mon_up_tgt=mon_up_tgt,
        mon_up_kw=mon_up_kw,
        mon_up_kw_mask=mon_up_kw_mask,
        mon_sides_t=mon_sides_t,
        mon_sides_v=mon_sides_v,
        mon_sides_fr=mon_sides_fr,
        mon_sides_tgt=mon_sides_tgt,
        mon_sides_kw=mon_sides_kw,
        mon_sides_kw_mask=mon_sides_kw_mask,
        mon_tgt_toks=mon_tgt_toks,
        mon_tgt_mask=mon_tgt_mask,
        mon_trig_ids=mon_trig_ids,
        mon_trig_sides=mon_trig_sides,
        mon_trig_vals=mon_trig_vals,
        mon_trig_mask=mon_trig_mask,
        ab_tok_indices=ab_tok_indices,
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
        opt_tok_indices=opt_tok_indices,
        opt_scalars=opt_scalars,
        opt_col=opt_col,
        opt_ctype=opt_ctype,
        opt_hero_tok=opt_hero_tok,
        opt_hero2_tok=opt_hero2_tok,
        opt_mod_side_mask=opt_mod_side_mask,
        opt_sides_t=opt_sides_t,
        opt_sides_v=opt_sides_v,
        opt_sides_fr=opt_sides_fr,
        opt_sides_tgt=opt_sides_tgt,
        opt_sides_kw=opt_sides_kw,
        opt_sides_kw_mask=opt_sides_kw_mask,
        opt_trig_ids=opt_trig_ids,
        opt_trig_sides=opt_trig_sides,
        opt_trig_vals=opt_trig_vals,
        opt_trig_mask=opt_trig_mask,
        opt_kw=opt_kw,
        opt_kw_mask=opt_kw_mask,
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
        act_src_hero_idx=act_src_hero_idx,
        act_src_is_hero=act_src_is_hero,
        act_tgt_tok=act_tgt_tok,
        act_tgt_toks=act_tgt_toks,
        act_prior=act_prior,
        act_preview=act_preview,
        act_mask=act_mask,
        turn_script_features=turn_script_features,
    )


def collate_obs(batch: list[EncodedObs], device: torch.device) -> dict[str, torch.Tensor]:
    """Collate a list of compact EncodedObs into dynamically ragged-padded batched tensors."""
    B = len(batch)
    max_T = max(o.tok_type.shape[0] for o in batch)
    max_H = max(1, max(o.hero_tok_indices.shape[0] for o in batch))
    max_M = max(o.mon_tok_indices.shape[0] for o in batch)
    max_Ab = max(o.ab_tok_indices.shape[0] for o in batch)
    max_O = max(o.opt_tok_indices.shape[0] for o in batch)
    max_Act = max(1, max(o.act_mask.shape[0] for o in batch))

    def pad_ragged(arrs: list[np.ndarray], target_dims: tuple[int, ...], dtype: np.dtype) -> torch.Tensor:
        out = np.zeros((B,) + target_dims, dtype=dtype)
        if all(d > 0 for d in target_dims):
            for i, a in enumerate(arrs):
                if all(s > 0 for s in a.shape):
                    slices = (i,) + tuple(slice(0, s) for s in a.shape)
                    out[slices] = a
        return torch.from_numpy(out).to(device)

    def max_dim(arrs: list[np.ndarray], axis: int, min_val: int = 1) -> int:
        return max(min_val, max((a.shape[axis] for a in arrs), default=min_val))

    def make_valid_mask(arrs: list[np.ndarray], length: int) -> torch.Tensor:
        out = np.zeros((B, length), dtype=bool)
        if length > 0:
            for i, a in enumerate(arrs):
                if a.shape[0] > 0:
                    out[i, : a.shape[0]] = True
        return torch.from_numpy(out).to(device)

    max_mod = max_dim([o.mod_trig_mask for o in batch], 0)
    max_kh = max_dim([o.hero_sides_kw for o in batch], 2)
    max_th = max_dim([o.hero_trig_mask for o in batch], 1)

    max_kmu = max_dim([o.mon_up_kw for o in batch], 1)
    max_kms = max_dim([o.mon_sides_kw for o in batch], 2)
    max_gm = max_dim([o.mon_tgt_mask for o in batch], 1)
    max_tm = max_dim([o.mon_trig_mask for o in batch], 1)

    max_ka = max_dim([o.ab_kw for o in batch], 1)
    max_kaf = max_dim([o.ab_or_f_kw for o in batch], 1)
    max_kat = max_dim([o.ab_or_t_kw for o in batch], 1)
    max_kab = max_dim([o.ab_bonus_kw for o in batch], 1)
    max_ca = max_dim([o.ab_cost_mask for o in batch], 1)

    max_kos = max_dim([o.opt_sides_kw for o in batch], 2)
    max_to = max_dim([o.opt_trig_mask for o in batch], 1)
    max_ko = max_dim([o.opt_kw for o in batch], 1)
    max_koa = max_dim([o.opt_ab_kw for o in batch], 1)
    max_gact = max_dim([o.act_tgt_toks for o in batch], 1)

    return {
        "phase_id": torch.tensor([o.phase_id for o in batch], dtype=torch.long, device=device),
        "is_turn_end": torch.tensor([o.is_turn_end for o in batch], dtype=torch.bool, device=device),
        "turn_script_features": torch.from_numpy(
            np.stack([o.turn_script_features for o in batch])
        ).to(device),
        "tok_type": pad_ragged([o.tok_type for o in batch], (max_T,), np.int64),
        "tok_mask": pad_ragged([o.tok_mask for o in batch], (max_T,), bool),
        "global_vec": torch.from_numpy(np.stack([o.global_vec for o in batch])).to(device),
        "mod_trig_ids": pad_ragged([o.mod_trig_ids for o in batch], (max_mod, NUM_TRIG_IDS), np.int64),
        "mod_trig_sides": pad_ragged([o.mod_trig_sides for o in batch], (max_mod, MAX_SIDES), np.float32),
        "mod_trig_vals": pad_ragged([o.mod_trig_vals for o in batch], (max_mod, NUM_TRIG_VALS), np.float32),
        "mod_trig_mask": pad_ragged([o.mod_trig_mask for o in batch], (max_mod,), bool),
        # Heroes [B, max_H, ...]
        "hero_valid_mask": make_valid_mask([o.hero_tok_indices for o in batch], max_H),
        "hero_tok_indices": pad_ragged([o.hero_tok_indices for o in batch], (max_H,), np.int64),
        "hero_alive_mask": pad_ragged([o.hero_alive_mask for o in batch], (max_H,), bool),
        "hero_reroll_mask": pad_ragged([o.hero_reroll_mask for o in batch], (max_H,), bool),
        "hero_scalars": pad_ragged([o.hero_scalars for o in batch], (max_H, NUM_HERO_SCALARS), np.float32),
        "hero_col": pad_ragged([o.hero_col for o in batch], (max_H,), np.int64),
        "hero_size": pad_ragged([o.hero_size for o in batch], (max_H,), np.int64),
        "hero_slot": pad_ragged([o.hero_slot for o in batch], (max_H,), np.int64),
        "hero_up_idx": pad_ragged([o.hero_up_idx for o in batch], (max_H,), np.int64),
        "hero_sides_t": pad_ragged([o.hero_sides_t for o in batch], (max_H, MAX_SIDES), np.int64),
        "hero_sides_v": pad_ragged([o.hero_sides_v for o in batch], (max_H, MAX_SIDES), np.float32),
        "hero_sides_fr": pad_ragged([o.hero_sides_fr for o in batch], (max_H, MAX_SIDES), np.int64),
        "hero_sides_tgt": pad_ragged([o.hero_sides_tgt for o in batch], (max_H, MAX_SIDES), np.int64),
        "hero_sides_orig_t": pad_ragged([o.hero_sides_orig_t for o in batch], (max_H, MAX_SIDES), np.int64),
        "hero_sides_orig_v": pad_ragged([o.hero_sides_orig_v for o in batch], (max_H, MAX_SIDES), np.float32),
        "hero_sides_base_val": pad_ragged([o.hero_sides_base_val for o in batch], (max_H, MAX_SIDES), np.float32),
        "hero_sides_nonblank": pad_ragged([o.hero_sides_nonblank for o in batch], (max_H, MAX_SIDES), bool),
        "hero_sides_kw": pad_ragged([o.hero_sides_kw for o in batch], (max_H, MAX_SIDES, max_kh), np.int64),
        "hero_sides_kw_mask": pad_ragged([o.hero_sides_kw_mask for o in batch], (max_H, MAX_SIDES, max_kh), bool),
        "hero_trig_ids": pad_ragged([o.hero_trig_ids for o in batch], (max_H, max_th, NUM_TRIG_IDS), np.int64),
        "hero_trig_sides": pad_ragged([o.hero_trig_sides for o in batch], (max_H, max_th, MAX_SIDES), np.float32),
        "hero_trig_vals": pad_ragged([o.hero_trig_vals for o in batch], (max_H, max_th, NUM_TRIG_VALS), np.float32),
        "hero_trig_mask": pad_ragged([o.hero_trig_mask for o in batch], (max_H, max_th), bool),
        # Monsters [B, max_M, ...]
        "mon_valid_mask": make_valid_mask([o.mon_tok_indices for o in batch], max_M),
        "mon_tok_indices": pad_ragged([o.mon_tok_indices for o in batch], (max_M,), np.int64),
        "mon_scalars": pad_ragged([o.mon_scalars for o in batch], (max_M, NUM_MONSTER_SCALARS), np.float32),
        "mon_size": pad_ragged([o.mon_size for o in batch], (max_M,), np.int64),
        "mon_slot": pad_ragged([o.mon_slot for o in batch], (max_M,), np.int64),
        "mon_up_t": pad_ragged([o.mon_up_t for o in batch], (max_M,), np.int64),
        "mon_up_v": pad_ragged([o.mon_up_v for o in batch], (max_M,), np.float32),
        "mon_up_fr": pad_ragged([o.mon_up_fr for o in batch], (max_M,), np.int64),
        "mon_up_tgt": pad_ragged([o.mon_up_tgt for o in batch], (max_M,), np.int64),
        "mon_up_kw": pad_ragged([o.mon_up_kw for o in batch], (max_M, max_kmu), np.int64),
        "mon_up_kw_mask": pad_ragged([o.mon_up_kw_mask for o in batch], (max_M, max_kmu), bool),
        "mon_sides_t": pad_ragged([o.mon_sides_t for o in batch], (max_M, MAX_SIDES), np.int64),
        "mon_sides_v": pad_ragged([o.mon_sides_v for o in batch], (max_M, MAX_SIDES), np.float32),
        "mon_sides_fr": pad_ragged([o.mon_sides_fr for o in batch], (max_M, MAX_SIDES), np.int64),
        "mon_sides_tgt": pad_ragged([o.mon_sides_tgt for o in batch], (max_M, MAX_SIDES), np.int64),
        "mon_sides_kw": pad_ragged([o.mon_sides_kw for o in batch], (max_M, MAX_SIDES, max_kms), np.int64),
        "mon_sides_kw_mask": pad_ragged([o.mon_sides_kw_mask for o in batch], (max_M, MAX_SIDES, max_kms), bool),
        "mon_tgt_toks": pad_ragged([o.mon_tgt_toks for o in batch], (max_M, max_gm), np.int64),
        "mon_tgt_mask": pad_ragged([o.mon_tgt_mask for o in batch], (max_M, max_gm), bool),
        "mon_trig_ids": pad_ragged([o.mon_trig_ids for o in batch], (max_M, max_tm, NUM_TRIG_IDS), np.int64),
        "mon_trig_sides": pad_ragged([o.mon_trig_sides for o in batch], (max_M, max_tm, MAX_SIDES), np.float32),
        "mon_trig_vals": pad_ragged([o.mon_trig_vals for o in batch], (max_M, max_tm, NUM_TRIG_VALS), np.float32),
        "mon_trig_mask": pad_ragged([o.mon_trig_mask for o in batch], (max_M, max_tm), bool),
        # Abilities [B, max_Ab, ...]
        "ab_valid_mask": make_valid_mask([o.ab_tok_indices for o in batch], max_Ab),
        "ab_tok_indices": pad_ragged([o.ab_tok_indices for o in batch], (max_Ab,), np.int64),
        "ab_scalars": pad_ragged([o.ab_scalars for o in batch], (max_Ab, NUM_ABILITY_SCALARS), np.float32),
        "ab_t": pad_ragged([o.ab_t for o in batch], (max_Ab,), np.int64),
        "ab_v": pad_ragged([o.ab_v for o in batch], (max_Ab,), np.float32),
        "ab_fr": pad_ragged([o.ab_fr for o in batch], (max_Ab,), np.int64),
        "ab_tgt": pad_ragged([o.ab_tgt for o in batch], (max_Ab,), np.int64),
        "ab_kw": pad_ragged([o.ab_kw for o in batch], (max_Ab, max_ka), np.int64),
        "ab_kw_mask": pad_ragged([o.ab_kw_mask for o in batch], (max_Ab, max_ka), bool),
        "ab_or_f_t": pad_ragged([o.ab_or_f_t for o in batch], (max_Ab,), np.int64),
        "ab_or_f_v": pad_ragged([o.ab_or_f_v for o in batch], (max_Ab,), np.float32),
        "ab_or_f_fr": pad_ragged([o.ab_or_f_fr for o in batch], (max_Ab,), np.int64),
        "ab_or_f_tgt": pad_ragged([o.ab_or_f_tgt for o in batch], (max_Ab,), np.int64),
        "ab_or_f_kw": pad_ragged([o.ab_or_f_kw for o in batch], (max_Ab, max_kaf), np.int64),
        "ab_or_f_kw_mask": pad_ragged([o.ab_or_f_kw_mask for o in batch], (max_Ab, max_kaf), bool),
        "ab_or_t_t": pad_ragged([o.ab_or_t_t for o in batch], (max_Ab,), np.int64),
        "ab_or_t_v": pad_ragged([o.ab_or_t_v for o in batch], (max_Ab,), np.float32),
        "ab_or_t_fr": pad_ragged([o.ab_or_t_fr for o in batch], (max_Ab,), np.int64),
        "ab_or_t_tgt": pad_ragged([o.ab_or_t_tgt for o in batch], (max_Ab,), np.int64),
        "ab_or_t_kw": pad_ragged([o.ab_or_t_kw for o in batch], (max_Ab, max_kat), np.int64),
        "ab_or_t_kw_mask": pad_ragged([o.ab_or_t_kw_mask for o in batch], (max_Ab, max_kat), bool),
        "ab_bonus_t": pad_ragged([o.ab_bonus_t for o in batch], (max_Ab,), np.int64),
        "ab_bonus_v": pad_ragged([o.ab_bonus_v for o in batch], (max_Ab,), np.float32),
        "ab_bonus_fr": pad_ragged([o.ab_bonus_fr for o in batch], (max_Ab,), np.int64),
        "ab_bonus_tgt": pad_ragged([o.ab_bonus_tgt for o in batch], (max_Ab,), np.int64),
        "ab_bonus_kw": pad_ragged([o.ab_bonus_kw for o in batch], (max_Ab, max_kab), np.int64),
        "ab_bonus_kw_mask": pad_ragged([o.ab_bonus_kw_mask for o in batch], (max_Ab, max_kab), bool),
        "ab_cost_toks": pad_ragged([o.ab_cost_toks for o in batch], (max_Ab, max_ca), np.int64),
        "ab_cost_mask": pad_ragged([o.ab_cost_mask for o in batch], (max_Ab, max_ca), bool),
        # Options [B, max_O, ...]
        "opt_valid_mask": make_valid_mask([o.opt_tok_indices for o in batch], max_O),
        "opt_tok_indices": pad_ragged([o.opt_tok_indices for o in batch], (max_O,), np.int64),
        "opt_scalars": pad_ragged([o.opt_scalars for o in batch], (max_O, NUM_OPTION_SCALARS), np.float32),
        "opt_col": pad_ragged([o.opt_col for o in batch], (max_O,), np.int64),
        "opt_ctype": pad_ragged([o.opt_ctype for o in batch], (max_O,), np.int64),
        "opt_hero_tok": pad_ragged([o.opt_hero_tok for o in batch], (max_O,), np.int64),
        "opt_hero2_tok": pad_ragged([o.opt_hero2_tok for o in batch], (max_O,), np.int64),
        "opt_mod_side_mask": pad_ragged([o.opt_mod_side_mask for o in batch], (max_O, MAX_SIDES), np.float32),
        "opt_sides_t": pad_ragged([o.opt_sides_t for o in batch], (max_O, MAX_SIDES), np.int64),
        "opt_sides_v": pad_ragged([o.opt_sides_v for o in batch], (max_O, MAX_SIDES), np.float32),
        "opt_sides_fr": pad_ragged([o.opt_sides_fr for o in batch], (max_O, MAX_SIDES), np.int64),
        "opt_sides_tgt": pad_ragged([o.opt_sides_tgt for o in batch], (max_O, MAX_SIDES), np.int64),
        "opt_sides_kw": pad_ragged([o.opt_sides_kw for o in batch], (max_O, MAX_SIDES, max_kos), np.int64),
        "opt_sides_kw_mask": pad_ragged([o.opt_sides_kw_mask for o in batch], (max_O, MAX_SIDES, max_kos), bool),
        "opt_trig_ids": pad_ragged([o.opt_trig_ids for o in batch], (max_O, max_to, NUM_TRIG_IDS), np.int64),
        "opt_trig_sides": pad_ragged([o.opt_trig_sides for o in batch], (max_O, max_to, MAX_SIDES), np.float32),
        "opt_trig_vals": pad_ragged([o.opt_trig_vals for o in batch], (max_O, max_to, NUM_TRIG_VALS), np.float32),
        "opt_trig_mask": pad_ragged([o.opt_trig_mask for o in batch], (max_O, max_to), bool),
        "opt_kw": pad_ragged([o.opt_kw for o in batch], (max_O, max_ko), np.int64),
        "opt_kw_mask": pad_ragged([o.opt_kw_mask for o in batch], (max_O, max_ko), bool),
        "opt_ab_t": pad_ragged([o.opt_ab_t for o in batch], (max_O,), np.int64),
        "opt_ab_v": pad_ragged([o.opt_ab_v for o in batch], (max_O,), np.float32),
        "opt_ab_fr": pad_ragged([o.opt_ab_fr for o in batch], (max_O,), np.int64),
        "opt_ab_tgt": pad_ragged([o.opt_ab_tgt for o in batch], (max_O,), np.int64),
        "opt_ab_kw": pad_ragged([o.opt_ab_kw for o in batch], (max_O, max_koa), np.int64),
        "opt_ab_kw_mask": pad_ragged([o.opt_ab_kw_mask for o in batch], (max_O, max_koa), bool),
        "opt_ab_cost": pad_ragged([o.opt_ab_cost for o in batch], (max_O,), np.float32),
        "opt_ab_tactic_costs": pad_ragged([o.opt_ab_tactic_costs for o in batch], (max_O, 1 + NUM_TACTIC_COST_TYPES), np.float32),
        # Actions [B, max_Act, ...]
        "act_kind": pad_ragged([o.act_kind for o in batch], (max_Act,), np.int64),
        "act_src_tok": pad_ragged([o.act_src_tok for o in batch], (max_Act,), np.int64),
        "act_src_hero_idx": pad_ragged([o.act_src_hero_idx for o in batch], (max_Act,), np.int64),
        "act_src_is_hero": pad_ragged([o.act_src_is_hero for o in batch], (max_Act,), bool),
        "act_tgt_tok": pad_ragged([o.act_tgt_tok for o in batch], (max_Act,), np.int64),
        "act_tgt_toks": pad_ragged([o.act_tgt_toks for o in batch], (max_Act, max_gact), np.int64),
        "act_prior": pad_ragged([o.act_prior for o in batch], (max_Act,), np.float32),
        "act_preview": pad_ragged([o.act_preview for o in batch], (max_Act, NUM_ACT_PREVIEW), np.float32),
        "act_mask": pad_ragged([o.act_mask for o in batch], (max_Act,), bool),
    }
