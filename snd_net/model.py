"""Compact Entity Transformer policy-value network for SND-Net.

Key architectural principles:
1. Game-Engine AST Primitive Composition (`EffEncoder` + `TriggerEncoder`):
   Traits, buffs, items, and global modifiers share a single primitive vocabulary
   (Scope, Timing, Condition, Atomic Op, EffType, Keyword specs) with zero hash
   collisions and small-variance embedding initialization for rare/unseen items.
2. Type-Segmented Dense Encoding:
   Heroes [B, H], Monsters [B, M], Abilities [B, A], and Options [B, O] are encoded
   only on their active per-type tables (completely skipping empty tables such as
   Options during combat), then scattered into [B, T, d_model] for FiLM Attention.
3. Role-Tagged Additive Sub-Encoders & De-Duplicated Die Sides:
   Eliminates 800+-dim sparse concatenations (`opt_detail_in`, `ab_proj`) and
   redundant die-face copies (`up_flag_emb` inside `Q(h, s)`, `src_face_feat` in
   `act_scorer`), cutting input-layer projection/embedding parameters by ~45%.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from snd_net.tokenizer import (
    GLOBAL_IN_BATTLE_IDX,
    GLOBAL_REROLLS_IDX,
    MAX_SIDES,
    MAX_SLOTS,
    NUM_ABILITY_SCALARS,
    NUM_ACT_PREVIEW,
    NUM_GLOBAL_SCALARS,
    NUM_HERO_SCALARS,
    NUM_MONSTER_SCALARS,
    NUM_OPTION_SCALARS,
    NUM_TACTIC_COST_TYPES,
    NUM_TRIG_CONDS,
    NUM_TRIG_OPS,
    NUM_TRIG_SCOPES,
    NUM_TRIG_WHENS,
)


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 512
    num_eff_types: int = 40
    num_keywords: int = 256
    num_hero_cols: int = 32
    num_ent_sizes: int = 8
    num_cond_reqs: int = 64
    num_bonus_types: int = 32
    num_allow_types: int = 32
    kw_specs: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def _apply_meta(cls, cfg: "ModelConfig", meta: dict[str, object] | None) -> "ModelConfig":
        if meta:
            cfg.num_eff_types = max(40, int(meta["num_eff_types"]) + 2)
            cfg.num_keywords = max(256, int(meta["num_keywords"]) + 2)
            cfg.num_hero_cols = max(32, int(meta["num_hero_cols"]) + 2)
            cfg.num_ent_sizes = max(8, int(meta["num_ent_sizes"]) + 2)
            cfg.num_cond_reqs = max(64, int(meta.get("num_cond_reqs", 62)) + 2)
            cfg.num_bonus_types = max(32, int(meta.get("num_bonus_types", 30)) + 2)
            cfg.num_allow_types = max(32, int(meta.get("num_allow_types", 30)) + 2)
            raw_specs = meta.get("kw_specs") or ()
            cfg.kw_specs = tuple(tuple(int(x) for x in row) for row in raw_specs)
        return cfg

    @classmethod
    def cpu_test(cls, meta: dict[str, object] | None = None) -> "ModelConfig":
        return cls._apply_meta(cls(d_model=128, n_layers=3, n_heads=4, d_ff=512), meta)

    @classmethod
    def rtx4060(cls, meta: dict[str, object] | None = None) -> "ModelConfig":
        return cls._apply_meta(cls(d_model=192, n_layers=4, n_heads=6, d_ff=768), meta)


def _init_emb(emb: nn.Embedding, std: float = 0.02) -> None:
    nn.init.normal_(emb.weight, mean=0.0, std=std)
    if emb.padding_idx is not None:
        with torch.no_grad():
            emb.weight[emb.padding_idx].zero_()


class EffEncoder(nn.Module):
    """Encodes an Eff (EffType + value + primitive-decomposed Keywords + friendly + targetingType) into d_model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dk = cfg.d_model // 2
        self.eff_emb = nn.Embedding(cfg.num_eff_types, dk, padding_idx=0)
        # Small free ID residual (std=0.01) so rare/long-tail keywords are dominated by engine primitive composition
        self.kw_res_emb = nn.Embedding(cfg.num_keywords, dk, padding_idx=0)
        self.kw_ref_emb = nn.Embedding(cfg.num_keywords, dk // 2, padding_idx=0)
        self.kw_cond_emb = nn.Embedding(cfg.num_cond_reqs, dk // 2, padding_idx=0)
        self.kw_bonus_emb = nn.Embedding(cfg.num_bonus_types, dk // 2, padding_idx=0)
        self.kw_allow_emb = nn.Embedding(cfg.num_allow_types, dk // 4, padding_idx=0)
        prim_dim = (dk // 2) + (dk // 2) + 1 + (dk // 2) + (dk // 4) + 1 + (dk // 2) * 3
        self.kw_meta_proj = nn.Linear(prim_dim, dk, bias=False)
        self.fr_emb = nn.Embedding(2, cfg.d_model // 8)
        self.tgt_emb = nn.Embedding(16, cfg.d_model // 8, padding_idx=0)
        self.proj = nn.Linear(cfg.d_model + 1 + 2 * (cfg.d_model // 8), cfg.d_model)

        _init_emb(self.eff_emb, 0.02)
        _init_emb(self.kw_res_emb, 0.01)
        _init_emb(self.kw_ref_emb, 0.02)
        _init_emb(self.kw_cond_emb, 0.02)
        _init_emb(self.kw_bonus_emb, 0.02)
        _init_emb(self.kw_allow_emb, 0.02)
        _init_emb(self.fr_emb, 0.02)
        _init_emb(self.tgt_emb, 0.02)

        kw_table = torch.zeros(cfg.num_keywords, 10, dtype=torch.long)
        for i, row in enumerate(cfg.kw_specs):
            if i + 1 < cfg.num_keywords and len(row) == 10:
                kw_table[i + 1] = torch.tensor(row, dtype=torch.long)
        self.register_buffer("kw_meta_table", kw_table)

    def kw_table(self) -> torch.Tensor:
        """Compute primitive-composed keyword embedding table [num_keywords, d_model // 2]."""
        t = self.kw_meta_table
        cond_e = self.kw_cond_emb(t[:, 0])
        bonus_e = self.kw_bonus_emb(t[:, 1])
        bonus_amt = (t[:, 2].float() / 5.0).clamp(-4.0, 4.0).unsqueeze(-1)
        tgt_req_e = self.kw_cond_emb(t[:, 3])
        allow_e = self.kw_allow_emb(t[:, 4])
        double_act = t[:, 5].float().unsqueeze(-1)
        meta_e = self.kw_ref_emb(t[:, 6]) + self.kw_ref_emb(t[:, 7])
        inflict_e = self.kw_ref_emb(t[:, 8])
        group_e = self.kw_ref_emb(t[:, 9])
        prim = torch.cat(
            [cond_e, bonus_e, bonus_amt, tgt_req_e, allow_e, double_act, meta_e, inflict_e, group_e],
            dim=-1,
        )
        composed = self.kw_res_emb.weight + self.kw_meta_proj(prim)
        composed = composed.clone()
        composed[0] = 0.0
        return composed

    def forward(
        self,
        eff_t: torch.Tensor,
        eff_v: torch.Tensor,
        kw: torch.Tensor,
        kw_mask: torch.Tensor,
        eff_fr: torch.Tensor | None = None,
        eff_tgt: torch.Tensor | None = None,
        kw_tab: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = (eff_t > 0).unsqueeze(-1)
        if not valid.any():
            return torch.zeros(eff_t.shape + (self.proj.out_features,), device=eff_t.device, dtype=eff_v.dtype)
        tab = kw_tab if kw_tab is not None else self.kw_table()
        te = self.eff_emb(eff_t)
        ke = F.embedding(kw, tab, padding_idx=0)
        denom = kw_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(ke.dtype)
        ke_pool = (ke * kw_mask.unsqueeze(-1)).sum(dim=-2) / denom
        if eff_fr is None:
            eff_fr = torch.zeros_like(eff_t)
        if eff_tgt is None:
            eff_tgt = torch.zeros_like(eff_t)
        fe = self.fr_emb(eff_fr.clamp(0, 1))
        tge = self.tgt_emb(eff_tgt.clamp(0, 15))
        x = torch.cat([te, ke_pool, eff_v.unsqueeze(-1), fe, tge], dim=-1)
        return F.gelu(self.proj(x)) * valid


class TriggerEncoder(nn.Module):
    """Shared Game-Engine AST Trigger Primitive Encoder for Hero/Monster/Option traits & Global Modifiers.

    Reuses `EffEncoder` and `EffEncoder.kw_table()` directly so rare curses, items,
    and monster passives share exact primitive representations with die faces & spells.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        dt = d // 8
        dk = d // 2
        self.out_dim = dk
        self.scope_emb = nn.Embedding(NUM_TRIG_SCOPES, dt, padding_idx=0)
        self.when_emb = nn.Embedding(NUM_TRIG_WHENS, dt, padding_idx=0)
        self.cond_emb = nn.Embedding(NUM_TRIG_CONDS, dt, padding_idx=0)
        self.op_emb = nn.Embedding(NUM_TRIG_OPS, d // 4, padding_idx=0)
        _init_emb(self.scope_emb, 0.02)
        _init_emb(self.when_emb, 0.02)
        _init_emb(self.cond_emb, 0.02)
        _init_emb(self.op_emb, 0.02)

        in_dim = dt * 3 + (d // 4) + dk + MAX_SIDES + 4
        self.prim_proj = nn.Linear(in_dim, dk)
        self.emb_eff_proj = nn.Linear(d, dk, bias=False)
        self.pool_proj = nn.Linear(dk * 2, dk)

    def forward(
        self,
        trig_ids: torch.Tensor,
        trig_sides: torch.Tensor,
        trig_vals: torch.Tensor,
        trig_mask: torch.Tensor,
        eff_enc: EffEncoder,
        kw_tab: torch.Tensor,
    ) -> torch.Tensor:
        """Encode [..., N, *] AST primitives and pool over N into [..., d_model // 2]."""
        out_shape = trig_mask.shape[:-1] + (self.out_dim,)
        if not trig_mask.any():
            return torch.zeros(out_shape, device=trig_ids.device, dtype=trig_vals.dtype)

        scope_e = self.scope_emb(trig_ids[..., 0])
        when_e = self.when_emb(trig_ids[..., 1])
        cond_e = self.cond_emb(trig_ids[..., 2])
        op_e = self.op_emb(trig_ids[..., 3])
        kw_id = trig_ids[..., 7]
        kw_e = F.embedding(kw_id, kw_tab, padding_idx=0)

        prim_in = torch.cat(
            [scope_e, when_e, cond_e, op_e, kw_e, trig_sides, trig_vals[..., :4]],
            dim=-1,
        )
        h = self.prim_proj(prim_in)

        # Evaluate embedded Eff only on flattened active entries that carry eff_t > 0
        eff_active = trig_mask & (trig_ids[..., 4] > 0)
        if eff_active.any():
            act_ids = trig_ids[eff_active]
            act_vals = trig_vals[eff_active]
            act_kw = act_ids[:, 7:8]
            act_kw_m = act_kw > 0
            emb_eff = eff_enc(
                act_ids[:, 4],
                act_vals[:, 4],
                act_kw,
                act_kw_m,
                act_ids[:, 5],
                act_ids[:, 6],
                kw_tab=kw_tab,
            )
            h = h.clone()
            h[eff_active] = h[eff_active] + self.emb_eff_proj(emb_eff)

        m = trig_mask.unsqueeze(-1)
        h = F.gelu(h) * m
        denom = m.sum(dim=-2).clamp(min=1).to(h.dtype)
        mean_pool = h.sum(dim=-2) / denom
        max_pool = h.masked_fill(~m, -1e4).max(dim=-2).values
        any_m = trig_mask.any(dim=-1, keepdim=True)
        max_pool = torch.where(any_m, max_pool, torch.zeros_like(max_pool))
        return F.gelu(self.pool_proj(torch.cat([mean_pool, max_pool], dim=-1))) * any_m


class TransformerBlock(nn.Module):
    """Pre-norm FiLM-conditioned Transformer block (spatial order comes from slot_emb, not sequence index)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.film = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + attn_out

        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h2 = self.norm2(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        x = x + self.ff(h2)
        return x


class SNDEntityTransformer(nn.Module):
    """Compact Type-Segmented Entity Transformer with 4-step DP Rolling head, Pointer head, and Value/Aux heads."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Shared primitive & attribute embeddings
        self.tok_type_emb = nn.Embedding(6, d, padding_idx=0)
        self.eff_enc = EffEncoder(cfg)
        self.trig_enc = TriggerEncoder(cfg)
        self.col_emb = nn.Embedding(cfg.num_hero_cols, d // 4, padding_idx=0)
        self.size_emb = nn.Embedding(cfg.num_ent_sizes, d // 4, padding_idx=0)
        self.slot_emb = nn.Embedding(MAX_SLOTS + 1, d // 4, padding_idx=0)
        self.side_pos_emb = nn.Embedding(MAX_SIDES, d // 4)

        _init_emb(self.tok_type_emb, 0.02)
        _init_emb(self.col_emb, 0.02)
        _init_emb(self.size_emb, 0.02)
        _init_emb(self.slot_emb, 0.02)
        _init_emb(self.side_pos_emb, 0.02)

        # Shared 6-side encoder & masked mean+max pooler (reused across Hero, Monster, and Option!)
        self.side_proj = nn.Linear(d + d // 4 + d // 2 + 1, d)
        self.sides_pool_proj = nn.Linear(d * 2, d)

        # 1. Global encoder (+ zero-init residual AST modifier pooler)
        self.global_proj = nn.Linear(NUM_GLOBAL_SCALARS, d)
        self.mod_residual = nn.Linear(d // 2, d)
        nn.init.zeros_(self.mod_residual.weight)
        nn.init.zeros_(self.mod_residual.bias)

        # 2. Hero encoder
        self.hero_up_proj = nn.Linear(d, d)
        self.hero_proj = nn.Linear(NUM_HERO_SCALARS + (d // 4) * 3 + d + d // 2, d)

        # 3. Monster encoder (now includes full 6-side distribution + spatial slot_emb!)
        self.mon_proj = nn.Linear(NUM_MONSTER_SCALARS + (d // 4) * 2 + d + d + d // 2, d)
        self.mon_tgt_proj = nn.Linear(d, d)

        # 4. Ability encoder (role-tagged additive composition in R^d instead of 4*d sparse concat)
        self.ab_role_emb = nn.Embedding(3, d)
        _init_emb(self.ab_role_emb, 0.02)
        self.ab_proj = nn.Linear(NUM_ABILITY_SCALARS + d, d)
        self.ab_cost_heroes_proj = nn.Linear(d, d)

        # 5. Option encoder (modular additive composition in R^d, skipped completely when max_O == 0)
        self.opt_ctype_emb = nn.Embedding(16, d // 4, padding_idx=0)
        _init_emb(self.opt_ctype_emb, 0.02)
        self.opt_proj = nn.Linear(NUM_OPTION_SCALARS + (d // 4) * 2, d)
        self.opt_hero2_proj = nn.Linear(d, d, bias=False)
        self.opt_mod_mask_proj = nn.Linear(MAX_SIDES, d, bias=False)
        self.opt_target_sides_proj = nn.Linear(d, d, bias=False)
        self.opt_sides_proj = nn.Linear(d, d, bias=False)
        self.opt_trig_proj = nn.Linear(d // 2, d, bias=False)
        self.opt_kw_proj = nn.Linear(d // 2, d, bias=False)
        self.opt_ab_proj = nn.Linear(d + 1 + (1 + NUM_TACTIC_COST_TYPES), d, bias=False)
        self.opt_fuse = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())

        # Transformer trunk
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Rolling head (4-step optimal stopping DP + zero-init residual heads)
        self.face_scorer = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.face_prior_alpha = nn.Parameter(torch.tensor(1.0))
        self.roll_tau_raw = nn.Parameter(torch.tensor(1.0))
        self.roll_beta_raw = nn.Parameter(torch.tensor(1.0))
        self.roll_stop_margin = nn.Parameter(torch.tensor(0.3))
        self.roll_stop_res = nn.Linear(d, 1)
        self.roll_lock_res = nn.Linear(d, 1)
        nn.init.zeros_(self.roll_stop_res.weight)
        nn.init.zeros_(self.roll_stop_res.bias)
        nn.init.zeros_(self.roll_lock_res.weight)
        nn.init.zeros_(self.roll_lock_res.bias)

        # Action pointer head (de-duplicated: src_feat already carries hero_up_eff)
        self.act_kind_emb = nn.Embedding(8, d // 2)
        _init_emb(self.act_kind_emb, 0.02)
        self.act_scorer = nn.Sequential(
            nn.Linear(d * 2 + d // 2 + NUM_ACT_PREVIEW, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.item_prior_alpha = nn.Parameter(torch.tensor(1.0))

        # Value & auxiliary heads (from GLOBAL token & Hero sides)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # Turn-end value head: predicts expected battle return from the post-enemy-turn,
        # pre-next-roll state (heroes + monsters + global context).
        self.turn_value_head = nn.Sequential(nn.Linear(d * 3 + 1, d), nn.GELU(), nn.Linear(d, 1))
        # Zero-init the residual output layer so a scripted linear prior alone defines
        # the initial turn value; thereafter residual + script weights train together.
        nn.init.zeros_(self.turn_value_head[-1].weight)
        nn.init.zeros_(self.turn_value_head[-1].bias)
        # Scripted linear prior over hand-crafted state features:
        # [hero_hp_total, hero_die_mean_sum, monster_hp_total, monster_die_mean_sum,
        #  hero_alive, monster_alive, hero_shields_total, hero_poison_total,
        #  min(mana, max_mana)/5]  # end-of-turn overflow is clipped and worthless
        # Lower per-HP weight; hero count weighted higher; retained mana valued at
        # 1.5x its face-value unit (mana feature is pip/5, so 1.5 * y).
        default_script = torch.tensor(
            [0.02, 0.02, -0.04, -0.02, 0.15, 0.0, 0.02, -0.04, 0.03],
            dtype=torch.float32,
        )
        self.turn_script_w = nn.Parameter(default_script)
        self.pwin_head = nn.Linear(d, 1)
        self.levels_left_head = nn.Linear(d, 1)
        self.non_perma_death_head = nn.Linear(d, 1)
        self.side_val_aux_head = nn.Linear(d, 1)

    def _encode_sides(
        self,
        sides_t: torch.Tensor,
        sides_v: torch.Tensor,
        sides_kw: torch.Tensor,
        sides_kw_mask: torch.Tensor,
        sides_fr: torch.Tensor,
        sides_tgt: torch.Tensor,
        kw_tab: torch.Tensor,
        sides_orig_t: torch.Tensor | None = None,
        sides_orig_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode 6 intrinsic die faces [..., 6, d_model] without leaking current-up bias."""
        d = self.cfg.d_model
        valid = (sides_t > 0).unsqueeze(-1)
        if not valid.any():
            return torch.zeros(sides_t.shape + (d,), device=sides_t.device, dtype=sides_v.dtype)

        side_enc = self.eff_enc(sides_t, sides_v, sides_kw, sides_kw_mask, sides_fr, sides_tgt, kw_tab=kw_tab)
        pos_idx = torch.arange(MAX_SIDES, device=sides_t.device)
        pos_view_shape = (1,) * (sides_t.dim() - 1) + (MAX_SIDES,)
        pos_e = self.side_pos_emb(pos_idx).view(*pos_view_shape, d // 4).expand(*sides_t.shape, d // 4)

        if sides_orig_t is not None and sides_orig_v is not None:
            orig_t_e = self.eff_enc.eff_emb(sides_orig_t)
            orig_v = sides_orig_v.unsqueeze(-1)
        else:
            orig_t_e = torch.zeros(sides_t.shape + (d // 2,), device=sides_t.device, dtype=side_enc.dtype)
            orig_v = torch.zeros(sides_t.shape + (1,), device=sides_t.device, dtype=side_enc.dtype)

        feat = torch.cat([side_enc, pos_e, orig_t_e, orig_v], dim=-1)
        return F.gelu(self.side_proj(feat)) * valid

    def _pool_sides(self, sides_emb: torch.Tensor, sides_t: torch.Tensor) -> torch.Tensor:
        """Masked mean + max pooling over valid die faces [..., 6, d] -> [..., d]."""
        m = (sides_t > 0).unsqueeze(-1)
        if not m.any():
            return torch.zeros(sides_t.shape[:-1] + (sides_emb.shape[-1],), device=sides_emb.device, dtype=sides_emb.dtype)
        denom = m.sum(dim=-2).clamp(min=1).to(sides_emb.dtype)
        mean_pool = (sides_emb * m).sum(dim=-2) / denom
        max_pool = sides_emb.masked_fill(~m, -1e4).max(dim=-2).values
        any_m = (sides_t > 0).any(dim=-1, keepdim=True)
        max_pool = torch.where(any_m, max_pool, torch.zeros_like(max_pool))
        return F.gelu(self.sides_pool_proj(torch.cat([mean_pool, max_pool], dim=-1))) * any_m

    def encode_tokens(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, max_T = batch["tok_type"].shape
        d = self.cfg.d_model
        device = batch["tok_type"].device
        kw_tab = self.eff_enc.kw_table()

        # 1. Global Token
        g = F.gelu(self.global_proj(batch["global_vec"]))
        mod_pool = self.trig_enc(
            batch["mod_trig_ids"],
            batch["mod_trig_sides"],
            batch["mod_trig_vals"],
            batch["mod_trig_mask"],
            self.eff_enc,
            kw_tab,
        )
        g = g + self.mod_residual(mod_pool)

        # 2. Hero Tokens [B, max_H, d]
        max_H = batch["hero_tok_indices"].shape[1]
        h_sides_proj = self._encode_sides(
            batch["hero_sides_t"],
            batch["hero_sides_v"],
            batch["hero_sides_kw"],
            batch["hero_sides_kw_mask"],
            batch["hero_sides_fr"],
            batch["hero_sides_tgt"],
            kw_tab,
            batch["hero_sides_orig_t"],
            batch["hero_sides_orig_v"],
        )  # [B, max_H, 6, d]
        h_sides_pool = self._pool_sides(h_sides_proj, batch["hero_sides_t"])  # [B, max_H, d]

        up_gather = batch["hero_up_idx"].view(B, max_H, 1, 1).expand(-1, -1, 1, d)
        in_battle = (batch["global_vec"][:, GLOBAL_IN_BATTLE_IDX] > 0.5).view(B, 1, 1)
        is_turn_end_3d = batch["is_turn_end"].view(B, 1, 1)
        up_active = batch["hero_alive_mask"].unsqueeze(-1) & in_battle & (~is_turn_end_3d)
        hero_up_eff = torch.gather(h_sides_proj, 2, up_gather).squeeze(2) * up_active  # [B, max_H, d]

        h_trig_pool = self.trig_enc(
            batch["hero_trig_ids"],
            batch["hero_trig_sides"],
            batch["hero_trig_vals"],
            batch["hero_trig_mask"],
            self.eff_enc,
            kw_tab,
        )
        hero_in = torch.cat(
            [
                batch["hero_scalars"],
                self.col_emb(batch["hero_col"]),
                self.size_emb(batch["hero_size"]),
                self.slot_emb(batch["hero_slot"]),
                h_sides_pool,
                h_trig_pool,
            ],
            dim=-1,
        )
        h_tok = (F.gelu(self.hero_proj(hero_in)) + self.hero_up_proj(hero_up_eff)) * batch["hero_valid_mask"].unsqueeze(-1)

        # Scatter into unified sequence x [B, max_T, d]
        x = torch.zeros((B, max_T, d), device=device, dtype=g.dtype)
        x[:, 0] = g
        b_grid = torch.arange(B, device=device).unsqueeze(1)

        h_valid = batch["hero_valid_mask"]
        if h_valid.any():
            x[b_grid.expand_as(h_valid)[h_valid], batch["hero_tok_indices"][h_valid]] = h_tok[h_valid]

        # 3. Monster Tokens [B, max_M, d] (skipped if max_M == 0)
        m_valid = batch["mon_valid_mask"]
        max_M = m_valid.shape[1]
        if max_M > 0 and m_valid.any():
            mon_up = self.eff_enc(
                batch["mon_up_t"],
                batch["mon_up_v"],
                batch["mon_up_kw"],
                batch["mon_up_kw_mask"],
                batch["mon_up_fr"],
                batch["mon_up_tgt"],
                kw_tab=kw_tab,
            )
            m_sides_proj = self._encode_sides(
                batch["mon_sides_t"],
                batch["mon_sides_v"],
                batch["mon_sides_kw"],
                batch["mon_sides_kw_mask"],
                batch["mon_sides_fr"],
                batch["mon_sides_tgt"],
                kw_tab,
            )
            m_sides_pool = self._pool_sides(m_sides_proj, batch["mon_sides_t"])
            m_trig_pool = self.trig_enc(
                batch["mon_trig_ids"],
                batch["mon_trig_sides"],
                batch["mon_trig_vals"],
                batch["mon_trig_mask"],
                self.eff_enc,
                kw_tab,
            )
            mon_in = torch.cat(
                [
                    batch["mon_scalars"],
                    self.size_emb(batch["mon_size"]),
                    self.slot_emb(batch["mon_slot"]),
                    mon_up,
                    m_sides_pool,
                    m_trig_pool,
                ],
                dim=-1,
            )
            m_tok = F.gelu(self.mon_proj(mon_in))
            if batch["mon_tgt_mask"].any():
                # Hero token indices are 1 + hero_idx -> map directly to [0 .. max_H-1]
                mt_h_idx = (batch["mon_tgt_toks"] - 1).clamp(min=0, max=max_H - 1)  # [B, max_M, K]
                mt_flat = mt_h_idx.view(B, -1).unsqueeze(-1).expand(-1, -1, d)
                mt_feats = torch.gather(h_tok, 1, mt_flat).view(B, max_M, -1, d)
                mt_mask = batch["mon_tgt_mask"].unsqueeze(-1)
                mt_denom = mt_mask.sum(dim=2).clamp(min=1).to(mt_feats.dtype)
                mt_pool = (mt_feats * mt_mask).sum(dim=2) / mt_denom
                m_tok = m_tok + self.mon_tgt_proj(mt_pool) * mt_mask.any(dim=2)
            x[b_grid.expand_as(m_valid)[m_valid], batch["mon_tok_indices"][m_valid]] = m_tok[m_valid]

        # 4. Ability Tokens [B, max_Ab, d] (skipped if max_Ab == 0)
        ab_valid = batch["ab_valid_mask"]
        max_Ab = ab_valid.shape[1]
        if max_Ab > 0 and ab_valid.any():
            ab_eff = self.eff_enc(
                batch["ab_t"], batch["ab_v"], batch["ab_kw"], batch["ab_kw_mask"],
                batch["ab_fr"], batch["ab_tgt"], kw_tab=kw_tab,
            )
            for role_i, prefix in enumerate(("ab_or_f", "ab_or_t", "ab_bonus")):
                rt = batch[f"{prefix}_t"]
                if (rt > 0).any():
                    r_eff = self.eff_enc(
                        rt, batch[f"{prefix}_v"], batch[f"{prefix}_kw"], batch[f"{prefix}_kw_mask"],
                        batch[f"{prefix}_fr"], batch[f"{prefix}_tgt"], kw_tab=kw_tab,
                    )
                    role_tag = self.ab_role_emb.weight[role_i].view(1, 1, d)
                    ab_eff = ab_eff + (r_eff + role_tag) * (rt > 0).unsqueeze(-1)
            a_tok = F.gelu(self.ab_proj(torch.cat([batch["ab_scalars"], ab_eff], dim=-1)))
            if batch["ab_cost_mask"].any():
                c_h_idx = (batch["ab_cost_toks"] - 1).clamp(min=0, max=max_H - 1)
                c_flat = c_h_idx.view(B, -1).unsqueeze(-1).expand(-1, -1, d)
                c_feats = torch.gather(hero_up_eff, 1, c_flat).view(B, max_Ab, -1, d)
                c_mask = batch["ab_cost_mask"].unsqueeze(-1)
                c_pool = (c_feats * c_mask).sum(dim=2)
                a_tok = a_tok + self.ab_cost_heroes_proj(c_pool) * c_mask.any(dim=2)
            x[b_grid.expand_as(ab_valid)[ab_valid], batch["ab_tok_indices"][ab_valid]] = a_tok[ab_valid]

        # 5. Option Tokens [B, max_O, d] (0 FLOPs during combat when max_O == 0!)
        opt_valid = batch["opt_valid_mask"]
        max_O = opt_valid.shape[1]
        if max_O > 0 and opt_valid.any():
            opt_in = torch.cat(
                [
                    batch["opt_scalars"],
                    self.col_emb(batch["opt_col"]),
                    self.opt_ctype_emb(batch["opt_ctype"]),
                ],
                dim=-1,
            )
            o_tok = F.gelu(self.opt_proj(opt_in))

            # Target hero / swapped hero & modified die-face alignment
            has_h1 = batch["opt_hero_tok"] > 0
            if has_h1.any():
                oh_idx = (batch["opt_hero_tok"] - 1).clamp(min=0, max=max_H - 1)
                opt_h = torch.gather(h_tok, 1, oh_idx.unsqueeze(-1).expand(-1, -1, d)) * has_h1.unsqueeze(-1)
                o_tok = o_tok + opt_h
                if (batch["opt_mod_side_mask"] > 0).any():
                    oh_sides = torch.gather(
                        h_sides_proj, 1, oh_idx.view(B, max_O, 1, 1).expand(-1, -1, MAX_SIDES, d)
                    ) * has_h1.view(B, max_O, 1, 1)
                    m_mask = batch["opt_mod_side_mask"].unsqueeze(-1)
                    m_denom = m_mask.sum(dim=2).clamp(min=1.0)
                    opt_tgt_sides = ((oh_sides * m_mask).sum(dim=2) / m_denom) * m_mask.any(dim=2)
                    o_tok = o_tok + self.opt_target_sides_proj(opt_tgt_sides)

            if (batch["opt_mod_side_mask"] > 0).any():
                o_tok = o_tok + self.opt_mod_mask_proj(batch["opt_mod_side_mask"])

            has_h2 = batch["opt_hero2_tok"] > 0
            if has_h2.any():
                oh2_idx = (batch["opt_hero2_tok"] - 1).clamp(min=0, max=max_H - 1)
                opt_h2 = torch.gather(h_tok, 1, oh2_idx.unsqueeze(-1).expand(-1, -1, d)) * has_h2.unsqueeze(-1)
                o_tok = o_tok + self.opt_hero2_proj(opt_h2)

            if (batch["opt_sides_t"] > 0).any():
                o_sides_proj = self._encode_sides(
                    batch["opt_sides_t"],
                    batch["opt_sides_v"],
                    batch["opt_sides_kw"],
                    batch["opt_sides_kw_mask"],
                    batch["opt_sides_fr"],
                    batch["opt_sides_tgt"],
                    kw_tab,
                )
                o_sides_pool = self._pool_sides(o_sides_proj, batch["opt_sides_t"])
                o_tok = o_tok + self.opt_sides_proj(o_sides_pool)

            if batch["opt_trig_mask"].any():
                o_trig_pool = self.trig_enc(
                    batch["opt_trig_ids"],
                    batch["opt_trig_sides"],
                    batch["opt_trig_vals"],
                    batch["opt_trig_mask"],
                    self.eff_enc,
                    kw_tab,
                )
                o_tok = o_tok + self.opt_trig_proj(o_trig_pool)

            if batch["opt_kw_mask"].any():
                okw_e = F.embedding(batch["opt_kw"], kw_tab, padding_idx=0)
                okw_m = batch["opt_kw_mask"].unsqueeze(-1)
                okw_pool = (okw_e * okw_m).sum(dim=-2) / okw_m.sum(dim=-2).clamp(min=1).to(okw_e.dtype)
                o_tok = o_tok + self.opt_kw_proj(okw_pool) * okw_m.any(dim=-2)

            if (batch["opt_ab_t"] > 0).any():
                o_ab_eff = self.eff_enc(
                    batch["opt_ab_t"], batch["opt_ab_v"], batch["opt_ab_kw"], batch["opt_ab_kw_mask"],
                    batch["opt_ab_fr"], batch["opt_ab_tgt"], kw_tab=kw_tab,
                )
                has_ab = (batch["opt_ab_t"] > 0).unsqueeze(-1)
                o_ab_in = torch.cat(
                    [o_ab_eff, batch["opt_ab_cost"].unsqueeze(-1), batch["opt_ab_tactic_costs"]],
                    dim=-1,
                )
                o_tok = o_tok + self.opt_ab_proj(o_ab_in) * has_ab

            o_tok = o_tok + self.opt_fuse(o_tok)
            x[b_grid.expand_as(opt_valid)[opt_valid], batch["opt_tok_indices"][opt_valid]] = o_tok[opt_valid]

        # 6. Type embeddings + FiLM Transformer Trunk
        x = x + self.tok_type_emb(batch["tok_type"])
        pad_mask = ~batch["tok_mask"]
        for blk in self.blocks:
            x = blk(x, pad_mask, g)
        x = self.final_norm(x)
        return x, x[:, 0], h_sides_proj

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, g_out, h_sides_proj = self.encode_tokens(batch)
        d = self.cfg.d_model
        B, max_T, _ = x.shape
        max_H = batch["hero_tok_indices"].shape[1]

        # Head A: 4-step optimal-stopping DP Rolling head over intrinsic die faces Q(h, s)
        h_gather_idx = batch["hero_tok_indices"].clamp(0, max_T - 1).unsqueeze(-1).expand(-1, -1, d)
        h_feats = torch.gather(x, 1, h_gather_idx) * batch["hero_valid_mask"].unsqueeze(-1)  # [B, max_H, d]

        q_net = self.face_scorer(
            torch.cat([h_feats.unsqueeze(2).expand(-1, -1, MAX_SIDES, -1), h_sides_proj], dim=-1)
        ).squeeze(-1)  # [B, max_H, 6]
        face_alpha = torch.clamp(self.face_prior_alpha, 0.0, 2.0)
        q_face = face_alpha * batch["hero_sides_base_val"] + q_net  # [B, max_H, 6]

        v_1 = q_face.mean(dim=-1)
        v_2 = torch.maximum(q_face, v_1.unsqueeze(-1)).mean(dim=-1)
        v_3 = torch.maximum(q_face, v_2.unsqueeze(-1)).mean(dim=-1)
        v_4 = torch.maximum(q_face, v_3.unsqueeze(-1)).mean(dim=-1)
        rerolls = (batch["global_vec"][:, GLOBAL_REROLLS_IDX] * 2.0).round()
        v_reroll = torch.where(
            (rerolls >= 4.0).unsqueeze(-1),
            v_4,
            torch.where(
                (rerolls >= 3.0).unsqueeze(-1),
                v_3,
                torch.where((rerolls >= 2.0).unsqueeze(-1), v_2, v_1),
            ),
        )
        q_cur = torch.gather(q_face, 2, batch["hero_up_idx"].unsqueeze(-1)).squeeze(-1)  # [B, max_H]

        tau = F.softplus(self.roll_tau_raw) + 0.1
        beta = F.softplus(self.roll_beta_raw) + 0.1
        lock_logits = tau * (q_cur - v_reroll) + self.roll_lock_res(h_feats).squeeze(-1)  # [B, max_H]
        reroll_elig = batch["hero_reroll_mask"].float()
        reroll_gain = (F.relu(v_reroll - q_cur) * reroll_elig).sum(dim=-1)  # [B]
        stop_logit = self.roll_stop_res(g_out).squeeze(-1) + beta * (self.roll_stop_margin - reroll_gain)  # [B]

        # Head B: Pointer action head (multi-target pooled + 1-step simulated preview + item/option prior)
        _, A, K = batch["act_tgt_toks"].shape
        src_idx = batch["act_src_tok"].clamp(0, max_T - 1).unsqueeze(-1).expand(-1, -1, d)
        src_feat = torch.gather(x, 1, src_idx)

        act_t_idx = batch["act_tgt_toks"]
        act_t_mask = (act_t_idx > 0).unsqueeze(-1)
        act_t_flat = act_t_idx.clamp(0, max_T - 1).view(B, A * K).unsqueeze(-1).expand(-1, -1, d)
        act_t_emb = torch.gather(x, 1, act_t_flat).view(B, A, K, d) * act_t_mask
        tgt_feat = act_t_emb.sum(dim=2) / act_t_mask.sum(dim=2).clamp(min=1.0)
        kind_feat = self.act_kind_emb(batch["act_kind"].clamp(0, 7))

        act_logits = self.act_scorer(
            torch.cat([src_feat, tgt_feat, kind_feat, batch["act_preview"]], dim=-1)
        ).squeeze(-1)
        act_logits = act_logits + self.item_prior_alpha * batch["act_prior"]
        act_logits = act_logits.masked_fill(~batch["act_mask"], float("-inf"))

        # Turn-end state value: pooled hero + monster representations + global context.
        h_denom = batch["hero_valid_mask"].sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
        h_pool = (h_feats * batch["hero_valid_mask"].unsqueeze(-1)).sum(dim=1) / h_denom
        max_M = batch["mon_tok_indices"].shape[1]
        if max_M > 0:
            m_idx = batch["mon_tok_indices"].clamp(0, max_T - 1).unsqueeze(-1).expand(-1, -1, d)
            m_feats = torch.gather(x, 1, m_idx)
            m_tok_valid = batch["mon_valid_mask"] & batch["tok_mask"].gather(
                1, batch["mon_tok_indices"].clamp(0, max_T - 1)
            )
            m_denom = m_tok_valid.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
            m_pool = (m_feats * m_tok_valid.unsqueeze(-1)).sum(dim=1) / m_denom
        else:
            m_pool = torch.zeros_like(h_pool)
        turn_value_in = torch.cat(
            [g_out, h_pool, m_pool, batch["is_turn_end"].float().unsqueeze(-1)],
            dim=-1,
        )
        script_value = (batch["turn_script_features"] * self.turn_script_w).sum(dim=-1)

        return {
            "stop_logit": stop_logit,
            "lock_logits": lock_logits,
            "act_logits": act_logits,
            "value": self.value_head(g_out).squeeze(-1),
            "turn_value": self.turn_value_head(turn_value_in).squeeze(-1) + script_value,
            "pwin_logit": self.pwin_head(g_out).squeeze(-1),
            "levels_left": self.levels_left_head(g_out).squeeze(-1),
            "non_perma_death": torch.sigmoid(self.non_perma_death_head(g_out).squeeze(-1)),
            "side_val_pred": self.side_val_aux_head(h_sides_proj).squeeze(-1),
        }


def load_checkpoint_model(
    ckpt_path: str | Path,
    device: torch.device,
    preset: str = "rtx4060",
    meta: dict[str, Any] | None = None,
    allow_partial: bool = False,
) -> tuple[SNDEntityTransformer, dict[str, Any], ModelConfig]:
    """Unified checkpoint loader: prefers ckpt['cfg'], enforces strict=True by default."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location=device, weights_only=False)

    sd_raw = ckpt.get("model") if "model" in ckpt else ckpt.get("model_state")
    if sd_raw is None:
        raise KeyError(f"Checkpoint {path} contains neither 'model' nor 'model_state'")
    sd = dict(sd_raw)

    is_current_arch = ("trig_enc.prim_proj.weight" in sd) and ("eff_enc.kw_res_emb.weight" in sd)
    if not is_current_arch and not allow_partial:
        raise RuntimeError(
            f"Checkpoint {path} uses a legacy incompatible architecture "
            "(missing trig_enc / kw_res_emb). Train a fresh model, or pass "
            "allow_partial=True (--allow-partial-load) to load only shape-matching tensors."
        )

    raw_cfg = ckpt.get("cfg") if isinstance(ckpt.get("cfg"), dict) else (
        ckpt.get("config") if isinstance(ckpt.get("config"), dict) else None
    )
    if raw_cfg is not None:
        valid_fields = {f.name for f in fields(ModelConfig)}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        if "kw_specs" in filtered and isinstance(filtered["kw_specs"], list):
            filtered["kw_specs"] = tuple(tuple(int(x) for x in r) for r in filtered["kw_specs"])
        cfg = ModelConfig(**filtered)
    else:
        cfg = ModelConfig.cpu_test(meta) if preset == "cpu_test" else ModelConfig.rtx4060(meta)
        if "global_proj.weight" in sd:
            cfg.d_model = int(sd["global_proj.weight"].shape[0])
            cfg.n_heads = next((h for h in (6, 4, 8, 2, 1) if cfg.d_model % h == 0), 1)
            if "blocks.0.ff.0.weight" in sd:
                cfg.d_ff = int(sd["blocks.0.ff.0.weight"].shape[0])
            n_l = sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".norm1.weight"))
            if n_l > 0:
                cfg.n_layers = n_l
        if "eff_enc.eff_emb.weight" in sd:
            cfg.num_eff_types = int(sd["eff_enc.eff_emb.weight"].shape[0])
        if "eff_enc.kw_res_emb.weight" in sd:
            cfg.num_keywords = int(sd["eff_enc.kw_res_emb.weight"].shape[0])
        elif "eff_enc.kw_emb.weight" in sd:
            cfg.num_keywords = int(sd["eff_enc.kw_emb.weight"].shape[0])
        if "col_emb.weight" in sd:
            cfg.num_hero_cols = int(sd["col_emb.weight"].shape[0])
        if "size_emb.weight" in sd:
            cfg.num_ent_sizes = int(sd["size_emb.weight"].shape[0])

    model = SNDEntityTransformer(cfg).to(device)
    if allow_partial:
        model_sd = model.state_dict()
        loadable: dict[str, torch.Tensor] = {}
        unexpected: list[str] = []
        mismatched: list[str] = []
        for k, v in sd.items():
            if k not in model_sd:
                unexpected.append(k)
            elif tuple(v.shape) != tuple(model_sd[k].shape):
                mismatched.append(f"{k}({tuple(v.shape)}!={tuple(model_sd[k].shape)})")
            else:
                loadable[k] = v
        missing, _ = model.load_state_dict(loadable, strict=False)
        if missing or unexpected or mismatched:
            mismatch_preview = f" ({', '.join(mismatched[:5])})" if mismatched else ""
            print(
                f"[load_checkpoint_model] Partial load {path}: "
                f"loaded={len(loadable)}, missing={len(missing)}, "
                f"unexpected={len(unexpected)}, shape_mismatch={len(mismatched)}{mismatch_preview}",
                flush=True,
            )
    else:
        model_sd = model.state_dict()
        missing = [k for k in model_sd if k not in sd]
        unexpected = [k for k in sd if k not in model_sd]
        shape_ok = all(
            tuple(sd[k].shape) == tuple(model_sd[k].shape) for k in sd if k in model_sd
        )
        if (
            missing
            and not unexpected
            and shape_ok
            and all(k.startswith("turn_value_head.") or k == "turn_script_w" for k in missing)
        ):
            # Older checkpoints predate the turn-end value head; keep all other weights.
            model.load_state_dict(sd, strict=False)
            print(
                f"[load_checkpoint_model] Initialized new turn_value_head for {path} "
                f"(loaded={len(sd)}, missing={len(missing)})",
                flush=True,
            )
        else:
            model.load_state_dict(sd, strict=True)
    return model, ckpt, cfg


def set_turn_script_prior(
    model: SNDEntityTransformer,
    coeffs: list[float] | tuple[float, ...],
    freeze: bool = False,
) -> None:
    """Initialize the turn-value linear script prior.

    Accepts:
      * 4 coefficients ``[x, y, z, a]``:
        ``hero_hp_total*x + hero_die_mean_sum*y - monster_hp_total*z
        - monster_die_mean_sum*a``; extra defaults: hero_alive=0.15,
        shields=0.02, poison=-0.04 (2x), retained mana=1.5*y (feature is mana/5).
      * 8 legacy raw weights (adds retained mana=1.5*hero_die weight).
      * 9 raw weights for all features:
        [hero_hp_total, hero_die_mean_sum, monster_hp_total, monster_die_mean_sum,
         hero_alive, monster_alive, hero_shields_total, hero_poison_total, mana/5]
    """
    if len(coeffs) == 4:
        x, y, z, a = (float(c) for c in coeffs)
        w = torch.tensor(
            [x, y, -z, -a, 0.15, 0.0, 0.02, -0.04, 1.5 * y],
            dtype=torch.float32,
        )
    elif len(coeffs) == 8:
        raw = [float(c) for c in coeffs]
        w = torch.tensor(raw + [1.5 * raw[1]], dtype=torch.float32)
    elif len(coeffs) == 9:
        w = torch.tensor([float(c) for c in coeffs], dtype=torch.float32)
    else:
        raise ValueError("turn script coeffs must have 4, 8 or 9 values")
    with torch.no_grad():
        model.turn_script_w.copy_(w.to(model.turn_script_w.device))
    model.turn_script_w.requires_grad_(not freeze)
    # Reset residual head output to zero so initial turn_value == scripted formula.
    last = model.turn_value_head[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
