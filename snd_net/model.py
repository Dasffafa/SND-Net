"""Entity Transformer policy-value network for SND-Net."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from snd_net.tokenizer import (
    NUM_ABILITY_SCALARS,
    NUM_ACT_PREVIEW,
    NUM_GLOBAL_SCALARS,
    NUM_HERO_SCALARS,
    NUM_MONSTER_SCALARS,
    NUM_OPTION_SCALARS,
    NUM_OPT_DETAIL_SCALARS,
    NUM_TACTIC_COST_TYPES,
)


# 模型规模预设：cpu_test 用于本地轻量验证，rtx4060 对齐 spirenet 用于显卡训练
@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 512
    num_eff_types: int = 32
    num_keywords: int = 256
    num_hero_cols: int = 32
    num_ent_sizes: int = 8
    num_traits: int = 512
    num_modifiers: int = 512
    num_cond_reqs: int = 64
    num_bonus_types: int = 32
    num_allow_types: int = 32
    kw_specs: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def _apply_meta(cls, cfg: "ModelConfig", meta: dict[str, object] | None) -> "ModelConfig":
        if meta:
            cfg.num_eff_types = max(32, int(meta["num_eff_types"]) + 2)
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


# 共享效果编码器：将任意骰面/意图/法术拆解为 (类型 + 原语组合关键词池化 + 友方极性 + 目标范围 + 线性截断数值)
class EffEncoder(nn.Module):
    """Encodes an Eff (EffType + value + decomposed Keywords + friendly + targetingType) into d_model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dk = cfg.d_model // 2
        self.eff_emb = nn.Embedding(cfg.num_eff_types, dk, padding_idx=0)
        self.kw_emb = nn.Embedding(cfg.num_keywords, dk, padding_idx=0)
        self.kw_cond_emb = nn.Embedding(cfg.num_cond_reqs, dk // 2, padding_idx=0)
        self.kw_bonus_emb = nn.Embedding(cfg.num_bonus_types, dk // 2, padding_idx=0)
        self.kw_allow_emb = nn.Embedding(cfg.num_allow_types, dk // 4, padding_idx=0)
        prim_dim = (dk // 2) + (dk // 2) + 1 + (dk // 2) + (dk // 4) + 1 + dk * 3
        self.kw_meta_proj = nn.Linear(prim_dim, dk)
        self.fr_emb = nn.Embedding(2, cfg.d_model // 8)
        self.tgt_emb = nn.Embedding(16, cfg.d_model // 8, padding_idx=0)
        self.proj = nn.Linear(cfg.d_model + 1 + 2 * (cfg.d_model // 8), cfg.d_model)

        kw_table = torch.zeros(cfg.num_keywords, 10, dtype=torch.long)
        for i, row in enumerate(cfg.kw_specs):
            if i + 1 < cfg.num_keywords and len(row) == 10:
                kw_table[i + 1] = torch.tensor(row, dtype=torch.long)
        self.register_buffer("kw_meta_table", kw_table)

    def kw_table(self) -> torch.Tensor:
        """Compute composed keyword embedding table [num_keywords, d_model // 2]."""
        t = self.kw_meta_table
        cond_e = self.kw_cond_emb(t[:, 0])
        bonus_e = self.kw_bonus_emb(t[:, 1])
        bonus_amt = (t[:, 2].float() / 5.0).clamp(-4.0, 4.0).unsqueeze(-1)
        tgt_req_e = self.kw_cond_emb(t[:, 3])
        allow_e = self.kw_allow_emb(t[:, 4])
        double_act = t[:, 5].float().unsqueeze(-1)
        meta_e = self.kw_emb(t[:, 6]) + self.kw_emb(t[:, 7])
        inflict_e = self.kw_emb(t[:, 8])
        group_e = self.kw_emb(t[:, 9])
        prim = torch.cat([cond_e, bonus_e, bonus_amt, tgt_req_e, allow_e, double_act, meta_e, inflict_e, group_e], dim=-1)
        composed = self.kw_emb.weight + F.gelu(self.kw_meta_proj(prim))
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
    ) -> torch.Tensor:
        te = self.eff_emb(eff_t)
        ke = F.embedding(kw, self.kw_table(), padding_idx=0)
        denom = kw_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(ke.dtype)
        ke_pool = (ke * kw_mask.unsqueeze(-1)).sum(dim=-2) / denom
        if eff_fr is None:
            eff_fr = torch.zeros_like(eff_t)
        if eff_tgt is None:
            eff_tgt = torch.zeros_like(eff_t)
        fe = self.fr_emb(eff_fr)
        tge = self.tgt_emb(eff_tgt)
        x = torch.cat([te, ke_pool, eff_v.unsqueeze(-1), fe, tge], dim=-1)
        return F.gelu(self.proj(x))


# Pre-Norm FiLM 条件 Transformer 层：无位置编码，用全局状态调制各实体交互
class TransformerBlock(nn.Module):
    """Pre-norm FiLM-conditioned Transformer block (no positional encoding)."""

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
        # pad_mask: True where token is PADDING (ignored by MHA)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + attn_out

        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h2 = self.norm2(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        x = x + self.ff(h2)
        return x


# 主体网络：实体编码 -> 多层 Transformer 交互 -> 掷骰头 / 指针动作头 / 价值与辅助头
class SNDEntityTransformer(nn.Module):
    """Entity Transformer with Rolling multi-binary head, Pointer action head, and Value + Aux heads."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.tok_type_emb = nn.Embedding(6, d, padding_idx=0)
        self.eff_enc = EffEncoder(cfg)
        self.col_emb = nn.Embedding(cfg.num_hero_cols, d // 4, padding_idx=0)
        self.size_emb = nn.Embedding(cfg.num_ent_sizes, d // 4, padding_idx=0)
        self.trait_emb = nn.Embedding(cfg.num_traits + 1, d // 2, padding_idx=0)
        self.trait_proj = nn.Linear(d // 2 + 4, d // 2)
        self.mod_emb = nn.Embedding(cfg.num_modifiers + 1, d, padding_idx=0)

        # Global encoder (+ zero-init residual modifier pooler for Stage 2 Unfair transfer)
        self.global_proj = nn.Linear(NUM_GLOBAL_SCALARS, d)
        self.mod_residual = nn.Linear(d, d)
        nn.init.zeros_(self.mod_residual.weight)
        nn.init.zeros_(self.mod_residual.bias)

        # Hero encoder
        self.side_pos_emb = nn.Embedding(6, d // 4)
        self.up_flag_emb = nn.Embedding(2, d // 4)
        self.side_proj = nn.Linear(d + d // 2 + d // 2 + 1, d)
        self.hero_up_proj = nn.Linear(d, d)
        self.hero_proj = nn.Linear(NUM_HERO_SCALARS + d // 4 + d // 4 + d + d // 2, d)

        # Monster encoder
        self.mon_proj = nn.Linear(NUM_MONSTER_SCALARS + d // 4 + d + d // 2, d)
        self.mon_tgt_proj = nn.Linear(d, d)

        # Ability & Option encoders
        self.ab_proj = nn.Linear(NUM_ABILITY_SCALARS + d * 4, d)
        self.ab_cost_heroes_proj = nn.Linear(d, d)
        self.opt_proj = nn.Linear(NUM_OPTION_SCALARS + d // 4, d)
        self.opt_ctype_emb = nn.Embedding(16, d // 4, padding_idx=0)
        opt_detail_dim = NUM_OPT_DETAIL_SCALARS + 1 + (1 + NUM_TACTIC_COST_TYPES) + d // 4 + d + d // 2 + d // 2 + d + d
        self.opt_detail_in = nn.Linear(opt_detail_dim, d)
        self.opt_detail_out = nn.Linear(d, d)
        nn.init.zeros_(self.opt_detail_out.weight)
        nn.init.zeros_(self.opt_detail_out.bias)
        self.opt_mod_mask_proj = nn.Linear(6, d)
        self.opt_target_sides_proj = nn.Linear(d, d)

        # Transformer trunk
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Rolling head (Q-based expectation comparison + zero-init residual heads)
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

        # Action pointer head (with current die-face feature for USE_DIE + 1-step preview scalars)
        self.act_kind_emb = nn.Embedding(8, d // 2)
        self.act_scorer = nn.Sequential(
            nn.Linear(d * 3 + d // 2 + NUM_ACT_PREVIEW, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        # Learnable weight on static item die-face delta prior (NN can freely scale/flip it)
        self.item_prior_alpha = nn.Parameter(torch.tensor(1.0))

        # Value & auxiliary heads (from GLOBAL token)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.pwin_head = nn.Linear(d, 1)
        self.levels_left_head = nn.Linear(d, 1)
        self.non_perma_death_head = nn.Linear(d, 1)
        self.side_val_aux_head = nn.Linear(d, 1)

    def _pool_traits(self, traits: torch.Tensor, trait_vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        te = self.trait_emb(traits)
        emb = F.gelu(self.trait_proj(torch.cat([te, trait_vals], dim=-1)))
        denom = mask.sum(dim=-1, keepdim=True).clamp(min=1).to(emb.dtype)
        return (emb * mask.unsqueeze(-1)).sum(dim=-2) / denom

    def encode_tokens(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = batch["tok_type"].shape
        d = self.cfg.d_model
        device = batch["tok_type"].device

        # 1. 全局 Token 编码（含为二阶段不公模式预留的零初始化词缀残差）
        g = F.gelu(self.global_proj(batch["global_vec"]))
        mod_e = self.mod_emb(batch["mod_ids"])
        mod_m = batch["mod_mask"].unsqueeze(-1)
        mod_denom = mod_m.sum(dim=1).clamp(min=1).to(mod_e.dtype)
        mod_pool = (mod_e * mod_m).sum(dim=1) / mod_denom
        g = g + self.mod_residual(mod_pool)

        # 2. 英雄 Token 编码（基础属性 + 6 个骰面均值池化 + 朝上面标记 + 可恢复原面 + 特质池化）
        side_enc = self.eff_enc(
            batch["hero_sides_t"],
            batch["hero_sides_v"],
            batch["hero_sides_kw"],
            batch["hero_sides_kw_mask"],
            batch["hero_sides_fr"],
            batch["hero_sides_tgt"],
        )  # [B, T, 6, d]
        side_idx = torch.arange(6, device=device).view(1, 1, 6).expand(B, T, 6)
        is_up = (side_idx == batch["hero_up_idx"].unsqueeze(-1)).long()
        orig_t_emb = self.eff_enc.eff_emb(batch["hero_sides_orig_t"])
        orig_v = batch["hero_sides_orig_v"].unsqueeze(-1)
        side_feat = torch.cat([side_enc, self.side_pos_emb(side_idx), self.up_flag_emb(is_up), orig_t_emb, orig_v], dim=-1)
        side_proj_out = F.gelu(self.side_proj(side_feat))  # [B, T, 6, d]
        hero_sides_pool = side_proj_out.mean(dim=2)  # [B, T, d]
        up_gather = batch["hero_up_idx"].view(B, T, 1, 1).expand(-1, -1, 1, d)
        hero_up_eff = torch.gather(side_proj_out, 2, up_gather).squeeze(2)  # [B, T, d] 无稀释的当前朝上面(含原面提示)
        hero_traits_pool = self._pool_traits(batch["hero_traits"], batch["hero_trait_vals"], batch["hero_trait_mask"])
        hero_in = torch.cat(
            [
                batch["hero_scalars"],
                self.col_emb(batch["hero_col"]),
                self.size_emb(batch["hero_size"]),
                hero_sides_pool,
                hero_traits_pool,
            ],
            dim=-1,
        )
        h_tok = F.gelu(self.hero_proj(hero_in)) + self.hero_up_proj(hero_up_eff)

        # 3. 怪物 Token 编码（基础属性 + 当前意图 + 特质 + 多目标受击英雄指针聚合）
        mon_up = self.eff_enc(
            batch["mon_up_t"],
            batch["mon_up_v"],
            batch["mon_up_kw"],
            batch["mon_up_kw_mask"],
            batch["mon_up_fr"],
            batch["mon_up_tgt"],
        )
        mon_traits_pool = self._pool_traits(batch["mon_traits"], batch["mon_trait_vals"], batch["mon_trait_mask"])
        mon_in = torch.cat(
            [batch["mon_scalars"], self.size_emb(batch["mon_size"]), mon_up, mon_traits_pool],
            dim=-1,
        )
        m_tok = F.gelu(self.mon_proj(mon_in))
        mt_idx = batch["mon_tgt_toks"]  # [B, T, K]
        mt_flat = mt_idx.view(B, -1).unsqueeze(-1).expand(-1, -1, d)
        mt_feats = torch.gather(h_tok, 1, mt_flat).view(B, T, -1, d)
        mt_mask = batch["mon_tgt_mask"].unsqueeze(-1)
        mt_denom = mt_mask.sum(dim=2).clamp(min=1).to(mt_feats.dtype)
        mt_pool = (mt_feats * mt_mask).sum(dim=2) / mt_denom
        m_tok = m_tok + self.mon_tgt_proj(mt_pool) * mt_mask.any(dim=2)

        # 4. 法术与战后选项 Token 编码（含 Or 双分支、Bonus 副效果及战术消耗英雄聚合）
        ab_eff = self.eff_enc(
            batch["ab_t"], batch["ab_v"], batch["ab_kw"], batch["ab_kw_mask"], batch["ab_fr"], batch["ab_tgt"]
        )
        ab_or_f = self.eff_enc(
            batch["ab_or_f_t"], batch["ab_or_f_v"], batch["ab_or_f_kw"], batch["ab_or_f_kw_mask"],
            batch["ab_or_f_fr"], batch["ab_or_f_tgt"],
        ) * (batch["ab_or_f_t"] > 0).unsqueeze(-1)
        ab_or_t = self.eff_enc(
            batch["ab_or_t_t"], batch["ab_or_t_v"], batch["ab_or_t_kw"], batch["ab_or_t_kw_mask"],
            batch["ab_or_t_fr"], batch["ab_or_t_tgt"],
        ) * (batch["ab_or_t_t"] > 0).unsqueeze(-1)
        ab_bonus = self.eff_enc(
            batch["ab_bonus_t"], batch["ab_bonus_v"], batch["ab_bonus_kw"], batch["ab_bonus_kw_mask"],
            batch["ab_bonus_fr"], batch["ab_bonus_tgt"],
        ) * (batch["ab_bonus_t"] > 0).unsqueeze(-1)
        a_tok = F.gelu(self.ab_proj(torch.cat([batch["ab_scalars"], ab_eff, ab_or_f, ab_or_t, ab_bonus], dim=-1)))
        c_idx = batch["ab_cost_toks"]  # [B, T, K]
        c_flat = c_idx.view(B, -1).unsqueeze(-1).expand(-1, -1, d)
        c_feats = torch.gather(hero_up_eff, 1, c_flat).view(B, T, -1, d)
        c_mask = batch["ab_cost_mask"].unsqueeze(-1)
        c_pool = (c_feats * c_mask).sum(dim=2)
        a_tok = a_tok + self.ab_cost_heroes_proj(c_pool) * (c_mask.any(dim=2))

        # Option tokens
        opt_in = torch.cat([batch["opt_scalars"], self.col_emb(batch["opt_col"])], dim=-1)
        o_tok = F.gelu(self.opt_proj(opt_in))
        opt_h_idx = batch["opt_hero_tok"].unsqueeze(-1).expand(-1, -1, d)
        opt_h = torch.gather(h_tok, 1, opt_h_idx) * (batch["opt_hero_tok"] > 0).unsqueeze(-1)
        opt_h_sides = torch.gather(
            side_proj_out, 1, batch["opt_hero_tok"].view(B, T, 1, 1).expand(-1, -1, 6, d)
        ) * (batch["opt_hero_tok"] > 0).view(B, T, 1, 1)
        m_mask = batch["opt_mod_side_mask"].unsqueeze(-1)
        m_denom = m_mask.sum(dim=2).clamp(min=1.0)
        opt_target_sides = ((opt_h_sides * m_mask).sum(dim=2) / m_denom) * m_mask.any(dim=2)
        o_tok = o_tok + opt_h + self.opt_mod_mask_proj(batch["opt_mod_side_mask"]) + self.opt_target_sides_proj(opt_target_sides)
        opt_side_enc = self.eff_enc(
            batch["opt_sides_t"],
            batch["opt_sides_v"],
            batch["opt_sides_kw"],
            batch["opt_sides_kw_mask"],
            batch["opt_sides_fr"],
            batch["opt_sides_tgt"],
        )
        opt_side_idx = torch.arange(6, device=device).view(1, 1, 6).expand(B, T, 6)
        opt_up_zero = torch.zeros_like(opt_side_idx)
        opt_orig_zero_t = torch.zeros_like(opt_side_idx)
        opt_orig_zero_v = torch.zeros((B, T, 6, 1), device=device, dtype=opt_side_enc.dtype)
        opt_side_feat = torch.cat(
            [opt_side_enc, self.side_pos_emb(opt_side_idx), self.up_flag_emb(opt_up_zero), self.eff_enc.eff_emb(opt_orig_zero_t), opt_orig_zero_v],
            dim=-1,
        )
        opt_side_proj = F.gelu(self.side_proj(opt_side_feat))
        opt_side_mask = (batch["opt_sides_t"] > 0).unsqueeze(-1)
        opt_side_denom = opt_side_mask.sum(dim=2).clamp(min=1).to(opt_side_proj.dtype)
        opt_sides_pool = ((opt_side_proj * opt_side_mask).sum(dim=2) / opt_side_denom) * opt_side_mask.any(dim=2)
        opt_traits_pool = self._pool_traits(batch["opt_traits"], batch["opt_trait_vals"], batch["opt_trait_mask"])
        opt_kw_e = F.embedding(batch["opt_kw"], self.eff_enc.kw_table(), padding_idx=0)
        opt_kw_m = batch["opt_kw_mask"].unsqueeze(-1)
        opt_kw_pool = (opt_kw_e * opt_kw_m).sum(dim=-2) / opt_kw_m.sum(dim=-2).clamp(min=1).to(opt_kw_e.dtype)
        opt_mod_e = self.mod_emb(batch["opt_mods"])
        opt_mod_m = batch["opt_mod_mask"].unsqueeze(-1)
        opt_mod_pool = (opt_mod_e * opt_mod_m).sum(dim=-2) / opt_mod_m.sum(dim=-2).clamp(min=1).to(opt_mod_e.dtype)
        opt_ab_eff = self.eff_enc(
            batch["opt_ab_t"], batch["opt_ab_v"], batch["opt_ab_kw"], batch["opt_ab_kw_mask"],
            batch["opt_ab_fr"], batch["opt_ab_tgt"],
        ) * batch["opt_detail_scalars"][:, :, 4:5]
        opt_detail_vec = torch.cat(
            [
                batch["opt_detail_scalars"],
                batch["opt_ab_cost"].unsqueeze(-1),
                batch["opt_ab_tactic_costs"] * batch["opt_detail_scalars"][:, :, 4:5],
                self.opt_ctype_emb(batch["opt_ctype"]),
                opt_sides_pool,
                opt_traits_pool,
                opt_kw_pool,
                opt_mod_pool,
                opt_ab_eff,
            ],
            dim=-1,
        )
        o_tok = o_tok + self.opt_detail_out(F.gelu(self.opt_detail_in(opt_detail_vec)))

        # 5. 拼装变长实体序列并送入多层 FiLM Transformer
        tt = batch["tok_type"]
        x = torch.zeros((B, T, d), device=device, dtype=h_tok.dtype)
        x[:, 0] = g
        x = torch.where((tt == 2).unsqueeze(-1), h_tok, x)
        x = torch.where((tt == 3).unsqueeze(-1), m_tok, x)
        x = torch.where((tt == 4).unsqueeze(-1), a_tok, x)
        x = torch.where((tt == 5).unsqueeze(-1), o_tok, x)
        x = x + self.tok_type_emb(tt)

        pad_mask = ~batch["tok_mask"]
        for blk in self.blocks:
            x = blk(x, pad_mask, g)
        x = self.final_norm(x)
        return x, x[:, 0], side_proj_out, hero_up_eff

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, g_out, side_proj_out, hero_up_eff = self.encode_tokens(batch)
        d = self.cfg.d_model
        B, max_H = batch["hero_tok_indices"].shape

        # 输出头 A：基于逐面价值 Q(h, s) 与重掷期望对比的掷骰停骰/锁骰头
        h_idx = batch["hero_tok_indices"].unsqueeze(-1).expand(-1, -1, d)
        h_feats = torch.gather(x, 1, h_idx)  # [B, max_H, d]
        side_idx = batch["hero_tok_indices"].view(B, max_H, 1, 1).expand(-1, -1, 6, d)
        h_sides_emb = torch.gather(side_proj_out, 1, side_idx)  # [B, max_H, 6, d]
        h_sides_base = torch.gather(batch["hero_sides_base_val"], 1, batch["hero_tok_indices"].unsqueeze(-1).expand(-1, -1, 6))
        h_up_idx = torch.gather(batch["hero_up_idx"], 1, batch["hero_tok_indices"])  # [B, max_H]

        q_net = self.face_scorer(
            torch.cat([h_feats.unsqueeze(2).expand(-1, -1, 6, -1), h_sides_emb], dim=-1)
        ).squeeze(-1)  # [B, max_H, 6]
        face_alpha = torch.clamp(self.face_prior_alpha, 0.0, 2.0)
        q_face = face_alpha * h_sides_base + q_net  # [B, max_H, 6]
        v_1 = q_face.mean(dim=-1)  # [B, max_H]
        v_2 = torch.maximum(q_face, v_1.unsqueeze(-1)).mean(dim=-1)  # [B, max_H]
        rerolls = (batch["global_vec"][:, 10] * 2.0).round()
        v_reroll = torch.where((rerolls >= 2.0).unsqueeze(-1), v_2, v_1)
        q_cur = torch.gather(q_face, 2, h_up_idx.unsqueeze(-1)).squeeze(-1)  # [B, max_H]

        tau = F.softplus(self.roll_tau_raw) + 0.1
        beta = F.softplus(self.roll_beta_raw) + 0.1
        lock_logits = tau * (q_cur - v_reroll) + self.roll_lock_res(h_feats).squeeze(-1)  # [B, max_H]
        reroll_gain = (F.relu(v_reroll - q_cur) * batch["hero_alive_mask"].float()).sum(dim=-1)  # [B]
        stop_logit = self.roll_stop_res(g_out).squeeze(-1) + beta * (self.roll_stop_margin - reroll_gain)  # [B]

        # 输出头 B：指针动作打分（USE_DIE 注入当前朝上面向量 + 多目标聚合 + 物品先验残差）与非法动作掩码
        _, A, K = batch["act_tgt_toks"].shape
        src_idx = batch["act_src_tok"].unsqueeze(-1).expand(-1, -1, d)
        src_feat = torch.gather(x, 1, src_idx)
        src_face_feat = torch.gather(hero_up_eff, 1, src_idx) * batch["act_src_is_hero"].unsqueeze(-1).float()
        act_t_idx = batch["act_tgt_toks"]
        act_t_mask = (act_t_idx > 0).unsqueeze(-1)
        act_t_flat = act_t_idx.clamp(min=0).view(B, A * K).unsqueeze(-1).expand(-1, -1, d)
        act_t_emb = torch.gather(x, 1, act_t_flat).view(B, A, K, d) * act_t_mask
        tgt_feat = act_t_emb.sum(dim=2) / act_t_mask.sum(dim=2).clamp(min=1.0)
        kind_feat = self.act_kind_emb(batch["act_kind"])
        act_logits = self.act_scorer(
            torch.cat([src_feat, src_face_feat, tgt_feat, kind_feat, batch["act_preview"]], dim=-1)
        ).squeeze(-1)
        act_logits = act_logits + self.item_prior_alpha * batch["act_prior"]
        act_logits = act_logits.masked_fill(~batch["act_mask"], float("-inf"))

        return {
            "stop_logit": stop_logit,
            "lock_logits": lock_logits,
            "act_logits": act_logits,
            "value": self.value_head(g_out).squeeze(-1),
            "pwin_logit": self.pwin_head(g_out).squeeze(-1),
            "levels_left": self.levels_left_head(g_out).squeeze(-1),
            "non_perma_death": torch.sigmoid(self.non_perma_death_head(g_out).squeeze(-1)),
            "side_val_pred": self.side_val_aux_head(side_proj_out).squeeze(-1),
        }
