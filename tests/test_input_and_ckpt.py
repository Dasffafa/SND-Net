"""Unit & regression tests for SND-Net tokenizer, dynamic ragged padding, and unified checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from snd_net.model import ModelConfig, SNDEntityTransformer, load_checkpoint_model
from snd_net.tokenizer import PHASES, collate_obs, encode_obs


def _make_eff(t: int = 1, v: int = 2, kws: list[int] | None = None, nb: int = 1) -> dict:
    return {"t": t, "v": v, "kw": kws or [], "fr": 0, "tgt": 0, "nb": nb}


def _make_hero(hp: int = 6, dead: int = 0, n_traits: int = 2, kws: list[int] | None = None) -> dict:
    traits = [[1, 0, 2, 0, 63, 2, 1, 0, 0, 0, 0, 0, 0] for _ in range(n_traits)]
    sides = [_make_eff(1, 2, kws=kws, nb=1) for _ in range(5)] + [_make_eff(5, 0, kws=[], nb=0)]
    return {
        "hp": hp, "max_hp": 6, "shields": 0, "poison": 0, "incoming": 0,
        "future_hp": hp, "future_dead": 0, "in_buffs": 0, "buffs": 0,
        "col": 0, "size": 1, "tier": 1, "dead": dead, "used": 0, "locked": 0,
        "can_reroll": 0 if dead else 1, "up_idx": 0, "slot": 0, "party_size": 5,
        "is_equip_target": 0, "open_slots": 2, "eq_cnt": 0, "eq_tier": 0, "has_forced": 0,
        "is_perma": 0, "died_penalty": 0, "cantrip_up": 0, "regen": 0, "in_poison": 0,
        "future_buffs_d": 0, "stunned": 0, "dodge": 0, "keep_shields": 0,
        "back_row": 0, "cleansable": 0, "sides": sides, "traits": traits,
    }


def _make_obs(phase: str = "TARGETING", n_mods: int = 2, n_traits: int = 2, n_kws: int = 2) -> dict:
    kws = list(range(1, n_kws + 1))
    mods = [[8, 0, 2, 0, 0, 28, 1, 0, 0, 0, 0, 0, 0] for _ in range(n_mods)]
    return {
        "phase": phase, "level": 1, "total_levels": 20, "is_boss": 0,
        "turn": 1, "rerolls": 2, "mana": 1, "max_mana": 3,
        "dice_used": 0, "spells_used": 0, "last_pip": -1,
        "choice_style": 0, "picks_left": 0, "budget_left": 0,
        "num_future_dead": 0, "future_wipe": 0, "modifiers": mods,
        "heroes": [_make_hero(hp=6, dead=0, n_traits=n_traits, kws=kws), _make_hero(hp=0, dead=1, n_traits=3, kws=[])],
        "monsters": [], "abilities": [], "options": [],
        "actions": [{"kind": 2, "src_type": 0, "src_idx": 0, "tgt_type": 0, "tgt_idx": -1, "preview": [0] * 16}],
    }


def test_unknown_phase_raises() -> None:
    obs = _make_obs(phase="UNKNOWN_PHASE_XYZ")
    with pytest.raises(ValueError, match="Unknown phase"):
        encode_obs(obs)
    for p in PHASES:
        assert encode_obs(_make_obs(phase=p)).phase_id >= 0


def test_dynamic_ragged_padding_beyond_old_caps() -> None:
    # Exceed old MAX_MODS=16, MAX_TRAITS=12, MAX_KW=8 caps with zero truncation
    obs_big = _make_obs(n_mods=21, n_traits=17, n_kws=12)
    obs_small = _make_obs(n_mods=1, n_traits=1, n_kws=1)
    enc_big = encode_obs(obs_big)
    enc_small = encode_obs(obs_small)

    assert enc_big.mod_trig_mask.sum() == 21
    assert enc_big.hero_trig_mask[0].sum() == 17
    assert enc_big.hero_sides_kw_mask[0, 0].sum() == 12
    assert enc_small.opt_tok_indices.shape[0] == 0

    batch = collate_obs([enc_big, enc_small], torch.device("cpu"))
    assert batch["mod_trig_mask"].shape == (2, 21)
    assert batch["hero_trig_mask"].shape == (2, 2, 17)
    assert batch["hero_sides_kw_mask"].shape == (2, 2, 6, 12)
    assert batch["opt_valid_mask"].shape == (2, 0)

    # Dead hero's blank side (index 5) and dead hero (index 1) must be excluded from side_val aux mask
    aux_mask = (
        batch["hero_valid_mask"].unsqueeze(-1)
        & batch["hero_alive_mask"].unsqueeze(-1)
        & batch["hero_sides_nonblank"]
    )
    assert aux_mask[0, 0, :5].all()
    assert not aux_mask[0, 0, 5]
    assert not aux_mask[0, 1].any()

    model = SNDEntityTransformer(ModelConfig.cpu_test())
    out = model(batch)
    assert out["act_logits"].shape == (2, 1)
    assert out["side_val_pred"].shape == (2, 2, 6)


def test_unified_checkpoint_loader(tmp_path: Path) -> None:
    cfg = ModelConfig.cpu_test({"num_eff_types": 40, "num_keywords": 200, "num_hero_cols": 10, "num_ent_sizes": 6})
    model = SNDEntityTransformer(cfg)
    ckpt_path = tmp_path / "test_ckpt.pt"
    import dataclasses
    torch.save({"model": model.state_dict(), "cfg": dataclasses.asdict(cfg), "update": 7}, ckpt_path)

    # Even if caller passes preset='rtx4060', ckpt['cfg'] (d_model=128) must win
    loaded, ckpt, loaded_cfg = load_checkpoint_model(ckpt_path, torch.device("cpu"), preset="rtx4060")
    assert loaded_cfg.d_model == 128
    assert loaded.cfg.d_model == 128
    assert ckpt["update"] == 7

    # Legacy incompatible checkpoint must fail explicitly unless allow_partial=True
    legacy_path = tmp_path / "legacy_ckpt.pt"
    matching_w = torch.full_like(model.state_dict()["value_head.0.weight"], 0.42)
    torch.save({
        "model": {
            "eff_enc.kw_emb.weight": torch.zeros(10, 64),
            "global_proj.weight": torch.zeros(128, 99),  # shape mismatch
            "value_head.0.weight": matching_w,            # shape match
        }
    }, legacy_path)
    with pytest.raises(RuntimeError, match="legacy incompatible"):
        load_checkpoint_model(legacy_path, torch.device("cpu"), preset="cpu_test")

    # allow_partial=True skips unexpected & shape-mismatched keys and loads matching ones
    partial_model, _, _ = load_checkpoint_model(
        legacy_path, torch.device("cpu"), preset="cpu_test", allow_partial=True
    )
    assert torch.allclose(partial_model.state_dict()["value_head.0.weight"], matching_w)
