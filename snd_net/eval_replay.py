"""Human-readable AI replay & Slice & Dice native SaveState exporter."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from snd_net.env import SNDGymEnv, default_data_dir
from snd_net.model import ModelConfig, SNDEntityTransformer, load_checkpoint_model
from snd_net.tokenizer import PHASE_TO_ID, collate_obs, encode_obs
from snd_net.turn_plan import plan_turn_action


def clean_tag(s: str) -> str:
    """Strip Slice & Dice inline color tags like [yellow]...[cu] for clean terminal output."""
    return re.sub(r"\[[^\]]+\]", "", s).strip()


SIDE_POS_NAMES = ("顶面", "下面", "左面", "右面", "中面", "最右面")
OPTION_PHASES = ("PARTY_SELECT", "LEVEL_END_HERO", "LEVEL_END_ITEM", "LEVEL_END_EVENT")
MACRO_PHASES = ("PARTY_SELECT", "LEVEL_END_HERO", "LEVEL_END_ITEM", "LEVEL_END_EVENT", "EQUIP_PHASE")


def format_option_step_text(
    obs_raw: dict,
    labels: dict,
    act_idx: int,
    probs: list[float] | np.ndarray | None = None,
) -> str:
    """Format PARTY_SELECT / LEVEL_END_HERO / LEVEL_END_ITEM showing all options, probabilities, and prior expected gain."""
    act_descs = labels.get("action_descs", [])
    options = obs_raw.get("options", [])
    n_opts = max(len(act_descs), len(options))

    def _fmt_opt(idx: int) -> str:
        desc = clean_tag(act_descs[idx]) if idx < len(act_descs) else f"选项#{idx}"
        parts = []
        if probs is not None and idx < len(probs):
            parts.append(f"P={probs[idx]*100:.1f}%")
        if idx < len(options):
            pr = float(options[idx].get("prior", 0.0))
            if abs(pr) > 1e-4:
                parts.append(f"先验={pr:+.2f}")
        meta = f" ({', '.join(parts)})" if parts else ""
        return f"[{idx}] {desc}{meta}"

    chosen = _fmt_opt(act_idx)
    if probs is not None:
        order = [int(i) for i in np.argsort(probs)[::-1] if int(i) != act_idx and probs[i] > 1e-4]
    else:
        order = [i for i in range(n_opts) if i != act_idx]
    others = [_fmt_opt(i) for i in order]
    other_str = f"\n    └─ 其余选项: {' | '.join(others)}" if others else ""
    return f"选用: {chosen}{other_str}"


def _hero_side_with_pos(
    hero: dict,
    idx: int,
    labels: dict | None = None,
    eff_names: list[str] | None = None,
) -> str:
    """Return e.g. '左面(造成1点伤害)' with exact die face position."""
    desc = _hero_side_desc(hero, idx, labels, eff_names)
    up_i = int(hero.get("up_idx", -1))
    if 0 <= up_i < len(SIDE_POS_NAMES):
        return f"{SIDE_POS_NAMES[up_i]}({desc})"
    return desc


def format_rolling_step_text(
    obs_before: dict,
    obs_after: dict,
    labels: dict,
    eff_names: list[str],
    lock_mask: list[int],
    stop_act: int,
    alive_mask: list[bool],
    stop_prob: float | None = None,
    lock_probs: list[float] | None = None,
) -> str:
    """Format ROLLING step showing locked faces with positions and before->after reroll faces."""
    heroes_before = obs_before.get("heroes", [])
    heroes_after = obs_after.get("heroes", [])
    h_names = labels.get("hero_names", [])
    p_str = f" (P停={stop_prob*100:.1f}%)" if stop_prob is not None else ""

    if stop_act:
        if lock_probs is not None:
            hp_parts = []
            for i in range(min(len(alive_mask), len(lock_probs))):
                if not alive_mask[i]:
                    continue
                hn = clean_tag(h_names[i]) if i < len(h_names) else f"Hero#{i}"
                hp_parts.append(f"{hn}(锁{lock_probs[i]*100:.0f}%)")
            if hp_parts:
                return f"停骰{p_str}\n    └─ 各英雄锁率: {', '.join(hp_parts)}"
        return f"停骰{p_str}"

    has_reroll = any(alive_mask[i] and lock_mask[i] == 0 for i in range(min(len(alive_mask), len(lock_mask))))

    parts = []
    for i in range(min(len(alive_mask), len(lock_mask))):
        if not alive_mask[i]:
            continue
        hn = clean_tag(h_names[i]) if i < len(h_names) else f"Hero#{i}"
        before_s = _hero_side_with_pos(heroes_before[i], i, labels, eff_names) if i < len(heroes_before) else "?"
        p_pct = f"{lock_probs[i]*100:.0f}%" if lock_probs is not None and i < len(lock_probs) else ""
        if lock_mask[i] == 1:
            lock_lbl = f"锁{p_pct}" if p_pct else "锁"
            parts.append(f"{hn}: {before_s}（{lock_lbl}）")
        else:
            after_s = _hero_side_with_pos(heroes_after[i], i, eff_names=eff_names) if i < len(heroes_after) else "?"
            prob_lbl = f"（重掷, 锁率{p_pct}）" if p_pct else "（重掷）"
            parts.append(f"{hn}: {before_s} -> {after_s}{prob_lbl}")
    end_hint = " [进入出牌]" if obs_after.get("phase") != "ROLLING" else ""
    header = f"重掷{p_str}{end_hint}" if has_reroll else f"全员已锁，跳过重掷{p_str}{end_hint}"
    lines_out = [header]
    cantrips = obs_after.get("cantrips") or []
    if cantrips:
        c_str = " | ".join(clean_tag(c) for c in cantrips)
        parts.append(f"触发戏法: {c_str}")
    for idx_p, part in enumerate(parts):
        branch = "└─" if idx_p == len(parts) - 1 else "├─"
        lines_out.append(f"    {branch} {part}")
    return "\n".join(lines_out)


def _clean_ability_name(raw_name: str) -> str:
    """Format ability name while preserving [法术]/[战术] type prefix."""
    s = raw_name.replace("[法术]", "法术·").replace("[战术]", "战术·")
    return clean_tag(s)


def _hero_side_desc(
    hero: dict,
    idx: int,
    labels: dict | None = None,
    eff_names: list[str] | None = None,
) -> str:
    """Extract a clean human-readable description of a hero's current top die face."""
    raw = hero.get("up_desc")
    if not raw and labels is not None:
        descs = labels.get("hero_up_descs", [])
        if idx < len(descs):
            raw = descs[idx]
    if not raw and eff_names is not None:
        up_i = int(hero.get("up_idx", 0))
        sides = hero.get("sides", [])
        if 0 <= up_i < len(sides):
            raw = format_eff_short(sides[up_i], eff_names)
    return clean_tag(raw or "?")



def evaluate_fixed_seeds(
    model: SNDEntityTransformer | None,
    device: torch.device,
    difficulty: int,
    seeds: list[int],
    max_steps: int = 10000,
    curriculum_start_level: int = 0,
    mode: str = "greedy",
    eval_rng_seed: int = 0,
    turn_plan: bool = False,
) -> dict[str, Any]:
    """Evaluate greedy, stochastic, or random policy on independent runs with fixed seeds."""
    if mode not in ("greedy", "stochastic", "random"):
        raise ValueError(f"Unsupported eval mode: {mode}")
    if mode != "random" and model is None:
        raise ValueError(f"mode={mode!r} requires a model")
    results: list[dict[str, Any]] = []
    was_training = model.training if model is not None else False
    if model is not None:
        model.eval()
    rng = np.random.default_rng(eval_rng_seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(eval_rng_seed)
    try:
        for seed in seeds:
            env = SNDGymEnv(difficulty=difficulty)
            try:
                obs = env.reset(seed=seed, curriculum_start_level=curriculum_start_level)
                steps = 0
                done = False
                info: dict[str, Any] = {}
                while not done and steps < max_steps:
                    enc = encode_obs(obs)
                    if mode == "random":
                        if enc.phase_id == PHASE_TO_ID["ROLLING"]:
                            lock = [
                                (int(rng.integers(0, 2)) if can_r else 1) if alive else 0
                                for alive, can_r in zip(enc.hero_alive_mask, enc.hero_reroll_mask)
                            ]
                            stop = int(rng.integers(0, 2))
                            obs, _reward, done, info = env.step_rolling(lock, stop)
                        else:
                            n_act = max(1, int(enc.act_mask.sum()))
                            action = int(rng.integers(0, n_act))
                            obs, _reward, done, info = env.step_action(action)
                    else:
                        with torch.no_grad():
                            out = model(collate_obs([enc], device))
                        if enc.phase_id == PHASE_TO_ID["ROLLING"]:
                            lock_prob = torch.sigmoid(out["lock_logits"][0])
                            stop_prob = torch.sigmoid(out["stop_logit"][0])
                            if mode == "stochastic":
                                lock_sample = torch.bernoulli(lock_prob, generator=torch_gen).cpu().numpy()
                                lock = [
                                    (int(s > 0.5) if can_r else 1) if alive else 0
                                    for s, alive, can_r in zip(lock_sample, enc.hero_alive_mask, enc.hero_reroll_mask)
                                ]
                                stop = int(torch.bernoulli(stop_prob, generator=torch_gen).item() > 0.5)
                            else:
                                lock_np = lock_prob.cpu().numpy()
                                lock = [
                                    (int(p >= 0.5) if can_r else 1) if alive else 0
                                    for p, alive, can_r in zip(lock_np, enc.hero_alive_mask, enc.hero_reroll_mask)
                                ]
                                stop = int(stop_prob.item() >= 0.5)
                            obs, _reward, done, info = env.step_rolling(lock, stop)
                        else:
                            if turn_plan and obs.get("phase") == "TARGETING":
                                planned, _leaves, _scores = plan_turn_action(
                                    env,
                                    model,
                                    device,
                                    stochastic=(mode == "stochastic"),
                                    rng=rng,
                                    root_obs=obs,
                                )
                                if planned is not None:
                                    action = int(planned)
                                elif mode == "stochastic":
                                    probs = torch.softmax(out["act_logits"][0], dim=-1)
                                    action = int(torch.multinomial(probs, num_samples=1, generator=torch_gen).item())
                                else:
                                    action = int(out["act_logits"][0].argmax().item())
                            elif mode == "stochastic":
                                probs = torch.softmax(out["act_logits"][0], dim=-1)
                                action = int(torch.multinomial(probs, num_samples=1, generator=torch_gen).item())
                            else:
                                action = int(out["act_logits"][0].argmax().item())
                            obs, _reward, done, info = env.step_action(action)
                    steps += 1
                results.append({
                    "seed": int(seed),
                    "done": bool(done),
                    "victory": bool(info.get("victory", False)) if done else None,
                    "level": int(info.get("level", obs.get("level", 1))),
                    "steps": steps,
                    "truncated": not done,
                })
            finally:
                env.close()
    finally:
        if model is not None and was_training:
            model.train()
    wins = sum(r["victory"] is True for r in results)
    losses = sum(r["victory"] is False for r in results)
    mean_level = float(np.mean([r["level"] for r in results])) if results else None
    return {
        "mode": mode,
        "eval_type": "curriculum_pair" if curriculum_start_level > 0 else "full_run",
        "curriculum_start_level": int(curriculum_start_level),
        "episodes": len(results),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / len(results) if results else None,
        "mean_level": mean_level,
        "results": results,
    }
# 使用给定模型跑完一局复盘，输出人类可读战报与原版游戏 Paste 码并保存文件
def _format_monster_targets(m: dict[str, Any], hero_names: list[str]) -> str:
    tgts = m.get("tgt_heroes")
    if tgts is None:
        th = int(m.get("tgt_hero", -1))
        tgts = [th] if th >= 0 else []
    names = [clean_tag(hero_names[t]) if 0 <= int(t) < len(hero_names) else f"Hero#{t}" for t in tgts]
    return ", ".join(names) if names else "无/全体"


def generate_replay_from_model(
    model: SNDEntityTransformer,
    device: torch.device,
    difficulty: int = 2,
    seed: int = 1001,
    max_steps: int = 300,
    stochastic: bool = False,
    out_path: str | Path | None = None,
    header_title: str = "SND-Net 人类可读对局复盘",
    quiet: bool = False,
    turn_plan: bool = False,
) -> Path | None:
    was_training = model.training
    model.eval()
    env = SNDGymEnv(difficulty=difficulty)
    eff_names = env.eff_names
    ROLLING_ID = PHASE_TO_ID["ROLLING"]
    obs_raw = env.reset(seed=seed)
    lines: list[str] = []

    def log(msg: str = "") -> None:
        if not quiet:
            print(msg)
        lines.append(msg)

    mode_str = "策略采样(sample)" if stochastic else "策略贪心(argmax)"
    log(f"# {header_title}")
    log(f"> 决策方式: {mode_str}")
    log("")

    last_level = -1
    last_turn = -1
    last_phase = ""
    total_reward = 0.0
    step_idx = 0

    try:
        while step_idx < max_steps:
            labels = env.get_trace_labels()
            enc = encode_obs(obs_raw)
            batch = collate_obs([enc], device)

            with torch.no_grad():
                out = model(batch)
                val = float(out["value"][0].item())

            lvl = int(obs_raw.get("level", 1))
            turn = int(obs_raw.get("turn", 0))
            phase = obs_raw["phase"]

            if lvl != last_level:
                last_level = lvl
                last_turn = -1
                log(f"\n==================== 第 {lvl}/20 关 ====================")
                paste = labels.get("paste_str", "")
                if paste:
                    log(f"> **原版游戏粘贴导入码 (Paste Mode)**:\n> `{paste}`\n")

            if phase == "EQUIP_PHASE" and last_phase != "EQUIP_PHASE":
                m_names = labels.get("monster_names", [])
                mons = obs_raw.get("monsters", [])
                mon_preview = [
                    f"{clean_tag(m_names[i]) if i < len(m_names) else f'Monster#{i}'}({m.get('max_hp', '?')}HP)"
                    for i, m in enumerate(mons)
                ]
                mon_str = ", ".join(mon_preview) if mon_preview else "未知"
                log(f"--- [配装阶段] 下关敌人: {mon_str} ---")

            if turn != last_turn and phase in ("ROLLING", "TARGETING"):
                last_turn = turn
                log(f"--- [Turn {turn}] 魔力 {obs_raw['mana']}/{obs_raw['max_mana']} | 重掷 {obs_raw['rerolls']} | V={val:+.4f} ---")
                for i, h in enumerate(obs_raw["heroes"]):
                    h_name = clean_tag(labels["hero_names"][i]) if i < len(labels["hero_names"]) else f"Hero#{i}"
                    h_side = _hero_side_with_pos(h, i, labels, eff_names)
                    status = "阵亡" if h["dead"] else f"HP={h['hp']}/{h['max_hp']} 盾={h['shields']} 受击={h['incoming']}"
                    lock_tag = " [已锁]" if h.get("locked") else ""
                    face_label = "初始面" if phase == "ROLLING" else "当前面"
                    log(f"  英雄{i} {h_name:<10} | {status:<24} | {face_label}: {h_side}{lock_tag}")
                dead_monsters: list[str] = []
                for i, m in enumerate(obs_raw["monsters"]):
                    m_name = clean_tag(labels["monster_names"][i]) if i < len(labels["monster_names"]) else f"Monster#{i}"
                    if m.get("is_reinforcement"):
                        log(f"  增援{i} {m_name:<10} | HP={m['hp']}/{m['max_hp']} | 候补待命")
                        continue
                    if m["dead"]:
                        dead_monsters.append(f"{m_name}#{i}")
                        continue
                    m_int = clean_tag(m.get("up_desc") or (labels["monster_intents"][i] if i < len(labels["monster_intents"]) else "?"))
                    tgt_str = _format_monster_targets(m, labels["hero_names"])
                    status = f"HP={m['hp']}/{m['max_hp']} 盾={m['shields']}"
                    log(f"  怪物{i} {m_name:<10} | {status:<14} | 意图: {m_int} -> {tgt_str}")
                if dead_monsters:
                    log(f"  已阵亡怪物: {', '.join(dead_monsters)}")
                init_cantrips = obs_raw.get("cantrips") or []
                if init_cantrips:
                    log(f"  [初始投骰触发戏法] {' | '.join(clean_tag(c) for c in init_cantrips)}")

            step_idx += 1
            if enc.phase_id == ROLLING_ID:
                stop_prob = float(torch.sigmoid(out["stop_logit"][0]).item())
                lock_probs = torch.sigmoid(out["lock_logits"][0][: len(enc.hero_alive_mask)]).cpu().numpy()
                if stochastic:
                    stop_act = int(torch.bernoulli(torch.tensor(stop_prob)).item())
                    lock_mask = [
                        (int(torch.bernoulli(torch.tensor(p)).item()) if can_r else 1) if alive else 0
                        for p, alive, can_r in zip(lock_probs, enc.hero_alive_mask, enc.hero_reroll_mask)
                    ]
                else:
                    stop_act = 1 if stop_prob >= 0.5 else 0
                    lock_mask = [
                        (1 if p >= 0.5 else 0) if (alive and can_r) else (1 if alive else 0)
                        for p, alive, can_r in zip(lock_probs, enc.hero_alive_mask, enc.hero_reroll_mask)
                    ]

                obs_before = obs_raw
                obs_raw, reward, done, info = env.step_rolling(lock_mask, stop_act)
                roll_text = format_rolling_step_text(
                    obs_before=obs_before,
                    obs_after=obs_raw,
                    labels=labels,
                    eff_names=eff_names,
                    lock_mask=lock_mask,
                    stop_act=stop_act,
                    alive_mask=list(enc.hero_alive_mask),
                    stop_prob=stop_prob,
                    lock_probs=list(lock_probs),
                )
                log(f"  [Step {step_idx:3d} ROLLING] {roll_text}")
            else:
                probs = F.softmax(out["act_logits"][0], dim=-1).cpu().numpy()
                act_descs = labels.get("action_descs", [])
                act_idx = int(torch.distributions.Categorical(probs=torch.from_numpy(probs)).sample().item()) if stochastic else int(probs.argmax())
                if turn_plan and phase == "TARGETING":
                    planned, _leaves, _scores = plan_turn_action(
                        env, model, device, stochastic=stochastic, root_obs=obs_raw
                    )
                    if planned is not None:
                        act_idx = int(planned)
                        probs = np.zeros_like(probs)
                        probs[act_idx] = 1.0

                if phase in OPTION_PHASES:
                    short_phase = {
                        "PARTY_SELECT": "PARTY",
                        "LEVEL_END_HERO": "HERO",
                        "LEVEL_END_ITEM": "ITEM",
                        "LEVEL_END_EVENT": "EVENT",
                    }[phase]
                    opt_text = format_option_step_text(obs_raw, labels, act_idx, probs=probs)
                    first, *rest = opt_text.split("\n", 1)
                    log(f"  [Step {step_idx:3d} {short_phase}] {first}  (V={val:+.3f})")
                    if rest:
                        log(rest[0])
                elif phase == "EQUIP_PHASE":
                    chosen_desc = clean_tag(act_descs[act_idx]) if act_idx < len(act_descs) else f"配装#{act_idx}"
                    alt_parts = [
                        f"{clean_tag(act_descs[int(idx)]) if int(idx) < len(act_descs) else f'配装#{int(idx)}'} {probs[idx]*100:.1f}%"
                        for idx in probs.argsort()[::-1][:3]
                        if int(idx) != act_idx and probs[idx] > 0.01
                    ]
                    alt_str = f"  [备选: {', '.join(alt_parts)}]" if (probs[act_idx] < 0.95 and alt_parts) else ""
                    log(f"  [Step {step_idx:3d} EQUIP] {chosen_desc} ({probs[act_idx]*100:.1f}%, V={val:+.3f}){alt_str}")
                else:
                    chosen_desc = describe_action_from_obs(obs_raw, labels, eff_names, act_idx)
                    alt_parts = [
                        f"{describe_action_from_obs(obs_raw, labels, eff_names, int(idx))} {probs[idx]*100:.1f}%"
                        for idx in probs.argsort()[::-1][:3]
                        if int(idx) != act_idx and probs[idx] > 0.01
                    ]
                    alt_str = f"  [备选: {', '.join(alt_parts)}]" if (probs[act_idx] < 0.95 and alt_parts) else ""
                    log(f"  [Step {step_idx:3d} TARGET] {chosen_desc} ({probs[act_idx]*100:.1f}%, V={val:+.3f}){alt_str}")

                obs_raw, reward, done, info = env.step_action(act_idx)

                if not done and info.get("equip_done"):
                    loadout_sum = env.get_loadout_summary()
                    log(f"    └─ 全队最终配装: {loadout_sum or '无'}")
                elif not done and phase in ("LEVEL_END_HERO", "LEVEL_END_ITEM") and obs_raw.get("phase") in ("ROLLING", "TARGETING"):
                    loadout_sum = env.get_loadout_summary()
                    if loadout_sum:
                        log(f"    └─ 全队配装: {loadout_sum}")

            last_phase = phase
            total_reward += reward
            if done:
                win_str = "胜利通关!" if info.get("victory") else f"止步第 {info.get('level', last_level)} 关"
                log(f"\n==================== 对局结束: {win_str} | 总步数={step_idx} | 累计奖励={total_reward:+.4f} ====================")
                break
    finally:
        env.close()
        if was_training:
            model.train()

    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not quiet:
            print(f"\n[已保存复盘报告至] {p}")
        return p
    return None


# 直接将训练过程中记录下的破纪录完整轨迹格式化为人类可读复盘（零重放 RNG 偏差）
def save_recorded_trace(
    trace_lines: list[str],
    out_path: str | Path,
    header_title: str,
) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = [f"# {header_title}", ""] + trace_lines
    p.write_text("\n".join(content) + "\n", encoding="utf-8")
    return p


def format_eff_short(eff: dict | None, eff_names: list[str]) -> str:
    if not eff:
        return "无"
    t_idx = int(eff.get("t", 0))
    val = int(eff.get("v", 0))
    t_name = eff_names[t_idx] if 0 <= t_idx < len(eff_names) else f"Eff#{t_idx}"
    if t_name == "空白" or val == 0:
        return t_name
    return f"{t_name}({val})"


def describe_action_from_obs(
    obs_raw: dict,
    labels: dict,
    eff_names: list[str],
    act_idx: int,
) -> str:
    phase = obs_raw["phase"]
    act_descs = labels.get("action_descs", [])
    if phase in MACRO_PHASES:
        return clean_tag(act_descs[act_idx]) if act_idx < len(act_descs) else f"选项#{act_idx}"

    actions = obs_raw.get("actions", [])
    if not (0 <= act_idx < len(actions)):
        return f"动作#{act_idx}"
    act = actions[act_idx]
    kind = int(act["kind"])
    if kind == 2:
        return "结束回合"

    h_names = labels.get("hero_names", [])
    m_names = labels.get("monster_names", [])
    ab_names = labels.get("ability_names", [])
    heroes = obs_raw.get("heroes", [])
    abilities = obs_raw.get("abilities", [])

    src_idx = int(act["src_idx"])
    if kind == 0:  # USE_DIE
        h_name = clean_tag(h_names[src_idx]) if src_idx < len(h_names) else f"英雄#{src_idx}"
        eff_str = _hero_side_desc(heroes[src_idx], src_idx, labels, eff_names) if src_idx < len(heroes) else "?"
        src_str = f"{h_name}: {eff_str}"
    else:  # CAST_ABILITY
        ab_raw = ab_names[src_idx] if src_idx < len(ab_names) else f"技能#{src_idx}"
        ab_name = _clean_ability_name(ab_raw)
        ab_info = abilities[src_idx] if src_idx < len(abilities) else {}
        eff_str = format_eff_short(ab_info.get("eff"), eff_names)
        cost = int(ab_info.get("cost", 0))
        is_tactic = bool(ab_info.get("is_tactic", 0))
        cost_prefix = f"{cost}魔, " if (not is_tactic and cost > 0) else ""
        src_str = f"{ab_name}({cost_prefix}{eff_str})"

    tt = int(act["tgt_type"])
    ti = int(act["tgt_idx"])
    if tt == 1:
        tgt_str = clean_tag(h_names[ti]) if 0 <= ti < len(h_names) else f"英雄#{ti}"
        return f"{src_str} -> {tgt_str}"
    if tt == 2:
        tgt_str = f"{clean_tag(m_names[ti])}#{ti}" if 0 <= ti < len(m_names) else f"怪物#{ti}"
        return f"{src_str} -> {tgt_str}"
    return f"{src_str} -> 无目标"


def format_trace_step(
    obs_raw: dict,
    labels: dict,
    eff_names: list[str],
    step_idx: int,
    val: float,
    pwin: float,
    action_text: str,
    last_level: int,
    last_turn: int,
    last_phase: str = "",
) -> tuple[list[str], int, int]:
    out: list[str] = []
    lvl = int(obs_raw.get("level", 1))
    turn = int(obs_raw.get("turn", 0))
    phase = obs_raw["phase"]

    if lvl != last_level:
        last_level = lvl
        last_turn = -1
        out.append(f"\n==================== 第 {lvl}/20 关 ====================")

    if phase in ("ROLLING", "TARGETING") and last_phase not in ("ROLLING", "TARGETING"):
        paste = labels.get("paste_str", "")
        if paste:
            out.append(f"> **原版游戏粘贴导入码 (Paste Mode)**:\n> `{paste}`\n")

    if phase == "EQUIP_PHASE" and last_phase != "EQUIP_PHASE":
        m_names = labels.get("monster_names", [])
        mons = obs_raw.get("monsters", [])
        mon_preview = [
            f"{clean_tag(m_names[i]) if i < len(m_names) else f'Monster#{i}'}({m.get('max_hp', '?')}HP)"
            for i, m in enumerate(mons)
        ]
        mon_str = ", ".join(mon_preview) if mon_preview else "未知"
        out.append(f"--- [配装阶段] 下关敌人: {mon_str} ---")

    if turn != last_turn and phase in ("ROLLING", "TARGETING"):
        last_turn = turn
        out.append(f"--- [Turn {turn}] 魔力 {obs_raw['mana']}/{obs_raw['max_mana']} | 重掷 {obs_raw['rerolls']} | V={val:+.4f} ---")
        h_names = labels.get("hero_names", [])
        m_names = labels.get("monster_names", [])
        for i, h in enumerate(obs_raw.get("heroes", [])):
            h_name = clean_tag(h_names[i]) if i < len(h_names) else f"Hero#{i}"
            side_str = _hero_side_with_pos(h, i, labels, eff_names)
            status = "阵亡" if h["dead"] else f"HP={h['hp']}/{h['max_hp']} 盾={h['shields']} 受击={h['incoming']}"
            lock_tag = " [已锁]" if h.get("locked") else ""
            face_label = "初始面" if phase == "ROLLING" else "当前面"
            out.append(f"  英雄{i} {h_name:<10} | {status:<24} | {face_label}: {side_str}{lock_tag}")
        dead_monsters: list[str] = []
        for i, m in enumerate(obs_raw.get("monsters", [])):
            m_name = clean_tag(m_names[i]) if i < len(m_names) else f"Monster#{i}"
            if m.get("is_reinforcement"):
                out.append(f"  增援{i} {m_name:<10} | HP={m['hp']}/{m['max_hp']} | 候补待命")
                continue
            if m["dead"]:
                dead_monsters.append(f"{m_name}#{i}")
                continue
            int_str = clean_tag(m.get("up_desc")) if m.get("up_desc") else format_eff_short(m.get("up_eff"), eff_names)
            tgt_str = _format_monster_targets(m, h_names)
            status = f"HP={m['hp']}/{m['max_hp']} 盾={m['shields']}"
            out.append(f"  怪物{i} {m_name:<10} | {status:<14} | 意图: {int_str} -> {tgt_str}")
        if dead_monsters:
            out.append(f"  已阵亡怪物: {', '.join(dead_monsters)}")
        init_cantrips = obs_raw.get("cantrips") or []
        if init_cantrips:
            out.append(f"  [初始投骰触发戏法] {' | '.join(clean_tag(c) for c in init_cantrips)}")

    if "\n" in action_text:
        first, rest = action_text.split("\n", 1)
        out.append(f"  [Step {step_idx:3d} {phase}] {first}  (V={val:+.3f})\n{rest}")
    else:
        out.append(f"  [Step {step_idx:3d} {phase}] {action_text}  (V={val:+.3f})")
    return out, last_level, last_turn


def run_replay(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    probe = SNDGymEnv(difficulty=args.difficulty)
    meta = probe.meta
    probe.close()

    if args.ckpt:
        model, _ckpt, _cfg = load_checkpoint_model(
            args.ckpt,
            device=device,
            preset=args.preset,
            meta=meta,
            allow_partial=args.allow_partial_load,
        )
    else:
        cfg = ModelConfig.cpu_test(meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(meta)
        model = SNDEntityTransformer(cfg).to(device)

    generate_replay_from_model(
        model=model,
        device=device,
        difficulty=args.difficulty,
        seed=args.seed,
        max_steps=args.max_steps,
        stochastic=args.stochastic,
        out_path=args.out,
        header_title=f"SND-Net 人类可读对局复盘 (Seed={args.seed}, Preset={args.preset}, Ckpt={args.ckpt or '随机权重'})",
        quiet=False,
        turn_plan=args.turn_plan,
    )


def main() -> None:
    data_root = default_data_dir()
    p = argparse.ArgumentParser(description="SND-Net Human-Readable Replay & SaveState Exporter")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="cpu_test")
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--turn-plan", action="store_true", help="TARGETING 用确定性回合末模拟 + turn_value 评估选动作")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--allow-partial-load", action="store_true")
    p.add_argument("--out", type=str, default=str(data_root / "replays" / "replay_latest.md"))
    args = p.parse_args()
    run_replay(args)


if __name__ == "__main__":
    main()
