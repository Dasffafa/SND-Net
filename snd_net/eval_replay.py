"""Human-readable AI replay & Slice & Dice native SaveState exporter."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from snd_net.env import SNDGymEnv
from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import PHASE_TO_ID, collate_obs, encode_obs


def clean_tag(s: str) -> str:
    """Strip Slice & Dice inline color tags like [yellow]...[cu] for clean terminal output."""
    return re.sub(r"\[[^\]]+\]", "", s).strip()


# 使用给定模型跑完一局复盘，输出人类可读战报与原版游戏 Paste 码并保存文件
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
) -> Path | None:
    was_training = model.training
    model.eval()
    env = SNDGymEnv(difficulty=difficulty)
    ROLLING_ID = PHASE_TO_ID["ROLLING"]
    obs_raw = env.reset(seed=seed)
    lines: list[str] = []

    def log(msg: str = "") -> None:
        if not quiet:
            print(msg)
        lines.append(msg)

    log(f"# {header_title}")
    log("")

    last_level = -1
    last_turn = -1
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
                pwin = float(torch.sigmoid(out["pwin_logit"][0]).item())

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

            if turn != last_turn and phase in ("ROLLING", "TARGETING"):
                last_turn = turn
                log(f"--- [Turn {turn}] 魔力 {obs_raw['mana']}/{obs_raw['max_mana']} | 重掷剩余 {obs_raw['rerolls']} | AI局面估值 V={val:+.4f} ---")
                for i, h in enumerate(obs_raw["heroes"]):
                    h_name = clean_tag(labels["hero_names"][i]) if i < len(labels["hero_names"]) else f"Hero#{i}"
                    h_side = clean_tag(labels["hero_up_descs"][i]) if i < len(labels["hero_up_descs"]) else "?"
                    status = "阵亡" if h["dead"] else f"HP={h['hp']}/{h['max_hp']} 盾={h['shields']} 预计受击={h['incoming']}"
                    lock_tag = " [已锁]" if h.get("locked") else ""
                    log(f"  英雄 {i}: {h_name:<12} | {status:<28} | 当前面: {h_side}{lock_tag}")
                for i, m in enumerate(obs_raw["monsters"]):
                    m_name = clean_tag(labels["monster_names"][i]) if i < len(labels["monster_names"]) else f"Monster#{i}"
                    m_int = clean_tag(labels["monster_intents"][i]) if i < len(labels["monster_intents"]) else "?"
                    tgt = m["tgt_hero"]
                    tgt_str = clean_tag(labels["hero_names"][tgt]) if 0 <= tgt < len(labels["hero_names"]) else "无/全体"
                    status = "已死亡/逃跑" if m["dead"] else f"HP={m['hp']}/{m['max_hp']} 盾={m['shields']}"
                    log(f"  怪物 {i}: {m_name:<12} | {status:<20} | 意图: {m_int} -> 目标[{tgt_str}]")

            step_idx += 1
            if enc.phase_id == ROLLING_ID:
                stop_prob = float(torch.sigmoid(out["stop_logit"][0]).item())
                lock_probs = torch.sigmoid(out["lock_logits"][0][: len(enc.hero_alive_mask)]).cpu().numpy()
                if stochastic:
                    stop_act = int(torch.bernoulli(torch.tensor(stop_prob)).item())
                    lock_mask = [int(torch.bernoulli(torch.tensor(p)).item()) if alive else 0 for p, alive in zip(lock_probs, enc.hero_alive_mask)]
                else:
                    stop_act = 1 if stop_prob >= 0.5 else 0
                    lock_mask = [1 if (p >= 0.5 and alive) else 0 for p, alive in zip(lock_probs, enc.hero_alive_mask)]

                already_locked = [
                    clean_tag(labels["hero_names"][i])
                    for i, h in enumerate(obs_raw["heroes"])
                    if h.get("locked") and i < len(labels["hero_names"])
                ]
                lock_desc = ", ".join(
                    f"{clean_tag(labels['hero_names'][i])}:{'锁' if lock_mask[i] else '重掷'}({lock_probs[i]*100:.0f}%)"
                    for i in range(len(lock_mask))
                    if enc.hero_alive_mask[i]
                )
                if stop_act:
                    cur_lock_str = f"已锁: {', '.join(already_locked)}" if already_locked else "当前无锁骰"
                    log(f"  [Step {step_idx:3d} ROLLING] P(停骰)={stop_prob*100:.1f}% -> 停止重掷 ({cur_lock_str})")
                else:
                    log(f"  [Step {step_idx:3d} ROLLING] P(停骰)={stop_prob*100:.1f}% -> 重掷 [{lock_desc}]")
                obs_raw, reward, done, info = env.step_rolling(lock_mask, stop_act)
            else:
                probs = F.softmax(out["act_logits"][0], dim=-1).cpu().numpy()
                act_descs = labels.get("action_descs", [])
                top_k = probs.argsort()[::-1][:3]
                top_str = " | ".join(
                    f"{probs[idx]*100:4.1f}% {clean_tag(act_descs[idx]) if idx < len(act_descs) else f'Act#{idx}'}"
                    for idx in top_k
                    if probs[idx] > 1e-4
                )
                act_idx = int(torch.distributions.Categorical(probs=torch.from_numpy(probs)).sample().item()) if stochastic else int(top_k[0])
                chosen_desc = clean_tag(act_descs[act_idx]) if act_idx < len(act_descs) else f"Act#{act_idx}"
                log(f"  [Step {step_idx:3d} {phase}] 候选Top3: {top_str}")
                log(f"    ==> 执行: {chosen_desc}  (V={val:+.4f}, P_win={pwin*100:.1f}%)")
                obs_raw, reward, done, info = env.step_action(act_idx)

                if not done and info.get("num_loadouts", 0) > 1:
                    cand_obs = env.get_loadout_obs()
                    if len(cand_obs) > 1:
                        cand_batch = collate_obs([encode_obs(o) for o in cand_obs], device)
                        with torch.no_grad():
                            cand_vals = model(cand_batch)["value"].cpu().numpy()
                        best_loadout = int(cand_vals.argmax())
                        scores_str = ", ".join(f"方案{i}:{v:+.4f}" for i, v in enumerate(cand_vals))
                        log(f"  [方案2 Value Reranking] {scores_str} ==> 选用 方案{best_loadout}")
                        obs_raw = env.select_loadout(best_loadout)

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


# 按训练时实际记录到的 (seed, actions) 精确回放破纪录那一局，保证复盘关卡与录像完全一致
def replay_recorded_episode(
    model: SNDEntityTransformer,
    device: torch.device,
    difficulty: int,
    seed: int,
    recorded_actions: list[tuple],
    out_path: str | Path,
    header_title: str = "SND-Net 破纪录对局精确回放",
) -> Path:
    was_training = model.training
    model.eval()
    env = SNDGymEnv(difficulty=difficulty)
    obs_raw = env.reset(seed=seed)
    lines: list[str] = [f"# {header_title}", ""]

    last_level = -1
    last_turn = -1
    total_reward = 0.0
    step_idx = 0

    try:
        for act in recorded_actions:
            kind = act[0]
            if kind == "LOADOUT":
                obs_raw = env.select_loadout(int(act[1]))
                lines.append(f"  [方案2 Value Reranking] ==> 选用 方案{int(act[1])}")
                continue

            labels = env.get_trace_labels()
            enc = encode_obs(obs_raw)
            batch = collate_obs([enc], device)
            with torch.no_grad():
                out = model(batch)
                val = float(out["value"][0].item())
                pwin = float(torch.sigmoid(out["pwin_logit"][0]).item())

            lvl = int(obs_raw.get("level", 1))
            turn = int(obs_raw.get("turn", 0))
            phase = obs_raw["phase"]

            if lvl != last_level:
                last_level = lvl
                last_turn = -1
                lines.append(f"\n==================== 第 {lvl}/20 关 ====================")
                paste = labels.get("paste_str", "")
                if paste:
                    lines.append(f"> **原版游戏粘贴导入码 (Paste Mode)**:\n> `{paste}`\n")

            if turn != last_turn and phase in ("ROLLING", "TARGETING"):
                last_turn = turn
                lines.append(f"--- [Turn {turn}] 魔力 {obs_raw['mana']}/{obs_raw['max_mana']} | 重掷剩余 {obs_raw['rerolls']} | AI局面估值 V={val:+.4f} ---")
                for i, h in enumerate(obs_raw["heroes"]):
                    h_name = clean_tag(labels["hero_names"][i]) if i < len(labels["hero_names"]) else f"Hero#{i}"
                    h_side = clean_tag(labels["hero_up_descs"][i]) if i < len(labels["hero_up_descs"]) else "?"
                    status = "阵亡" if h["dead"] else f"HP={h['hp']}/{h['max_hp']} 盾={h['shields']} 预计受击={h['incoming']}"
                    lock_tag = " [已锁]" if h.get("locked") else ""
                    lines.append(f"  英雄 {i}: {h_name:<12} | {status:<28} | 当前面: {h_side}{lock_tag}")
                for i, m in enumerate(obs_raw["monsters"]):
                    m_name = clean_tag(labels["monster_names"][i]) if i < len(labels["monster_names"]) else f"Monster#{i}"
                    m_int = clean_tag(labels["monster_intents"][i]) if i < len(labels["monster_intents"]) else "?"
                    tgt = m["tgt_hero"]
                    tgt_str = clean_tag(labels["hero_names"][tgt]) if 0 <= tgt < len(labels["hero_names"]) else "无/全体"
                    status = "已死亡/逃跑" if m["dead"] else f"HP={m['hp']}/{m['max_hp']} 盾={m['shields']}"
                    lines.append(f"  怪物 {i}: {m_name:<12} | {status:<20} | 意图: {m_int} -> 目标[{tgt_str}]")

            step_idx += 1
            if kind == "ROLL":
                _, lock_mask, stop_act = act
                already_locked = [
                    clean_tag(labels["hero_names"][i])
                    for i, h in enumerate(obs_raw["heroes"])
                    if h.get("locked") and i < len(labels["hero_names"])
                ]
                if stop_act:
                    cur_lock_str = f"已锁: {', '.join(already_locked)}" if already_locked else "当前无锁骰"
                    lines.append(f"  [Step {step_idx:3d} ROLLING] 停止重掷 ({cur_lock_str})")
                else:
                    lock_str = ", ".join(
                        f"{clean_tag(labels['hero_names'][i])}:{'锁' if lock_mask[i] else '重掷'}"
                        for i in range(len(lock_mask))
                        if i < len(labels["hero_names"]) and enc.hero_alive_mask[i]
                    )
                    lines.append(f"  [Step {step_idx:3d} ROLLING] 重掷 [{lock_str}]")
                obs_raw, reward, done, info = env.step_rolling(lock_mask, stop_act)
            else:
                act_idx = int(act[1])
                act_descs = labels.get("action_descs", [])
                chosen_desc = clean_tag(act_descs[act_idx]) if act_idx < len(act_descs) else f"Act#{act_idx}"
                lines.append(f"  [Step {step_idx:3d} {phase}] 执行: {chosen_desc}  (V={val:+.4f}, P_win={pwin*100:.1f}%)")
                obs_raw, reward, done, info = env.step_action(act_idx)

            total_reward += reward
            if done:
                win_str = "胜利通关!" if info.get("victory") else f"止步第 {info.get('level', last_level)} 关"
                lines.append(f"\n==================== 对局结束: {win_str} | 总步数={step_idx} | 累计奖励={total_reward:+.4f} ====================")
                break
    finally:
        env.close()
        if was_training:
            model.train()

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_replay(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    probe = SNDGymEnv(difficulty=args.difficulty)
    meta = probe.meta
    probe.close()

    cfg = ModelConfig.cpu_test(meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(meta)
    model = SNDEntityTransformer(cfg).to(device)
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])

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
    )


def main() -> None:
    p = argparse.ArgumentParser(description="SND-Net Human-Readable Replay & SaveState Exporter")
    p.add_argument("--ckpt", type=str, default="checkpoints/snd_net_u100.pt")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="cpu_test")
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=str, default="replays/replay_latest.md")
    args = p.parse_args()
    run_replay(args)


if __name__ == "__main__":
    main()
