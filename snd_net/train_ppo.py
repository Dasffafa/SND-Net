"""PPO + GAE trainer for SND-Net (supports multi-env parallel rollout, aux heads & RTX 4050/4060 GPU)."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from snd_net.env import SNDGymEnv
from snd_net.eval_replay import (
    MACRO_PHASES,
    OPTION_PHASES,
    clean_tag,
    format_option_step_text,
    describe_action_from_obs,
    format_eff_short,
    format_rolling_step_text,
    format_trace_step,
    generate_replay_from_model,
    save_recorded_trace,
)
from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import EncodedObs, PHASE_TO_ID, collate_obs, encode_obs


# 单步轨迹缓存：保存送入 PPO 更新与辅助监督头所需的全部信息
@dataclass
class StepRecord:
    obs: EncodedObs
    is_rolling: bool
    action_idx: int           # 非掷骰阶段的动作索引
    roll_stop: int            # 掷骰阶段是否停骰
    roll_lock: np.ndarray     # 掷骰阶段各英雄锁骰掩码
    log_prob: float
    value: float
    reward: float
    done: bool
    env_idx: int
    episode_id: int
    battle_id: int
    level: int
    is_macro: bool = False
    # 辅助监督目标（仅在对应局/战斗在当前 rollout 内结束时有效）
    has_ep_target: bool = False
    target_win: float = 0.0
    target_levels_left: float = 0.0
    has_battle_target: bool = False
    target_npd: float = 0.0


# 广义优势估计 (GAE)：按单条环境轨迹从后往前计算优势函数与目标回报
def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - float(dones[t])
        next_val = last_value if t == T - 1 else float(values[t + 1])
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


# 策略重评估：计算当前网络在历史采样动作上的新对数概率与熵
def evaluate_policy_step(
    model: SNDEntityTransformer,
    batch: dict[str, torch.Tensor],
    is_rolling: torch.Tensor,
    action_idx: torch.Tensor,
    roll_stop: torch.Tensor,
    roll_lock: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    out = model(batch)
    B = is_rolling.shape[0]
    log_probs = torch.zeros(B, device=is_rolling.device)
    entropies = torch.zeros(B, device=is_rolling.device)

    non_roll = ~is_rolling
    if non_roll.any():
        dist = Categorical(logits=out["act_logits"][non_roll])
        log_probs[non_roll] = dist.log_prob(action_idx[non_roll])
        entropies[non_roll] = dist.entropy()

    if is_rolling.any():
        stop_dist = Bernoulli(logits=out["stop_logit"][is_rolling])
        lp_stop = stop_dist.log_prob(roll_stop[is_rolling].float())
        ent_stop = stop_dist.entropy()

        alive = batch["hero_alive_mask"][is_rolling]
        lock_dist = Bernoulli(logits=out["lock_logits"][is_rolling])
        not_stopping = (roll_stop[is_rolling] == 0).unsqueeze(-1)
        lock_mask = alive & not_stopping
        lp_lock = (lock_dist.log_prob(roll_lock[is_rolling].float()) * lock_mask).sum(dim=-1)
        ent_lock = (lock_dist.entropy() * lock_mask).sum(dim=-1)

        log_probs[is_rolling] = lp_stop + lp_lock
        entropies[is_rolling] = ent_stop + ent_lock

    return log_probs, entropies, out


# 在 save-dir 中查找 update 编号最大的 checkpoint；没有匹配命名时退回最新文件
def find_latest_checkpoint(save_dir: Path | str) -> Path | None:
    d = Path(save_dir)
    if not d.is_dir():
        return None
    latest: Path | None = None
    latest_update = -1
    for p in d.glob("snd_net_u*.pt"):
        try:
            upd = int(p.stem.rsplit("_u", 1)[-1])
        except ValueError:
            continue
        if upd > latest_update:
            latest_update, latest = upd, p
    if latest is None:
        candidates = sorted(d.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        latest = candidates[0] if candidates else None
    return latest


# 主训练循环：多环境并行采样 -> GAE 与辅助目标回填 -> PPO + Aux 反向传播更新
def run_training(args: argparse.Namespace) -> None:
    if getattr(args, "fresh", False):
        rm_ckpts = 0
        if args.save_dir and Path(args.save_dir).is_dir():
            for p in Path(args.save_dir).glob("*.pt"):
                p.unlink(missing_ok=True)
                rm_ckpts += 1
        rm_replays = 0
        if args.replay_dir and Path(args.replay_dir).is_dir():
            for p in Path(args.replay_dir).glob("*.md"):
                p.unlink(missing_ok=True)
                rm_replays += 1
        print(f"[SND-Net] --fresh: removed {rm_ckpts} checkpoint(s) from {args.save_dir}, {rm_replays} replay(s) from {args.replay_dir}")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    n_envs = max(1, int(args.num_envs))
    envs = [SNDGymEnv(difficulty=args.difficulty) for _ in range(n_envs)]
    cfg = ModelConfig.cpu_test(envs[0].meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(envs[0].meta)
    model = SNDEntityTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    start_update = 1
    resume_path: Path | None = None
    explicit_resume = False
    if not getattr(args, "fresh", False):
        if args.resume:
            resume_arg = args.resume.strip()
            if resume_arg.lower() in ("auto", "latest"):
                resume_path = find_latest_checkpoint(args.save_dir)
            else:
                explicit_resume = True
                candidate = Path(resume_arg)
                resume_path = find_latest_checkpoint(candidate) if candidate.is_dir() else candidate
        elif args.auto_resume:
            resume_path = find_latest_checkpoint(args.save_dir)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        state_dict = ckpt["model"]
        expanded_proj = False
        if "global_proj.weight" in state_dict:
            w_old = state_dict["global_proj.weight"]
            w_cur = model.global_proj.weight
            if w_old.shape[0] == w_cur.shape[0] and w_old.shape[1] < w_cur.shape[1]:
                padded = torch.zeros_like(w_cur)
                padded[:, : w_old.shape[1]] = w_old.to(padded.device)
                state_dict = dict(state_dict)
                state_dict["global_proj.weight"] = padded
                expanded_proj = True
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if expanded_proj or missing or unexpected:
            print(f"[SND-Net] Partial checkpoint load (missing={len(missing)}, unexpected={len(unexpected)}); optimizer state reset.")
        elif "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0)) + 1
        print(f"[SND-Net] Resumed from {resume_path} (next update={start_update})")
    elif explicit_resume:
        raise FileNotFoundError(f"checkpoint not found: {resume_path}")
    elif args.auto_resume or args.resume:
        print(f"[SND-Net] No checkpoint found in {args.save_dir}, starting fresh")

    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    log_path: Path | None = None
    if args.log_every > 0:
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"train_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        header = {
            "type": "run_start",
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(device),
            "preset": args.preset,
            "difficulty": args.difficulty,
            "num_envs": n_envs,
            "rollout_steps": args.rollout_steps,
            "minibatch": args.minibatch,
            "epochs": args.epochs,
            "updates": args.updates,
            "start_update": start_update,
            "lr": args.lr,
            "clip": args.clip,
            "ent_coef": args.ent_coef,
            "seed": args.seed,
            "params": sum(p.numel() for p in model.parameters()),
        }
        with log_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
        print(f"[SND-Net] Structured training log -> {log_path}")

    print(
        f"[SND-Net] device={device} preset={args.preset} num_envs={n_envs} "
        f"params={sum(p.numel() for p in model.parameters()):,} "
        f"rollout_steps={args.rollout_steps} updates={args.updates}"
    )

    ep_seeds = [args.seed + i * 9973 for i in range(n_envs)]
    obs_raw_list = [env.reset(seed=ep_seeds[i]) for i, env in enumerate(envs)]
    failure_pool: list[tuple[int, str]] = []
    ep_is_retry = [False] * n_envs
    ep_is_snapshot = [False] * n_envs
    retry_rng = np.random.default_rng(args.seed + 7919)
    ep_ids = [i * 100000 for i in range(n_envs)]
    battle_ids = [i * 1000000 for i in range(n_envs)]
    ep_returns = [0.0 for _ in range(n_envs)]
    ep_trace_lines: list[list[str]] = [[] for _ in range(n_envs)]
    ep_trace_lvl: list[int] = [-1 for _ in range(n_envs)]
    ep_trace_turn: list[int] = [-1 for _ in range(n_envs)]
    ep_trace_phase: list[str] = ["" for _ in range(n_envs)]
    ep_trace_step: list[int] = [0 for _ in range(n_envs)]
    ep_cached_labels: list[dict] = [{} for _ in range(n_envs)]
    eff_names = envs[0].eff_names
    best_ep_id = -1
    best_ep_trace: list[str] = []
    ep_wins = 0
    ep_losses = 0
    max_level_seen = 1
    ROLLING_ID = PHASE_TO_ID["ROLLING"]

    steps_per_env = max(1, args.rollout_steps // n_envs)
    # 每个 Java 环境一个线程：阻塞式 IPC 等待期间释放 GIL，可真正并行推进游戏逻辑
    executor = ThreadPoolExecutor(max_workers=n_envs)

    for update in range(start_update, args.updates + 1):
        prev_max_lvl = max_level_seen
        record_updated = False
        t0 = time.time()
        per_env_records: list[list[StepRecord]] = [[] for _ in range(n_envs)]
        completed_ep_rets: list[float] = []
        model.eval()

        # 阶段一：GPU 批量前向推理，随后各 Java 环境通过线程池并行推进
        for _ in range(steps_per_env):
            encs = [encode_obs(o) for o in obs_raw_list]
            batch = collate_obs(encs, device)

            phases = [obs_raw_list[e_i]["phase"] for e_i in range(n_envs)]
            levels = [int(obs_raw_list[e_i].get("level", 1)) for e_i in range(n_envs)]

            # 需要时并行拉取人类可读标签，与 GPU 前向重叠执行
            label_futs = {}
            for e_i in range(n_envs):
                pc = phases[e_i]
                need_entity_refresh = (
                    len(obs_raw_list[e_i].get("monsters", [])) > len(ep_cached_labels[e_i].get("monster_names", []))
                    or len(obs_raw_list[e_i].get("heroes", [])) > len(ep_cached_labels[e_i].get("hero_names", []))
                )
                if pc in MACRO_PHASES or need_entity_refresh or (
                    pc in ("ROLLING", "TARGETING") and ep_trace_phase[e_i] not in ("ROLLING", "TARGETING")
                ):
                    label_futs[e_i] = executor.submit(envs[e_i].get_trace_labels)

            # 1) 主线程完成 GPU 批量推理与动作采样，生成每个环境的一步决策
            decisions = []
            with torch.no_grad():
                out = model(batch)
                vals = out["value"].cpu().numpy()
                pwins = torch.sigmoid(out["pwin_logit"]).cpu().numpy()

            for e_i, fut in label_futs.items():
                ep_cached_labels[e_i] = fut.result()

            for e_i in range(n_envs):
                enc = encs[e_i]
                is_roll = (enc.phase_id == ROLLING_ID)
                val = float(vals[e_i])
                pwin = float(pwins[e_i])
                lvl = levels[e_i]
                phase_cur = phases[e_i]

                if is_roll:
                    stop_dist = Bernoulli(logits=out["stop_logit"][e_i])
                    stop_act = int(stop_dist.sample().item())
                    lock_dist = Bernoulli(logits=out["lock_logits"][e_i])
                    lock_sample = lock_dist.sample().cpu().numpy().astype(np.int64)
                    alive = enc.hero_alive_mask
                    lock_sample = lock_sample[: len(alive)] * alive.astype(np.int64)

                    lp = float(stop_dist.log_prob(torch.tensor(float(stop_act), device=device)).item())
                    if stop_act == 0:
                        alive_t = torch.from_numpy(alive).to(device)
                        ls_t = torch.from_numpy(lock_sample).float().to(device)
                        lp += float((lock_dist.log_prob(ls_t) * alive_t).sum().item())
                    act_idx = 0
                    roll_probs: tuple[float, list[float]] | None = (
                        float(stop_dist.probs.item()),
                        lock_dist.probs[: len(alive)].cpu().numpy().tolist(),
                    )
                else:
                    dist = Categorical(logits=out["act_logits"][e_i])
                    act_idx = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    stop_act = 0
                    lock_sample = np.zeros(len(enc.hero_alive_mask), dtype=np.int64)
                    roll_probs = None

                opt_probs = F.softmax(out["act_logits"][e_i], dim=-1).cpu().numpy() if phase_cur in OPTION_PHASES else None
                decisions.append((enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp, opt_probs, roll_probs))

            # 2) 各环境阻塞式 IPC 并行执行（读管道时释放 GIL）
            futures = []
            for e_i, d in enumerate(decisions):
                is_roll = d[1]
                act_idx = d[6]
                stop_act = d[7]
                lock_sample = d[8]
                if is_roll:
                    futures.append(executor.submit(envs[e_i].step_rolling, lock_sample.tolist(), stop_act))
                else:
                    futures.append(executor.submit(envs[e_i].step_action, act_idx))
            step_results = [f.result() for f in futures]

            # 3) 若有环境进入多配装战斗，集中批量做价值头 reranking，再并行应用
            loadout_envs = [
                e_i for e_i, (_, _, done, info) in enumerate(step_results)
                if not done and info.get("num_loadouts", 0) > 1
            ]
            selected_loadouts: dict[int, dict] = {}
            selected_loadout_idx: dict[int, int] = {}
            loadout_summaries: dict[int, str] = {}
            if loadout_envs:
                cand_futs = {e_i: executor.submit(envs[e_i].get_loadout_obs) for e_i in loadout_envs}
                per_env_cands = {e_i: cand_futs[e_i].result() for e_i in loadout_envs}

                flat_obs = []
                groups: dict[int, list[int]] = {}
                for e_i in loadout_envs:
                    cands = per_env_cands[e_i]
                    if len(cands) > 1:
                        groups[e_i] = list(range(len(cands)))
                        flat_obs.extend(cands)

                if flat_obs:
                    with torch.no_grad():
                        cand_vals = model(
                            collate_obs([encode_obs(o) for o in flat_obs], device)
                        )["value"].cpu().numpy()
                    offset = 0
                    best_idx: dict[int, int] = {}
                    for e_i, cand_ids in groups.items():
                        seg = cand_vals[offset : offset + len(cand_ids)]
                        offset += len(cand_ids)
                        best_idx[e_i] = int(np.argmax(seg))
                    sel_futs = {
                        e_i: executor.submit(envs[e_i].select_loadout, best)
                        for e_i, best in best_idx.items()
                    }
                    selected_loadouts = {e_i: fut.result() for e_i, fut in sel_futs.items()}
                    selected_loadout_idx = dict(best_idx)
                    sum_futs = {e_i: executor.submit(envs[e_i].get_loadout_summary) for e_i in best_idx}
                    loadout_summaries = {e_i: fut.result() for e_i, fut in sum_futs.items()}

            # 4) 主线程统一回填 trace/记录/计数与辅助监督目标
            for e_i, d in enumerate(decisions):
                enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp, opt_probs, roll_probs = d
                next_raw, reward, done, info = step_results[e_i]
                if e_i in selected_loadouts:
                    next_raw = selected_loadouts[e_i]

                if is_roll:
                    sp, lps = roll_probs if roll_probs is not None else (None, None)
                    act_text = format_rolling_step_text(
                        obs_before=obs_raw_list[e_i],
                        obs_after=next_raw,
                        labels=ep_cached_labels[e_i],
                        eff_names=eff_names,
                        lock_mask=lock_sample.tolist(),
                        stop_act=stop_act,
                        alive_mask=list(enc.hero_alive_mask),
                        stop_prob=sp,
                        lock_probs=lps,
                    )
                else:
                    if phase_cur in OPTION_PHASES:
                        act_text = format_option_step_text(obs_raw_list[e_i], ep_cached_labels[e_i], act_idx, probs=opt_probs)
                    else:
                        act_text = describe_action_from_obs(obs_raw_list[e_i], ep_cached_labels[e_i], eff_names, act_idx)
                    if info.get("equip_done"):
                        eq_sum = envs[e_i].get_loadout_summary()
                        act_text += f"\n    └─ 全队最终配装: {eq_sum or '无'}"
                    if e_i in selected_loadout_idx:
                        summary = loadout_summaries.get(e_i, "")
                        act_text += f" | 方案2选用配装#{selected_loadout_idx[e_i]}" + (f" ({summary})" if summary else "")

                ep_trace_step[e_i] += 1
                step_lines, ep_trace_lvl[e_i], ep_trace_turn[e_i] = format_trace_step(
                    obs_raw_list[e_i], ep_cached_labels[e_i], eff_names, ep_trace_step[e_i],
                    val, pwin, act_text, ep_trace_lvl[e_i], ep_trace_turn[e_i], ep_trace_phase[e_i],
                )
                ep_trace_phase[e_i] = phase_cur
                ep_trace_lines[e_i].extend(step_lines)

                ep_returns[e_i] += reward
                fin_lvl = int(info.get("level", lvl))
                if done:
                    end_tag = "胜利通关!" if info.get("victory") else f"止步第 {fin_lvl} 关"
                    ep_trace_lines[e_i].append(f"\n==================== 对局结束: {end_tag} | 总步数={ep_trace_step[e_i]} | 累计奖励={ep_returns[e_i]:+.4f} ====================")
                if not ep_is_snapshot[e_i]:
                    if fin_lvl > max_level_seen:
                        max_level_seen = fin_lvl
                        record_updated = True
                        best_ep_id = ep_ids[e_i]
                        best_ep_trace = list(ep_trace_lines[e_i])
                    elif ep_ids[e_i] == best_ep_id:
                        best_ep_trace = list(ep_trace_lines[e_i])

                rec = StepRecord(
                    obs=enc,
                    is_rolling=is_roll,
                    action_idx=act_idx,
                    roll_stop=stop_act,
                    roll_lock=lock_sample,
                    log_prob=lp,
                    value=val,
                    reward=reward,
                    done=done,
                    env_idx=e_i,
                    episode_id=ep_ids[e_i],
                    battle_id=battle_ids[e_i],
                    level=lvl,
                    is_macro=(phase_cur in MACRO_PHASES),
                )
                per_env_records[e_i].append(rec)

                # 若战斗刚刚结束，把真实非永死阵亡率回填到本场战斗所有步
                if info.get("battle_ended"):
                    npd = float(info.get("non_perma_death_rate", 0.0))
                    b_id = battle_ids[e_i]
                    for prev_r in reversed(per_env_records[e_i]):
                        if prev_r.battle_id != b_id:
                            break
                        prev_r.has_battle_target = True
                        prev_r.target_npd = npd
                    battle_ids[e_i] += 1

                # 若整局结束，把真实胜负和剩余关卡数回填到本局所有步
                if done:
                    won = bool(info.get("victory", False))
                    if won:
                        ep_wins += 1
                    else:
                        ep_losses += 1
                    completed_ep_rets.append(ep_returns[e_i])
                    total_eps = ep_wins + ep_losses
                    if args.replay_dir and fin_lvl >= 20 and ep_trace_lines[e_i]:
                        res_tag = "win" if won else "loss"
                        l20_tag = f"lvl20_{res_tag}_ep{total_eps}_u{update}"
                        l20_path = Path(args.replay_dir) / f"{l20_tag}.md"
                        save_recorded_trace(
                            trace_lines=list(ep_trace_lines[e_i]),
                            out_path=l20_path,
                            header_title=f"SND-Net 第20关复盘 ({'胜利通关' if won else '止步20关'}, 第 {total_eps} 局, u{update})",
                        )
                        print(f"  -> [Level 20 Replay saved] {l20_path}")
                    elif args.replay_dir and total_eps % 100 == 0 and ep_trace_lines[e_i]:
                        ep_tag = f"ep{total_eps}_lvl{fin_lvl}_u{update}"
                        ep_path = Path(args.replay_dir) / f"{ep_tag}.md"
                        save_recorded_trace(
                            trace_lines=list(ep_trace_lines[e_i]),
                            out_path=ep_path,
                            header_title=f"SND-Net 每100局精确复盘 (第 {total_eps} 局, lvl={fin_lvl}, u{update})",
                        )
                        print(f"  -> [Episode Replay saved] {ep_path}")
                    ep_returns[e_i] = 0.0

                    cur_ep = ep_ids[e_i]
                    for prev_r in reversed(per_env_records[e_i]):
                        if prev_r.episode_id != cur_ep:
                            break
                        prev_r.has_ep_target = True
                        prev_r.target_win = 1.0 if won else 0.0
                        prev_r.target_levels_left = max(0.0, float(fin_lvl - prev_r.level)) / 20.0

                    ep_ids[e_i] += 1
                    ep_trace_lines[e_i].clear()
                    ep_trace_lvl[e_i] = -1
                    ep_trace_turn[e_i] = -1
                    ep_trace_phase[e_i] = ""
                    ep_trace_step[e_i] = 0
                    ep_seeds[e_i] = args.seed + ep_ids[e_i] * 131 + e_i

                    pre_snap = info.get("pre_battle_snapshot", "")
                    if (not won) and pre_snap and fin_lvl >= args.snapshot_min_level and args.snapshot_pool_size > 0:
                        if len(failure_pool) >= args.snapshot_pool_size:
                            failure_pool.pop(0)
                        failure_pool.append((fin_lvl, pre_snap))

                    do_retry = (
                        (not won)
                        and bool(pre_snap)
                        and (not ep_is_retry[e_i])
                        and (args.retry_on_death_prob > 0.0)
                        and (float(retry_rng.random()) < args.retry_on_death_prob)
                    )
                    do_pool = (
                        (not do_retry)
                        and bool(failure_pool)
                        and (args.snapshot_mix_prob > 0.0)
                        and (float(retry_rng.random()) < args.snapshot_mix_prob)
                    )
                    if do_retry:
                        try:
                            obs_raw_list[e_i] = envs[e_i].reset_from_snapshot(pre_snap, seed=ep_seeds[e_i])
                            ep_is_retry[e_i] = True
                            ep_is_snapshot[e_i] = True
                        except Exception:
                            ep_is_retry[e_i] = False
                            ep_is_snapshot[e_i] = False
                            obs_raw_list[e_i] = envs[e_i].reset(seed=ep_seeds[e_i])
                    elif do_pool:
                        k_cands = min(3, len(failure_pool))
                        cand_idx = retry_rng.integers(0, len(failure_pool), size=k_cands)
                        best_ci = max(cand_idx, key=lambda idx: failure_pool[int(idx)][0])
                        _snap_lvl, snap_str = failure_pool[int(best_ci)]
                        try:
                            obs_raw_list[e_i] = envs[e_i].reset_from_snapshot(snap_str, seed=ep_seeds[e_i])
                            ep_is_retry[e_i] = False
                            ep_is_snapshot[e_i] = True
                        except Exception:
                            ep_is_retry[e_i] = False
                            ep_is_snapshot[e_i] = False
                            obs_raw_list[e_i] = envs[e_i].reset(seed=ep_seeds[e_i])
                    else:
                        ep_is_retry[e_i] = False
                        ep_is_snapshot[e_i] = False
                        obs_raw_list[e_i] = envs[e_i].reset(seed=ep_seeds[e_i])
                else:
                    obs_raw_list[e_i] = next_raw

        # 按每条环境轨迹分别计算 GAE，再拼成总样本池
        with torch.no_grad():
            last_batch = collate_obs([encode_obs(o) for o in obs_raw_list], device)
            last_vals = model(last_batch)["value"].cpu().numpy()

        records: list[StepRecord] = []
        adv_list: list[np.ndarray] = []
        ret_list: list[np.ndarray] = []
        for e_i in range(n_envs):
            recs_e = per_env_records[e_i]
            rews_e = np.array([r.reward for r in recs_e], dtype=np.float32)
            vals_e = np.array([r.value for r in recs_e], dtype=np.float32)
            dones_e = np.array([r.done for r in recs_e], dtype=bool)
            adv_e, ret_e = compute_gae(rews_e, vals_e, dones_e, float(last_vals[e_i]))
            records.extend(recs_e)
            adv_list.append(adv_e)
            ret_list.append(ret_e)

        adv = np.concatenate(adv_list)
        returns = np.concatenate(ret_list)
        is_macro_all = np.array([r.is_macro for r in records], dtype=bool)
        adv_norm = np.zeros_like(adv)
        micro_m = ~is_macro_all
        if micro_m.sum() >= 2:
            adv_norm[micro_m] = (adv[micro_m] - adv[micro_m].mean()) / (adv[micro_m].std() + 1e-8)
        elif micro_m.any():
            adv_norm[micro_m] = adv[micro_m]
        if is_macro_all.sum() >= 2:
            adv_norm[is_macro_all] = (adv[is_macro_all] - adv[is_macro_all].mean()) / (adv[is_macro_all].std() + 1e-8)
        elif is_macro_all.any():
            adv_norm[is_macro_all] = adv[is_macro_all]

        # 阶段二：PPO-Clip + 价值损失 + 辅助监督头损失 + 熵正则
        model.train()
        N = len(records)
        indices = np.arange(N)
        total_loss_sum = 0.0
        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_ent = 0.0
        n_mb = 0

        for _epoch in range(args.epochs):
            np.random.shuffle(indices)
            for start in range(0, N, args.minibatch):
                mb_idx = indices[start : start + args.minibatch]
                mb_obs = [records[i].obs for i in mb_idx]
                batch = collate_obs(mb_obs, device)
                max_H = batch["hero_alive_mask"].shape[1]

                is_roll_t = torch.tensor([records[i].is_rolling for i in mb_idx], dtype=torch.bool, device=device)
                act_idx_t = torch.tensor([records[i].action_idx for i in mb_idx], dtype=torch.long, device=device)
                stop_t = torch.tensor([records[i].roll_stop for i in mb_idx], dtype=torch.long, device=device)
                lock_pad = np.zeros((len(mb_idx), max_H), dtype=np.int64)
                for row_i, rec_i in enumerate(mb_idx):
                    lk = records[rec_i].roll_lock
                    lock_pad[row_i, : len(lk)] = lk
                lock_t = torch.from_numpy(lock_pad).to(device)

                old_lp_t = torch.tensor([records[i].log_prob for i in mb_idx], dtype=torch.float32, device=device)
                adv_t = torch.tensor(adv_norm[mb_idx], dtype=torch.float32, device=device)
                ret_t = torch.tensor(returns[mb_idx], dtype=torch.float32, device=device)

                new_lp, ent, out = evaluate_policy_step(model, batch, is_roll_t, act_idx_t, stop_t, lock_t)
                ratio = torch.exp(new_lp - old_lp_t)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_t
                pi_loss = -torch.min(surr1, surr2).mean()
                    # 每个有效锁骰决策与停骰、普通动作一起归一化一次。
                    pi_loss_sum -= (lock_surr * roll_valid).sum()
                    pi_factor_count += roll_valid.sum()
                v_loss = 0.5 * F.mse_loss(out["value"], ret_t)
                is_macro_t = torch.tensor([records[i].is_macro for i in mb_idx], dtype=torch.bool, device=device)
                ent_w = torch.where(is_macro_t, torch.full_like(ent, args.macro_ent_coef), torch.full_like(ent, args.ent_coef))
                weighted_ent_loss = -(ent * ent_w).mean()

                # 辅助监督头损失（pwin_logit, levels_left, non_perma_death）
                aux_loss = torch.zeros((), device=device)
                ep_mask = torch.tensor([records[i].has_ep_target for i in mb_idx], dtype=torch.bool, device=device)
                if ep_mask.any():
                    tgt_win = torch.tensor([records[i].target_win for i in mb_idx], dtype=torch.float32, device=device)
                    tgt_lvl = torch.tensor([records[i].target_levels_left for i in mb_idx], dtype=torch.float32, device=device)
                    aux_loss = aux_loss + 0.1 * F.binary_cross_entropy_with_logits(out["pwin_logit"][ep_mask], tgt_win[ep_mask])
                    aux_loss = aux_loss + 0.05 * F.mse_loss(out["levels_left"][ep_mask], tgt_lvl[ep_mask])

                b_mask = torch.tensor([records[i].has_battle_target for i in mb_idx], dtype=torch.bool, device=device)
                if b_mask.any():
                    tgt_npd = torch.tensor([records[i].target_npd for i in mb_idx], dtype=torch.float32, device=device)
                    aux_loss = aux_loss + 0.1 * F.mse_loss(out["non_perma_death"][b_mask], tgt_npd[b_mask])

                loss = pi_loss + 0.5 * v_loss + weighted_ent_loss + aux_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss_sum += float(loss.item())
                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(ent.mean().item())
                n_mb += 1

        dt = time.time() - t0
        sps = N / max(1e-6, dt)
        ret_str = f"{np.mean(completed_ep_rets):+.3f}" if completed_ep_rets else "  n/a "
        print(
            f"[Update {update:4d}/{args.updates}] "
            f"sps={sps:6.1f} loss={total_loss_sum/n_mb:+.4f} pi={total_pi_loss/n_mb:+.4f} "
            f"v={total_v_loss/n_mb:.4f} ent={total_ent/n_mb:.3f} ret={ret_str} "
            f"alpha={model.item_prior_alpha.item():.3f} wins={ep_wins} losses={ep_losses} max_lvl={max_level_seen}"
        )
        is_ckpt = bool(args.save_dir and (update % args.save_every == 0 or update == args.updates))
        is_periodic_replay = bool(args.replay_every > 0 and update % args.replay_every == 0)
        broke_record = record_updated
        replay_path: Path | None = None
        if is_ckpt:
            ckpt_path = Path(args.save_dir) / f"snd_net_u{update}.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update}, ckpt_path)
        if broke_record and best_ep_trace:
            tag = f"best_lvl{max_level_seen}_u{update}"
            record_path = Path(args.replay_dir) / f"{tag}.md"
            save_recorded_trace(
                trace_lines=best_ep_trace,
                out_path=record_path,
                header_title=f"SND-Net 最高/齐平纪录精确复盘 ({tag}, max_lvl={max_level_seen})",
            )
            print(f"  -> [Record Replay saved] {record_path}")
        # 每 replay_every 次 update 生成一次评估复盘
        if is_periodic_replay:
            tag = f"epoch_u{update}"
            replay_path = Path(args.replay_dir) / f"{tag}.md"
            generate_replay_from_model(
                model=model,
                device=device,
                difficulty=args.difficulty,
                seed=args.seed + 1001,
                out_path=replay_path,
                header_title=f"SND-Net 周期评估复盘 ({tag}, max_lvl={max_level_seen})",
                quiet=True,
            )
            print(f"  -> [Replay saved] {replay_path}")

        # 每 N 次 update 写入一条结构化 JSONL 训练日志
        if log_path is not None and (update % args.log_every == 0 or update == args.updates):
            log_entry = {
                "type": "update",
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "update": update,
                "updates_total": args.updates,
                "samples": N,
                "sps": round(sps, 2),
                "loss": round(total_loss_sum / n_mb, 6),
                "pi_loss": round(total_pi_loss / n_mb, 6),
                "v_loss": round(total_v_loss / n_mb, 6),
                "entropy": round(total_ent / n_mb, 6),
                "ret": round(float(np.mean(completed_ep_rets)), 6) if completed_ep_rets else None,
                "alpha": round(float(model.item_prior_alpha.item()), 6),
                "wins": ep_wins,
                "losses": ep_losses,
                "max_level": max_level_seen,
                "elapsed_sec": round(dt, 3),
                "broke_record": broke_record,
                "checkpoint": str(ckpt_path) if is_ckpt else None,
                "replay": str(replay_path) if replay_path else None,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    executor.shutdown(wait=True)
    for env in envs:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="SND-Net PPO Trainer")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="cpu_test")
    p.add_argument("--difficulty", type=int, default=2, help="2=普通, 4=不公")
    p.add_argument("--num-envs", type=int, default=1, help="并行 Java 环境数，4050/4060 推荐 4~8")
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--macro-ent-coef", type=float, default=0.03, help="战外选人/选装/配装步的独立熵系数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--replay-dir", type=str, default="replays")
    p.add_argument("--replay-every", type=int, default=100, help="每 N 次 update 生成一次评估 replay（<=0 关闭）")
    p.add_argument("--log-dir", type=str, default="logs", help="结构化训练日志目录")
    p.add_argument("--log-every", type=int, default=1, help="每 N 次 update 写一条 JSONL 日志（默认每次）")
    p.add_argument("--resume", type=str, default="", help="checkpoint 路径、目录，或 auto/latest")
    p.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="未指定 --resume 时自动从 save-dir 的 update 最大 checkpoint 续训",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="丢弃 save-dir 中的旧权重(.pt)和 replay-dir 中的旧战报(.md)，从头开始训练",
    )
    p.add_argument("--retry-on-death-prob", type=float, default=0.5, help="战败后以该概率从本关战前快照原地重试 1 次（0 关闭）")
    p.add_argument("--snapshot-mix-prob", type=float, default=0.3, help="普通重置时从高危关卡快照池采样的概率（0 关闭）")
    p.add_argument("--snapshot-pool-size", type=int, default=256, help="高危战前快照池最大容量")
    p.add_argument("--snapshot-min-level", type=int, default=5, help="进入长期高危快照池的最低关卡")
    args = p.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
