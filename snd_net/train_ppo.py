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
    clean_tag,
    describe_action_from_obs,
    format_eff_short,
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
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    n_envs = max(1, int(args.num_envs))
    envs = [SNDGymEnv(difficulty=args.difficulty) for _ in range(n_envs)]
    cfg = ModelConfig.cpu_test(envs[0].meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(envs[0].meta)
    model = SNDEntityTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    start_update = 1
    resume_path: Path | None = None
    explicit_resume = False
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
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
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
    ep_ids = [i * 100000 for i in range(n_envs)]
    battle_ids = [i * 1000000 for i in range(n_envs)]
    ep_returns = [0.0 for _ in range(n_envs)]
    ep_trace_lines: list[list[str]] = [[] for _ in range(n_envs)]
    ep_replay_events: list[list[dict]] = [[] for _ in range(n_envs)]
    ep_trace_lvl: list[int] = [-1 for _ in range(n_envs)]
    ep_trace_turn: list[int] = [-1 for _ in range(n_envs)]
    ep_trace_phase: list[str] = ["" for _ in range(n_envs)]
    ep_trace_step: list[int] = [0 for _ in range(n_envs)]
    ep_cached_labels: list[dict] = [{} for _ in range(n_envs)]
    eff_names = envs[0].eff_names
    best_ep_id = -1
    best_ep_trace: list[str] = []
    best_ep_events: list[dict] = []
    ep_wins = 0
    ep_losses = 0
    max_level_seen = 1
    ROLLING_ID = PHASE_TO_ID["ROLLING"]

    steps_per_env = max(1, args.rollout_steps // n_envs)
    # 每个 Java 环境一个线程：阻塞式 IPC 等待期间释放 GIL，可真正并行推进游戏逻辑
    executor = ThreadPoolExecutor(max_workers=n_envs)

    for update in range(start_update, args.updates + 1):
        prev_max_lvl = max_level_seen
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

            # 需要时并行拉取人类可读标签与每回合 SaveState，与 GPU 前向重叠执行
            label_futs = {}
            turn_paste_envs: set[int] = set()
            for e_i in range(n_envs):
                pc = phases[e_i]
                tc = int(obs_raw_list[e_i].get("turn", 0))
                need_turn_paste = pc in ("ROLLING", "TARGETING") and (
                    ep_trace_phase[e_i] not in ("ROLLING", "TARGETING") or tc != ep_trace_turn[e_i]
                )
                if pc in ("PARTY_SELECT", "LEVEL_END_HERO", "LEVEL_END_ITEM") or need_turn_paste:
                    label_futs[e_i] = executor.submit(envs[e_i].get_trace_labels)
                    if need_turn_paste:
                        turn_paste_envs.add(e_i)

            # 1) 主线程完成 GPU 批量推理与动作采样，生成每个环境的一步决策
            decisions = []
            with torch.no_grad():
                out = model(batch)
                vals = out["value"].cpu().numpy()
                pwins = torch.sigmoid(out["pwin_logit"]).cpu().numpy()

            for e_i, fut in label_futs.items():
                ep_cached_labels[e_i] = fut.result()
                if e_i in turn_paste_envs and ep_cached_labels[e_i].get("paste_str"):
                    ep_replay_events[e_i].append({
                        "t": "STATE",
                        "lvl": levels[e_i],
                        "turn": int(obs_raw_list[e_i].get("turn", 0)),
                        "paste": ep_cached_labels[e_i]["paste_str"],
                    })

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
                else:
                    dist = Categorical(logits=out["act_logits"][e_i])
                    act_idx = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    stop_act = 0
                    lock_sample = np.zeros(len(enc.hero_alive_mask), dtype=np.int64)

                decisions.append((enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp))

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
                enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp = d
                next_raw, reward, done, info = step_results[e_i]
                if e_i in selected_loadouts:
                    next_raw = selected_loadouts[e_i]

                if is_roll:
                    alive = enc.hero_alive_mask
                    h_names = ep_cached_labels[e_i].get("hero_names", [])
                    heroes_cur = obs_raw_list[e_i].get("heroes", [])
                    if stop_act:
                        locked_names = [clean_tag(h_names[hi]) for hi, hh in enumerate(heroes_cur) if hh.get("locked") and hi < len(h_names)]
                        act_text = f"停止重掷 ({'已锁: ' + ', '.join(locked_names) if locked_names else '当前无锁骰'})"
                    else:
                        parts = []
                        for hi in range(len(lock_sample)):
                            if not alive[hi]:
                                continue
                            hn = clean_tag(h_names[hi]) if hi < len(h_names) else f"Hero#{hi}"
                            up_i = int(heroes_cur[hi].get("up_idx", 0))
                            sides = heroes_cur[hi].get("sides", [])
                            sd = format_eff_short(sides[up_i], eff_names) if 0 <= up_i < len(sides) else "?"
                            parts.append(f"{hn}:{'锁' if lock_sample[hi] else '重掷'}({sd})")
                        act_text = f"重掷 [{', '.join(parts)}]"
                    ep_replay_events[e_i].append({
                        "t": "ROLL",
                        "lock": lock_sample.tolist(),
                        "stop": stop_act,
                        "sides_up": [int(h.get("up_idx", 0)) for h in next_raw.get("heroes", [])],
                        "val": round(val, 4),
                        "pwin": round(pwin, 4),
                        "text": act_text,
                    })
                else:
                    act_text = describe_action_from_obs(obs_raw_list[e_i], ep_cached_labels[e_i], eff_names, act_idx)
                    if e_i in selected_loadout_idx:
                        summary = loadout_summaries.get(e_i, "")
                        act_text += f" | 方案2选用配装#{selected_loadout_idx[e_i]}" + (f" ({summary})" if summary else "")
                    if phase_cur == "TARGETING" and 0 <= act_idx < len(obs_raw_list[e_i].get("actions", [])):
                        a_obj = obs_raw_list[e_i]["actions"][act_idx]
                        ep_replay_events[e_i].append({
                            "t": "TARGETING",
                            "kind": int(a_obj["kind"]),
                            "src": int(a_obj["src_idx"]),
                            "tgt_type": int(a_obj["tgt_type"]),
                            "tgt_idx": int(a_obj["tgt_idx"]),
                            "val": round(val, 4),
                            "pwin": round(pwin, 4),
                            "text": act_text,
                        })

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
                if fin_lvl > max_level_seen:
                    max_level_seen = fin_lvl
                    best_ep_id = ep_ids[e_i]
                    best_ep_trace = list(ep_trace_lines[e_i])
                    best_ep_events = list(ep_replay_events[e_i])
                elif ep_ids[e_i] == best_ep_id:
                    best_ep_trace = list(ep_trace_lines[e_i])
                    best_ep_events = list(ep_replay_events[e_i])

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
                    ep_replay_events[e_i].clear()
                    ep_trace_lvl[e_i] = -1
                    ep_trace_turn[e_i] = -1
                    ep_trace_phase[e_i] = ""
                    ep_trace_step[e_i] = 0
                    ep_seeds[e_i] = args.seed + ep_ids[e_i] * 131 + e_i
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
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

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
                v_loss = 0.5 * F.mse_loss(out["value"], ret_t)
                ent_loss = -ent.mean()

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

                loss = pi_loss + 0.5 * v_loss + args.ent_coef * ent_loss + aux_loss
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
        broke_record = max_level_seen > prev_max_lvl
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
                header_title=f"SND-Net 破纪录精确复盘 ({tag}, max_lvl={max_level_seen})",
                replay_events=best_ep_events,
            )
            print(f"  -> [Record Replay saved] {record_path}")
        # 每 replay_every 次 update（或保存 checkpoint 时）生成一次评估复盘
        if is_periodic_replay or is_ckpt:
            tag = f"epoch_u{update}" if is_periodic_replay else f"ckpt_u{update}"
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--replay-dir", type=str, default="replays")
    p.add_argument("--replay-every", type=int, default=50, help="每 N 次 update 生成一次评估 replay（<=0 关闭）")
    p.add_argument("--log-dir", type=str, default="logs", help="结构化训练日志目录")
    p.add_argument("--log-every", type=int, default=1, help="每 N 次 update 写一条 JSONL 日志（默认每次）")
    p.add_argument("--resume", type=str, default="", help="checkpoint 路径、目录，或 auto/latest")
    p.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="未指定 --resume 时自动从 save-dir 的 update 最大 checkpoint 续训",
    )
    args = p.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
