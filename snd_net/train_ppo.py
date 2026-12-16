"""PPO + GAE trainer for SND-Net (supports multi-env parallel rollout, aux heads & RTX 4050/4060 GPU)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from snd_net.env import SNDGymEnv, default_data_dir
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
    evaluate_fixed_seeds,
)
from snd_net.model import ModelConfig, SNDEntityTransformer, load_checkpoint_model, set_turn_script_prior
from snd_net.turn_plan import beam_search_turn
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
    roll_stop_log_prob: float = 0.0
    roll_lock_log_probs: np.ndarray | None = None
    is_macro: bool = False
    is_item_phase: bool = False
    is_snapshot: bool = False
    # 辅助监督目标（仅在对应局/战斗在当前 rollout 内结束时有效）
    has_ep_target: bool = False
    target_win: float = 0.0
    target_levels_left: float = 0.0
    has_battle_target: bool = False
    target_npd: float = 0.0


# 广义优势估计 (GAE)：微观战斗步与宏观决策分别计算优势

def compute_macro_micro_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    battle_ids: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match SpireNet's reverse scan: combat GAE plus a macro semi-Markov stream.

    Negative battle IDs are macro actions. Between two macro actions, combat rewards
    are discounted by their actual decision count. At an episode terminal the macro
    trace resets; at a rollout cut the final value bootstraps both streams.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    battle_ids = np.asarray(battle_ids)
    T = len(rewards)
    if not (len(values) == len(dones) == len(battle_ids) == T):
        raise ValueError("GAE inputs must have equal lengths")
    adv = np.zeros(T, dtype=np.float64)
    if T == 0:
        return adv.astype(np.float32), adv.astype(np.float32)

    next_values = np.empty(T, dtype=np.float64)
    next_values[:-1] = values[1:]
    next_values[-1] = last_value
    next_values[dones] = 0.0

    micro_adv = 0.0
    discounted_combat_rewards = 0.0
    combat_distance = 0
    next_macro_value = last_value
    next_macro_adv = 0.0
    have_next_macro = False

    for t in range(T - 1, -1, -1):
        if dones[t]:
            discounted_combat_rewards = 0.0
            combat_distance = 0
            next_macro_value = 0.0
            next_macro_adv = 0.0
            have_next_macro = False
            micro_adv = 0.0
        elif t == T - 1:
            next_macro_value = last_value
            next_macro_adv = 0.0
            have_next_macro = False
        elif int(battle_ids[t]) < 0 and (t + 1 == T or int(battle_ids[t + 1]) < 0):
            next_macro_value = next_values[t]
            next_macro_adv = 0.0
            have_next_macro = False

        bid = int(battle_ids[t])
        if bid < 0:
            discount = gamma ** (1 + combat_distance)
            macro_adv = (
                rewards[t] + gamma * discounted_combat_rewards + discount * next_macro_value - values[t]
                + discount * gae_lambda * float(have_next_macro) * next_macro_adv
            )
            adv[t] = macro_adv
            discounted_combat_rewards = 0.0
            combat_distance = 0
            next_macro_value = values[t]
            next_macro_adv = macro_adv
            have_next_macro = True
            micro_adv = 0.0
        else:
            same_combat_next = t + 1 < T and int(battle_ids[t + 1]) == bid and not dones[t]
            delta = rewards[t] + gamma * next_values[t] - values[t]
            micro_adv = delta + gamma * gae_lambda * float(same_combat_next) * micro_adv
            adv[t] = micro_adv
            discounted_combat_rewards = rewards[t] + gamma * discounted_combat_rewards
            combat_distance += 1

    return adv.astype(np.float32), (adv + values).astype(np.float32)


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

        rerollable = batch["hero_reroll_mask"][is_rolling]
        lock_dist = Bernoulli(logits=out["lock_logits"][is_rolling])
        not_stopping = (roll_stop[is_rolling] == 0).unsqueeze(-1)
        lock_mask = rerollable & not_stopping
        lp_lock = (lock_dist.log_prob(roll_lock[is_rolling].float()) * lock_mask).sum(dim=-1)
        ent_lock = (lock_dist.entropy() * lock_mask).sum(dim=-1)
        elig_count = lock_mask.sum(dim=-1).clamp(min=1)

        # Keep the joint log-probability only for diagnostics; policy updates use
        # independent stop and per-hero factors in the PPO loss below.
        log_probs[is_rolling] = lp_stop + lp_lock
        entropies[is_rolling] = ent_stop + ent_lock / elig_count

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


def _set_global_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch PRNG seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 主训练循环：多环境并行采样 -> GAE 与辅助目标回填 -> PPO + Aux 反向传播更新
def run_training(args: argparse.Namespace) -> None:
    _set_global_seeds(args.seed)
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
        model, ckpt, cfg = load_checkpoint_model(
            resume_path,
            device=device,
            preset=args.preset,
            meta=envs[0].meta,
            allow_partial=getattr(args, "allow_partial_load", False),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
        if not getattr(args, "allow_partial_load", False) and "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as exc:
                print(f"[SND-Net] Optimizer state skipped ({exc}); using fresh optimizer.")
        start_update = int(ckpt.get("update", 0)) + 1
        print(f"[SND-Net] Resumed from {resume_path} (next update={start_update})")
    elif explicit_resume:
        raise FileNotFoundError(f"checkpoint not found: {resume_path}")
    else:
        if args.auto_resume or args.resume:
            print(f"[SND-Net] No checkpoint found in {args.save_dir}, starting fresh")
        cfg = ModelConfig.cpu_test(envs[0].meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(envs[0].meta)
        model = SNDEntityTransformer(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    script_coeffs_raw = str(getattr(args, "turn_script_coeffs", "") or "").replace(" ", "")
    if script_coeffs_raw:
        coeffs = [float(x) for x in script_coeffs_raw.split(",") if x]
        set_turn_script_prior(model, coeffs, freeze=bool(getattr(args, "freeze_turn_script", False)))
        print(
            f"[SND-Net] Turn script prior initialized: coeffs={coeffs} "
            f"freeze={bool(getattr(args, 'freeze_turn_script', False))}"
        )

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
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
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

    curriculum_levels = [int(x) for x in str(args.curriculum_levels).replace(" ", "").split(",") if x]
    curriculum_levels = [lv for lv in curriculum_levels if lv >= 3 and lv % 4 == 3]

    # 每局轮换起始关:若按环境索引固定取模,少量并行环境会永远只练其中几组关卡。
    curriculum_cursor = 0
    retry_rng = np.random.default_rng(args.seed + 7919)
    full_mix_prob = float(np.clip(getattr(args, "curriculum_full_prob", 0.25), 0.0, 1.0))

    def curriculum_start() -> int:
        nonlocal curriculum_cursor
        if not curriculum_levels:
            return 0
        if full_mix_prob > 0.0 and float(retry_rng.random()) < full_mix_prob:
            return 0
        lvl = int(curriculum_levels[curriculum_cursor % len(curriculum_levels)])
        curriculum_cursor += 1
        return lvl

    # 课程模式下每个 episode 只覆盖 4n-1 与 4n 两关；旧快照重试会破坏该任务边界。
    if curriculum_levels:
        args.retry_on_death_prob = 0.0
        args.snapshot_mix_prob = 0.0
        print(f"[SND-Net] Curriculum pairs (start -> boss): {curriculum_levels} (full_run_mix={full_mix_prob:.0%})")

    ep_seeds = [args.seed + i * 9973 for i in range(n_envs)]
    ep_cur_level = [curriculum_start() for _ in range(n_envs)]
    obs_raw_list = [
        env.reset(seed=ep_seeds[i], curriculum_start_level=ep_cur_level[i])
        for i, env in enumerate(envs)
    ]
    curriculum_stats: dict[int, list[int]] = {lv: [0, 0] for lv in curriculum_levels}
    failure_pool: list[tuple[int, str]] = []
    ep_is_retry = [False] * n_envs
    ep_is_snapshot = [False] * n_envs
    # Turn-end leaf observations persist across rollout updates until their battle ends.
    # Each entry accumulates discounted rewards step-by-step, so no rollout-boundary drop.
    turn_pending: list[list[dict]] = [[] for _ in range(n_envs)]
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
    search_rng = np.random.default_rng(args.seed + 12345)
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
        turn_leaf_samples: list[tuple[EncodedObs, float]] = []
        search_samples: list[tuple[EncodedObs, list[int], np.ndarray]] = []
        completed_ep_rets: list[float] = []
        fresh_completed = 0
        snapshot_completed = 0
        fresh_wins = 0
        fresh_losses = 0
        snapshot_wins = 0
        snapshot_losses = 0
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
                    raw_sample = lock_dist.sample().cpu().numpy().astype(np.int64)
                    alive = enc.hero_alive_mask
                    rerollable = enc.hero_reroll_mask
                    n_h = len(alive)
                    # Auto-locked alive heroes stay locked (1); dead heroes stay 0; rerollable heroes use sampled decision
                    lock_sample = np.where(rerollable, raw_sample[:n_h], alive.astype(np.int64))

                    stop_lp = float(stop_dist.log_prob(torch.tensor(float(stop_act), device=device)).item())
                    padded_lock = torch.zeros_like(out["lock_logits"][e_i])
                    padded_lock[:n_h] = torch.from_numpy(lock_sample).float().to(device)
                    lock_lps = lock_dist.log_prob(padded_lock).cpu().numpy()
                    lp = stop_lp
                    if stop_act == 0:
                        lp += float((lock_lps[:n_h] * rerollable).sum())
                    act_idx = 0
                    roll_probs: tuple[float, list[float]] | None = (
                        float(stop_dist.probs.item()),
                        lock_dist.probs[:n_h].cpu().numpy().tolist(),
                    )
                else:
                    dist = Categorical(logits=out["act_logits"][e_i])
                    act_idx = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    stop_act = 0
                    lock_sample = np.zeros(len(enc.hero_alive_mask), dtype=np.int64)
                    roll_probs = None

                opt_probs = F.softmax(out["act_logits"][e_i], dim=-1).cpu().numpy() if phase_cur in OPTION_PHASES else None
                decisions.append((enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp, opt_probs, roll_probs, stop_lp if is_roll else 0.0, lock_lps if is_roll else None))

            # 1.5) Playout-cap search distillation: on a fraction of TARGETING states,
            # run multi-step beam search (policy prior + exact engine transitions +
            # turn_value leaves) and record the search-improved root policy target.
            if (
                float(getattr(args, "search_train_prob", 0.0)) > 0.0
                and update >= int(getattr(args, "search_start_update", 0))
            ):
                for e_i, d in enumerate(decisions):
                    phase_cur_d = d[5]
                    if phase_cur_d != "TARGETING":
                        continue
                    if float(search_rng.random()) >= float(args.search_train_prob):
                        continue
                    result = beam_search_turn(
                        envs[e_i],
                        model,
                        device,
                        obs_raw_list[e_i],
                        beam_width=int(getattr(args, "search_beam_width", 2)),
                        branch_k=int(getattr(args, "search_top_k", 4)),
                        max_depth=int(getattr(args, "search_max_depth", 8)),
                        temperature=float(getattr(args, "search_temp", 0.05)),
                    )
                    teacher_idx = result.get("candidate_indices", [])
                    teacher_probs = result.get("teacher_probs")
                    if teacher_idx and teacher_probs is not None and len(teacher_probs) == len(teacher_idx):
                        search_samples.append((d[0], teacher_idx, teacher_probs))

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
                enc, is_roll, val, pwin, lvl, phase_cur, act_idx, stop_act, lock_sample, lp, opt_probs, roll_probs, stop_lp, lock_lps = d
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
                    roll_stop_log_prob=stop_lp,
                    roll_lock_log_probs=lock_lps,
                    value=val,
                    reward=reward,
                    done=done,
                    env_idx=e_i,
                    episode_id=ep_ids[e_i],
                    battle_id=battle_ids[e_i],
                    level=lvl,
                    is_macro=(phase_cur in MACRO_PHASES),
                    is_item_phase=False,
                    is_snapshot=ep_is_snapshot[e_i],
                )
                per_env_records[e_i].append(rec)

                # Accumulate this step's reward into every pending turn leaf of the current battle.
                cur_b_id = battle_ids[e_i]
                for pend in turn_pending[e_i]:
                    if int(pend["battle_id"]) == int(cur_b_id):
                        pend["reward_sum"] += float(pend["disc"]) * float(reward)
                        pend["disc"] *= float(args.gamma)

                # Turn-end leaf states: created after current reward (leaf is post-enemy-turn).
                if info.get("turn_ended"):
                    try:
                        leaf_obs_raw = envs[e_i].get_last_turn_end_obs()
                    except Exception:
                        leaf_obs_raw = None
                    if leaf_obs_raw is not None:
                        turn_pending[e_i].append({
                            "obs": encode_obs(leaf_obs_raw),
                            "reward_sum": 0.0,
                            "disc": 1.0,
                            "battle_id": battle_ids[e_i],
                        })

                # 若战斗刚刚结束，把真实非永死阵亡率回填到本场战斗所有步
                if info.get("battle_ended"):
                    npd = float(info.get("non_perma_death_rate", 0.0))
                    b_id = battle_ids[e_i]
                    for prev_r in reversed(per_env_records[e_i]):
                        if prev_r.battle_id != b_id:
                            break
                        prev_r.has_battle_target = True
                        prev_r.target_npd = npd
                    # Flush all turn leaves belonging to this battle (may span updates).
                    keep = []
                    for pend in turn_pending[e_i]:
                        if int(pend["battle_id"]) == int(b_id):
                            turn_leaf_samples.append((pend["obs"], float(pend["reward_sum"])))
                        else:
                            keep.append(pend)
                    turn_pending[e_i] = keep
                    battle_ids[e_i] += 1

                # 若整局结束，把真实胜负和剩余关卡数回填到本局所有步
                if done:
                    turn_pending[e_i].clear()
                    won = bool(info.get("victory", False))
                    if ep_is_snapshot[e_i]:
                        snapshot_completed += 1
                        snapshot_wins += int(won)
                        snapshot_losses += int(not won)
                    else:
                        fresh_completed += 1
                        fresh_wins += int(won)
                        fresh_losses += int(not won)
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

                    if curriculum_levels and ep_cur_level[e_i] in curriculum_stats:
                        curriculum_stats[ep_cur_level[e_i]][0 if won else 1] += 1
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
                    if curriculum_levels:
                        ep_is_retry[e_i] = False
                        ep_is_snapshot[e_i] = False
                        ep_cur_level[e_i] = curriculum_start()
                        obs_raw_list[e_i] = envs[e_i].reset(
                            seed=ep_seeds[e_i], curriculum_start_level=ep_cur_level[e_i]
                        )
                    elif do_retry:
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
            if not recs_e:
                continue
            rews_e = np.array([r.reward for r in recs_e], dtype=np.float32)
            vals_e = np.array([r.value for r in recs_e], dtype=np.float32)
            dones_e = np.array([r.done for r in recs_e], dtype=bool)
            battles_e = np.array([-1 if r.is_macro else r.battle_id for r in recs_e], dtype=np.int64)
            adv_e, ret_e = compute_macro_micro_gae(
                rews_e, vals_e, dones_e, battles_e, float(last_vals[e_i]), args.gamma, args.gae_lambda
            )
            records.extend(recs_e)
            adv_list.append(adv_e)
            ret_list.append(ret_e)

        if not adv_list:
            raise RuntimeError("rollout produced no policy records")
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
        total_macro_ent = 0.0
        total_micro_ent = 0.0
        total_macro_kl = 0.0
        total_micro_kl = 0.0
        total_turn_v_loss = 0.0
        total_search_loss = 0.0
        n_turn_v_mb = 0
        n_search_mb = 0
        n_macro_samples = 0
        n_micro_samples = 0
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
                old_stop_lp_t = torch.tensor([records[i].roll_stop_log_prob for i in mb_idx], dtype=torch.float32, device=device)
                old_lock_lp_pad = torch.zeros((len(mb_idx), max_H), dtype=torch.float32)
                for row_i, rec_i in enumerate(mb_idx):
                    if records[rec_i].roll_lock_log_probs is not None:
                        n_lock = min(max_H, len(records[rec_i].roll_lock_log_probs))
                        old_lock_lp_pad[row_i, :n_lock] = torch.from_numpy(records[rec_i].roll_lock_log_probs[:n_lock])
                old_lock_lp_t = old_lock_lp_pad.to(device)
                adv_t = torch.tensor(adv_norm[mb_idx], dtype=torch.float32, device=device)
                ret_t = torch.tensor(returns[mb_idx], dtype=torch.float32, device=device)

                new_lp, ent, out = evaluate_policy_step(model, batch, is_roll_t, act_idx_t, stop_t, lock_t)
                ratio = torch.exp(new_lp - old_lp_t)
                # Non-rolling actions use categorical PPO; rolling decisions are factored below.
                pi_loss_sum = torch.zeros((), device=device)
                pi_factor_count = torch.zeros((), device=device)
                non_roll = ~is_roll_t
                if non_roll.any():
                    nr_ratio = ratio[non_roll]
                    nr_adv = adv_t[non_roll]
                    nr_surr = torch.minimum(
                        nr_ratio * nr_adv,
                        torch.clamp(nr_ratio, 1.0 - args.clip, 1.0 + args.clip) * nr_adv,
                    )
                    pi_loss_sum -= nr_surr.sum()
                    pi_factor_count += nr_surr.numel()
                roll_mask = is_roll_t
                if roll_mask.any():
                    stop_new_lp = Bernoulli(logits=out["stop_logit"][roll_mask]).log_prob(stop_t[roll_mask].float())
                    stop_ratio = torch.exp(stop_new_lp - old_stop_lp_t[roll_mask])
                    stop_adv = adv_t[roll_mask]
                    stop_surr = torch.minimum(
                        stop_ratio * stop_adv,
                        torch.clamp(stop_ratio, 1.0 - args.clip, 1.0 + args.clip) * stop_adv,
                    )
                    pi_loss_sum -= stop_surr.sum()
                    pi_factor_count += stop_surr.numel()
                    roll_elig = batch["hero_reroll_mask"][roll_mask]
                    roll_valid = roll_elig & (stop_t[roll_mask] == 0).unsqueeze(-1)
                    lock_dist = Bernoulli(logits=out["lock_logits"][roll_mask])
                    lock_new_lp = lock_dist.log_prob(lock_t[roll_mask].float())
                    lock_ratio = torch.exp(lock_new_lp - old_lock_lp_t[roll_mask])
                    lock_adv = adv_t[roll_mask].unsqueeze(-1)
                    lock_surr = torch.minimum(
                        lock_ratio * lock_adv,
                        torch.clamp(lock_ratio, 1.0 - args.clip, 1.0 + args.clip) * lock_adv,
                    )
                    # 每个有效锁骰决策与停骰、普通动作一起归一化一次。
                    pi_loss_sum -= (lock_surr * roll_valid).sum()
                    pi_factor_count += roll_valid.sum()
                pi_loss = pi_loss_sum / pi_factor_count.clamp(min=1)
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

                hero_aux_mask = (
                    batch["hero_valid_mask"].unsqueeze(-1)
                    & batch["hero_alive_mask"].unsqueeze(-1)
                    & batch["hero_sides_nonblank"]
                )
                if hero_aux_mask.any():
                    aux_loss = aux_loss + 0.05 * F.mse_loss(
                        out["side_val_pred"][hero_aux_mask],
                        batch["hero_sides_base_val"][hero_aux_mask],
                    )

                loss = pi_loss + 0.5 * v_loss + weighted_ent_loss + aux_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss_sum += float(loss.item())
                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(ent.mean().item())
                macro_mask = is_macro_t
                micro_mask = ~is_macro_t
                if macro_mask.any():
                    total_macro_ent += float(ent[macro_mask].sum().item())
                    total_macro_kl += float((ratio[macro_mask] - 1.0 - torch.log(ratio[macro_mask])).sum().item())
                    n_macro_samples += int(macro_mask.sum().item())
                if micro_mask.any():
                    total_micro_ent += float(ent[micro_mask].sum().item())
                    total_micro_kl += float((ratio[micro_mask] - 1.0 - torch.log(ratio[micro_mask])).sum().item())
                    n_micro_samples += int(micro_mask.sum().item())
                n_mb += 1

            # Turn-end state value regression (separate from in-turn GAE value head).
            if turn_leaf_samples and float(getattr(args, "turn_value_coef", 0.0)) > 0.0:
                perm = np.random.permutation(len(turn_leaf_samples))
                for start in range(0, len(perm), args.minibatch):
                    chunk = [turn_leaf_samples[int(i)] for i in perm[start : start + args.minibatch]]
                    tb = collate_obs([c[0] for c in chunk], device)
                    tt = torch.tensor([c[1] for c in chunk], dtype=torch.float32, device=device)
                    tout = model(tb)
                    tv_loss = F.mse_loss(tout["turn_value"], tt)
                    loss = float(getattr(args, "turn_value_coef", 0.5)) * tv_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_turn_v_loss += float(tv_loss.item())
                    n_turn_v_mb += 1

            # Search-improved policy distillation (cross-entropy to planner distribution).
            if search_samples and float(getattr(args, "search_distill_coef", 0.0)) > 0.0:
                perm = np.random.permutation(len(search_samples))
                for start in range(0, len(perm), args.minibatch):
                    chunk = [search_samples[int(i)] for i in perm[start : start + args.minibatch]]
                    sb = collate_obs([c[0] for c in chunk], device)
                    sout = model(sb)
                    log_probs = F.log_softmax(sout["act_logits"], dim=-1)
                    per_sample = []
                    for row_i, (_obs, idxs, probs) in enumerate(chunk):
                        idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                        p_t = torch.tensor(probs, dtype=torch.float32, device=device)
                        per_sample.append(-(log_probs[row_i][idx_t] * p_t).sum())
                    ce_loss = torch.stack(per_sample).mean()
                    loss = float(getattr(args, "search_distill_coef", 0.5)) * ce_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_search_loss += float(ce_loss.item())
                    n_search_mb += 1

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
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "update": update,
                    "cfg": dataclasses.asdict(cfg),
                },
                ckpt_path,
            )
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
                turn_plan=getattr(args, "turn_plan_eval", False),
            )
            print(f"  -> [Replay saved] {replay_path}")

        # 每 N 次 update 写入一条结构化 JSONL 训练日志
        if log_path is not None and (update % args.log_every == 0 or update == args.updates):
            snapshot_samples = sum(r.is_snapshot for r in records)
            fresh_samples = len(records) - snapshot_samples
            log_entry = {
                "type": "update",
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "update": update,
                "updates_total": args.updates,
                "samples": N,
                "macro_samples": int(is_macro_all.sum()),
                "micro_samples": int((~is_macro_all).sum()),
                "snapshot_samples": int(snapshot_samples),
                "fresh_samples": int(fresh_samples),
                "gamma": args.gamma,
                "gae_lambda": args.gae_lambda,
                "sps": round(sps, 2),
                "loss": round(total_loss_sum / n_mb, 6),
                "pi_loss": round(total_pi_loss / n_mb, 6),
                "v_loss": round(total_v_loss / n_mb, 6),
                "entropy": round(total_ent / n_mb, 6),
                "macro_entropy": round(total_macro_ent / max(1, n_macro_samples), 6),
                "micro_entropy": round(total_micro_ent / max(1, n_micro_samples), 6),
                "macro_approx_kl": round(total_macro_kl / max(1, n_macro_samples), 6),
                "micro_approx_kl": round(total_micro_kl / max(1, n_micro_samples), 6),
                "macro_adv_mean": round(float(adv[is_macro_all].mean()), 6) if is_macro_all.any() else None,
                "micro_adv_mean": round(float(adv[~is_macro_all].mean()), 6) if (~is_macro_all).any() else None,
                "turn_v_loss": round(total_turn_v_loss / max(1, n_turn_v_mb), 6) if n_turn_v_mb else None,
                "turn_leaves": len(turn_leaf_samples),
                "search_distill_loss": round(total_search_loss / max(1, n_search_mb), 6) if n_search_mb else None,
                "search_samples": len(search_samples),
                "ret": round(float(np.mean(completed_ep_rets)), 6) if completed_ep_rets else None,
                "alpha": round(float(model.item_prior_alpha.item()), 6),
                "wins": ep_wins,
                "losses": ep_losses,
                "max_level": max_level_seen,
                "fresh_episode_completions": fresh_completed,
                "fresh_episode_wins": fresh_wins,
                "fresh_episode_losses": fresh_losses,
                "snapshot_episode_completions": snapshot_completed,
                "snapshot_episode_wins": snapshot_wins,
                "snapshot_episode_losses": snapshot_losses,
                "curriculum_levels": curriculum_levels,
                "curriculum_stats": {str(k): v for k, v in curriculum_stats.items()},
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
    p.add_argument("--gamma", type=float, default=0.995, help="奖励与GAE共用的逐决策折扣")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="宏微观GAE trace衰减系数")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--macro-ent-coef", type=float, default=0.03, help="战外选人/选装/配装步的独立熵系数")
    p.add_argument("--turn-value-coef", type=float, default=0.5, help="回合末状态价值头 MSE 损失权重（0 关闭）")
    p.add_argument(
        "--turn-script-coeffs",
        type=str,
        default="",
        help="turn_value 线性脚本先验系数：4个数 x,y,z,a（默认附带 hero_alive=0.15、护盾=0.02、毒=-0.02、留存魔力=1.5*y）；或9个原始特征权重 [hero_hp,hero_die,monster_hp,monster_die,hero_alive,monster_alive,shields,poison,mana/5]",
    )
    p.add_argument("--freeze-turn-script", action="store_true", help="冻结线性脚本先验权重，只训练深网残差")
    p.add_argument("--turn-plan-eval", action="store_true", help="评估/复盘 TARGETING 时使用确定性回合末模拟 + turn_value 选择动作")
    p.add_argument("--search-train-prob", type=float, default=0.05, help="训练采样时对 TARGETING 步开启回合末搜索蒸馏的概率（0 关闭）")
    p.add_argument("--search-start-update", type=int, default=0, help="从该 update 起开启训练期搜索蒸馏")
    p.add_argument("--search-top-k", type=int, default=4, help="每步搜索用 act_scorer 先验筛选的候选动作数")
    p.add_argument("--search-beam-width", type=int, default=2, help="多步回合内 beam 宽度")
    p.add_argument("--search-max-depth", type=int, default=8, help="多步搜索最大动作深度")
    p.add_argument("--search-temp", type=float, default=0.05, help="叶节点价值转教师分布的温度")
    p.add_argument("--search-distill-coef", type=float, default=0.5, help="搜索教师分布蒸馏损失权重")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--run-name", type=str, default="", help="训练批次名称（自动在 H:\\SND-Net-Data\\{checkpoints,replays,logs}\\<run-name> 下建子目录）")
    p.add_argument("--save-dir", type=str, default="", help="checkpoint 目录（留空则使用 H:\\SND-Net-Data\\checkpoints\\<run-name|default>）")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--replay-dir", type=str, default="", help="replay 目录（留空则使用 H:\\SND-Net-Data\\replays\\<run-name|default>）")
    p.add_argument("--replay-every", type=int, default=100, help="每 N 次 update 生成一次评估 replay（<=0 关闭）")
    p.add_argument("--log-dir", type=str, default="", help="结构化训练日志目录（留空则使用 H:\\SND-Net-Data\\logs）")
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
    p.add_argument("--eval-episodes", type=int, default=0, help="启动时用连续固定 seeds 做独立贪心评估；0 关闭")
    p.add_argument("--eval-seed", type=int, default=10000, help="独立评估首个 seed")
    p.add_argument("--snapshot-mix-prob", type=float, default=0.3, help="普通重置时从高危关卡快照池采样的概率（0 关闭）")
    p.add_argument("--snapshot-pool-size", type=int, default=256, help="高危战前快照池最大容量")
    p.add_argument("--snapshot-min-level", type=int, default=5, help="进入长期高危快照池的最低关卡")
    p.add_argument(
        "--curriculum-levels",
        type=str,
        default="",
        help="课程训练起始关列表(逗号分隔，必须为4n-1)，每局打完下一关Boss即结束；留空为完整新局",
    )
    p.add_argument(
        "--curriculum-full-prob",
        type=float,
        default=0.25,
        help="课程训练时混入完整新局（从第1关开始）的概率，防止前两关OOD（默认0.25）",
    )
    p.add_argument("--eval-level", type=int, default=0, help="评估时从该4n-1关开始；0 为完整新局")
    p.add_argument(
        "--eval-mode",
        type=str,
        default="greedy",
        choices=("greedy", "stochastic", "random", "all"),
        help="独立评估模式：greedy / stochastic / random(随机基线) / all(三者同测)",
    )
    p.add_argument(
        "--allow-partial-load",
        action="store_true",
        help="允许在权重键不完全匹配时以 strict=False 加载（默认 strict=True）",
    )
    args = p.parse_args()
    data_root = default_data_dir()
    batch = args.run_name.strip() or "default"
    if not args.save_dir:
        args.save_dir = str(data_root / "checkpoints" / batch)
    if not args.replay_dir:
        args.replay_dir = str(data_root / "replays" / batch)
    if not args.log_dir:
        args.log_dir = str(data_root / "logs" / batch) if args.run_name.strip() else str(data_root / "logs")
    if args.eval_episodes > 0:
        _set_global_seeds(args.seed)
        device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
        seeds = list(range(args.eval_seed, args.eval_seed + args.eval_episodes))
        model: SNDEntityTransformer | None = None
        if args.eval_mode != "random":
            probe = SNDGymEnv(difficulty=args.difficulty)
            try:
                meta = probe.meta
            finally:
                probe.close()
            if args.resume and args.resume.lower() not in ("auto", "latest"):
                cand = Path(args.resume)
                ckpt_path = find_latest_checkpoint(cand) if cand.is_dir() else cand
            else:
                ckpt_path = find_latest_checkpoint(args.save_dir)
            if ckpt_path is None or not ckpt_path.is_file():
                raise FileNotFoundError("--eval-episodes requires a checkpoint via --resume or --save-dir")
            model, _ckpt, _cfg = load_checkpoint_model(
                ckpt_path,
                device=device,
                preset=args.preset,
                meta=meta,
                allow_partial=args.allow_partial_load,
            )
        if args.eval_mode == "all":
            report = {
                m: evaluate_fixed_seeds(
                    model, device, args.difficulty, seeds, curriculum_start_level=args.eval_level,
                    mode=m, eval_rng_seed=args.seed, turn_plan=getattr(args, "turn_plan_eval", False)
                )
                for m in ("greedy", "stochastic", "random")
            }
        else:
            report = evaluate_fixed_seeds(
                model, device, args.difficulty, seeds, curriculum_start_level=args.eval_level,
                mode=args.eval_mode, eval_rng_seed=args.seed, turn_plan=getattr(args, "turn_plan_eval", False)
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    run_training(args)


if __name__ == "__main__":
    main()
