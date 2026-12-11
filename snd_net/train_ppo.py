"""Clean PPO + GAE trainer for SND-Net (supports CPU smoke-test and RTX 4060 GPU)."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from snd_net.env import SNDGymEnv
from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import EncodedObs, PHASE_TO_ID, collate_obs, encode_obs


# 单步轨迹缓存：保存送入 PPO 更新所需的观测、动作、旧对数概率、价值和奖励
@dataclass
class StepRecord:
    obs: EncodedObs
    is_rolling: bool
    action_idx: int           # for non-rolling
    roll_stop: int            # for rolling
    roll_lock: np.ndarray     # [max_H] bool/float for rolling
    log_prob: float
    value: float
    reward: float
    done: bool
    episode_id: int
    battle_id: int


# 广义优势估计 (GAE)：从后往前计算每一步的优势函数与目标回报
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

    # Non-rolling categorical pointer actions
    non_roll = ~is_rolling
    if non_roll.any():
        dist = Categorical(logits=out["act_logits"][non_roll])
        log_probs[non_roll] = dist.log_prob(action_idx[non_roll])
        entropies[non_roll] = dist.entropy()

    # Rolling multi-binary (stop bit + alive hero lock bits)
    if is_rolling.any():
        stop_dist = Bernoulli(logits=out["stop_logit"][is_rolling])
        lp_stop = stop_dist.log_prob(roll_stop[is_rolling].float())
        ent_stop = stop_dist.entropy()

        alive = batch["hero_alive_mask"][is_rolling]  # [Br, max_H]
        lock_dist = Bernoulli(logits=out["lock_logits"][is_rolling])
        # Only count lock decisions when not stopping and hero is alive
        not_stopping = (roll_stop[is_rolling] == 0).unsqueeze(-1)
        lock_mask = alive & not_stopping
        lp_lock = (lock_dist.log_prob(roll_lock[is_rolling].float()) * lock_mask).sum(dim=-1)
        ent_lock = (lock_dist.entropy() * lock_mask).sum(dim=-1)

        log_probs[is_rolling] = lp_stop + lp_lock
        entropies[is_rolling] = ent_stop + ent_lock

    return log_probs, entropies, out


# 主训练循环：初始化环境与模型 -> 采样轨迹 -> 计算 GAE -> PPO 反向传播更新
def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    env = SNDGymEnv(difficulty=args.difficulty)
    cfg = ModelConfig.cpu_test(env.meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(env.meta)
    model = SNDEntityTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"[SND-Net] Resumed from {args.resume}")

    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    print(
        f"[SND-Net] device={device} preset={args.preset} "
        f"params={sum(p.numel() for p in model.parameters()):,} "
        f"rollout_steps={args.rollout_steps} updates={args.updates}"
    )

    obs_raw = env.reset(seed=args.seed)
    ep_id = 0
    battle_id = 0
    ep_return = 0.0
    ep_wins = 0
    ep_losses = 0
    max_level_seen = 1

    ROLLING_ID = PHASE_TO_ID["ROLLING"]

    for update in range(1, args.updates + 1):
        t0 = time.time()
        records: list[StepRecord] = []
        model.eval()

        # 阶段一：用当前策略与无头环境交互采样 rollout_steps 步
        for _ in range(args.rollout_steps):
            enc = encode_obs(obs_raw)
            batch = collate_obs([enc], device)
            is_roll = (enc.phase_id == ROLLING_ID)

            with torch.no_grad():
                out = model(batch)
                val = float(out["value"][0].item())
                if is_roll:
                    stop_dist = Bernoulli(logits=out["stop_logit"][0])
                    stop_act = int(stop_dist.sample().item())
                    lock_dist = Bernoulli(logits=out["lock_logits"][0])
                    lock_sample = lock_dist.sample().cpu().numpy().astype(np.int64)
                    alive = enc.hero_alive_mask
                    lock_sample = lock_sample[: len(alive)] * alive.astype(np.int64)

                    lp = float(stop_dist.log_prob(torch.tensor(float(stop_act), device=device)).item())
                    if stop_act == 0:
                        alive_t = torch.from_numpy(alive).to(device)
                        ls_t = torch.from_numpy(lock_sample).float().to(device)
                        lp += float((lock_dist.log_prob(ls_t) * alive_t).sum().item())

                    next_raw, reward, done, info = env.step_rolling(lock_sample.tolist(), stop_act)
                    act_idx = 0
                else:
                    dist = Categorical(logits=out["act_logits"][0])
                    act_idx = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    stop_act = 0
                    lock_sample = np.zeros(len(enc.hero_alive_mask), dtype=np.int64)
                    next_raw, reward, done, info = env.step_action(act_idx)
                    # 方案2：若进入新战斗且存在多个候选配装，直接用价值头选出期望回报最高的那套
                    if not done and info.get("num_loadouts", 0) > 1:
                        cand_obs = env.get_loadout_obs()
                        if len(cand_obs) > 1:
                            cand_batch = collate_obs([encode_obs(o) for o in cand_obs], device)
                            cand_vals = model(cand_batch)["value"]
                            best_loadout = int(cand_vals.argmax().item())
                            next_raw = env.select_loadout(best_loadout)

            ep_return += reward
            max_level_seen = max(max_level_seen, int(info.get("level", obs_raw.get("level", 1))))
            records.append(
                StepRecord(
                    obs=enc,
                    is_rolling=is_roll,
                    action_idx=act_idx,
                    roll_stop=stop_act,
                    roll_lock=lock_sample,
                    log_prob=lp,
                    value=val,
                    reward=reward,
                    done=done,
                    episode_id=ep_id,
                    battle_id=battle_id,
                )
            )
            if info.get("battle_ended"):
                battle_id += 1
            if done:
                if info.get("victory"):
                    ep_wins += 1
                else:
                    ep_losses += 1
                ep_id += 1
                ep_return = 0.0
                obs_raw = env.reset(seed=args.seed + ep_id * 131)
            else:
                obs_raw = next_raw

        # Bootstrap last value
        with torch.no_grad():
            last_batch = collate_obs([encode_obs(obs_raw)], device)
            last_val = float(model(last_batch)["value"][0].item())

        rewards = np.array([r.reward for r in records], dtype=np.float32)
        values = np.array([r.value for r in records], dtype=np.float32)
        dones = np.array([r.done for r in records], dtype=bool)
        adv, returns = compute_gae(rewards, values, dones, last_val)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 阶段二：用 PPO-Clip + 价值均方误差 + 熵正则做多轮小批量梯度更新
        model.train()
        N = len(records)
        indices = np.arange(N)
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

                loss = pi_loss + 0.5 * v_loss + args.ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(ent.mean().item())
                n_mb += 1

        dt = time.time() - t0
        sps = N / max(1e-6, dt)
        print(
            f"[Update {update:3d}/{args.updates}] "
            f"sps={sps:6.1f} pi={total_pi_loss/n_mb:+.4f} v={total_v_loss/n_mb:.4f} "
            f"ent={total_ent/n_mb:.3f} alpha={model.item_prior_alpha.item():.3f} "
            f"wins={ep_wins} losses={ep_losses} max_lvl={max_level_seen}"
        )
        if args.save_dir and (update % args.save_every == 0 or update == args.updates):
            ckpt_path = Path(args.save_dir) / f"snd_net_u{update}.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update}, ckpt_path)

    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="SND-Net PPO Trainer")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="cpu_test")
    p.add_argument("--difficulty", type=int, default=2, help="2=普通, 4=不公")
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
    p.add_argument("--resume", type=str, default="")
    args = p.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
