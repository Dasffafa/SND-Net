"""随机跳过若干关卡、随机领取奖励并随机战斗若干回合，打印完整输入层信息。

输入层包含两部分：
1. Java HeadlessGymServer 返回的原始 obs JSON（模型输入前的源数据）
2. tokenizer.encode_obs() 生成的完整 EncodedObs（所有字段及数组值）
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snd_net.env import SNDGymEnv
from snd_net.tokenizer import encode_obs


BATTLE_PHASES = ("ROLLING", "TARGETING")
END_TURN_KIND = 2


def dump_input_layer(obs: dict[str, Any], title: str) -> None:
    enc = encode_obs(obs)
    print("\n" + "=" * 100)
    print(f"[完整输入层快照] {title}")
    print(f"phase={obs.get('phase')} level={obs.get('level')} turn={obs.get('turn')} "
          f"rerolls={obs.get('rerolls')} mana={obs.get('mana')}/{obs.get('max_mana')}")
    print("=" * 100)

    print("\n--- 1) RAW OBS JSON ---")
    print(json.dumps(obs, ensure_ascii=False, indent=2))

    print("\n--- 2) ENCODED OBS (tokenizer.encode_obs) ---")
    print(f"phase_id={enc.phase_id}")
    for field in dataclasses.fields(enc):
        value = getattr(enc, field.name)
        if isinstance(value, np.ndarray):
            text = np.array2string(
                value,
                separator=",",
                max_line_width=200,
                threshold=sys.maxsize,
                precision=6,
                floatmode="maxprec_equal",
                suppress_small=False,
            )
            print(f"\n{field.name}: shape={value.shape} dtype={value.dtype}")
            print(text)
        else:
            print(f"\n{field.name}: {value!r}")


def random_nonbattle_action(obs: dict[str, Any], rng: random.Random) -> tuple[int, str]:
    actions = obs.get("actions") or []
    if not actions:
        raise RuntimeError(f"非战斗阶段 {obs.get('phase')} 没有可选动作")
    idx = rng.randrange(len(actions))
    act = actions[idx]
    desc = f"kind={act.get('kind')} src={act.get('src_type')}:{act.get('src_idx')} " \
           f"tgt={act.get('tgt_type')}:{act.get('tgt_idx')}"
    if obs.get("phase") in ("LEVEL_END_HERO", "LEVEL_END_ITEM", "LEVEL_END_EVENT"):
        opts = obs.get("options") or []
        if 0 <= idx < len(opts):
            desc += f" option_type={opts[idx].get('type')} choosable={opts[idx].get('choosable_type')}"
    return idx, desc


def step_random_battle(
    env: SNDGymEnv,
    obs: dict[str, Any],
    rng: random.Random,
) -> tuple[dict[str, Any], float, bool, dict[str, Any], str, bool]:
    """执行一步随机战斗动作，返回 (obs, reward, done, info, desc, ended_turn)。"""
    phase = obs["phase"]
    if phase == "ROLLING":
        enc = encode_obs(obs)
        stop = 1 if rng.random() < 0.5 else 0
        lock = [
            (1 if rng.random() < 0.5 else 0) if (alive and can_r) else (1 if alive else 0)
            for alive, can_r in zip(enc.hero_alive_mask, enc.hero_reroll_mask)
        ]
        next_obs, reward, done, info = env.step_rolling(lock, stop)
        return next_obs, reward, done, info, f"ROLLING stop={stop} lock={lock}", False

    actions = obs.get("actions") or []
    if not actions:
        raise RuntimeError(f"Unexpected phase {phase} without actions")
    idx = rng.randrange(len(actions))
    act = actions[idx]
    next_obs, reward, done, info = env.step_action(idx)
    ended_turn = phase == "TARGETING" and int(act.get("kind", -1)) == END_TURN_KIND
    desc = f"TARGETING act={idx} kind={act.get('kind')} src={act.get('src_type')}:{act.get('src_idx')} " \
           f"tgt={act.get('tgt_type')}:{act.get('tgt_idx')}"
    return next_obs, reward, done, info, desc, ended_turn


def choose_start_level(env: SNDGymEnv, args: argparse.Namespace, rng: random.Random) -> int:
    if args.start_level > 0:
        if args.start_level % 4 != 3:
            raise ValueError("--start-level 必须是 4n-1（例如 3, 7, 11, 15, 19）")
        return args.start_level

    rules = env.get_game_rules()
    total_length = int(rules.get("total_length", 20))
    candidates = [lvl for lvl in range(3, total_length + 1, 4) if lvl < total_length]
    if not candidates:
        return 0
    return rng.choice(candidates)


def main() -> None:
    p = argparse.ArgumentParser(description="随机跳过关卡/领取奖励/战斗并打印完整输入层")
    p.add_argument("--seed", type=int, default=None, help="随机种子；留空则随机生成并打印")
    p.add_argument("--difficulty", type=int, default=2, help="难度索引（2=普通，4=不公）")
    p.add_argument("--start-level", type=int, default=0,
                   help="从指定课程起始关开始（必须是 4n-1，如 3/7/11/15/19）；0 表示随机选一个跳关起点")
    p.add_argument("--battle-turns", type=int, default=3, help="随机进行的战斗回合数（按结束回合动作计数）")
    p.add_argument("--max-steps", type=int, default=600, help="总步数上限，防止随机策略陷入长期循环")
    p.add_argument("--dump-every-step", action="store_true",
                   help="每一步动作前都打印完整输入层；默认只在最终状态打印一次")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 2**31 - 1)
    rng = random.Random(seed)
    print(f"[inspect-input-layer] seed={seed} difficulty={args.difficulty}")

    env = SNDGymEnv(difficulty=args.difficulty)
    try:
        start_level = choose_start_level(env, args, rng)
        print(f"[inspect-input-layer] curriculum start_level={start_level} "
              f"({'显式指定' if args.start_level > 0 else '随机跳关'})")

        obs = env.reset(seed=seed, curriculum_start_level=start_level)
        steps = 0
        turns_done = 0

        # 1) 随机领取战后/战前奖励（以及配装、选队伍等非战斗阶段），直到进入战斗
        while not obs.get("done", False) and obs["phase"] not in BATTLE_PHASES and steps < args.max_steps:
            if args.dump_every_step:
                dump_input_layer(obs, f"step {steps} before non-battle action")
            idx, desc = random_nonbattle_action(obs, rng)
            print(f"[step {steps:3d}] phase={obs['phase']:<16s} level={obs.get('level')} "
                  f"turn={obs.get('turn')} -> act={idx} ({desc})")
            obs, reward, done, info = env.step_action(idx)
            print(f"           reward={reward:+.4f} done={done} next_phase={obs.get('phase')} "
                  f"next_level={obs.get('level')}")
            steps += 1

        if obs.get("done", False):
            print("[inspect-input-layer] 在进入战斗前对局结束")
        else:
            print(f"[inspect-input-layer] 进入战斗 level={obs.get('level')} phase={obs['phase']}")

        # 2) 随机战斗若干回合；若战斗提前结束并进入奖励阶段，则随机领取奖励后继续
        while not obs.get("done", False) and turns_done < args.battle_turns and steps < args.max_steps:
            if args.dump_every_step:
                dump_input_layer(obs, f"step {steps} before {obs['phase']} action")
            if obs["phase"] in BATTLE_PHASES:
                next_obs, reward, done, info, desc, ended_turn = step_random_battle(env, obs, rng)
                if ended_turn:
                    turns_done += 1
                print(f"[step {steps:3d}] phase={obs['phase']:<16s} level={obs.get('level')} "
                      f"turn={obs.get('turn')} -> {desc} (已结束回合 {turns_done}/{args.battle_turns})")
                obs = next_obs
            else:
                idx, desc = random_nonbattle_action(obs, rng)
                print(f"[step {steps:3d}] phase={obs['phase']:<16s} level={obs.get('level')} "
                      f"turn={obs.get('turn')} -> 战后/非战斗 act={idx} ({desc})")
                obs, reward, done, info = env.step_action(idx)
            print(f"           reward={reward:+.4f} done={done} next_phase={obs.get('phase')} "
                  f"next_level={obs.get('level')} next_turn={obs.get('turn')}")
            steps += 1

        if turns_done < args.battle_turns and not obs.get("done", False):
            print(f"[inspect-input-layer] 达到 max_steps={args.max_steps}，仅完成 {turns_done}/{args.battle_turns} 回合")

        # 3) 打印最终完整输入层信息
        dump_input_layer(
            obs,
            f"final state (seed={seed}, start_level={start_level}, turns_done={turns_done}, steps={steps})",
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
