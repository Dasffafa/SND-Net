"""Route A: Live AI Play Mode inside the real graphical Slice & Dice window."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from snd_net.env import _default_java_bin
from snd_net.eval_replay import describe_action_from_obs
from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import PHASE_TO_ID, collate_obs, encode_obs


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SND_DIR = Path(os.environ.get("SND_GAME_DIR", "/home/thecatist/thecatist/snd"))


def rpc(proc: subprocess.Popen[str], payload: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise EOFError("LivePlayLauncher exited unexpectedly")
    return json.loads(line)


def run_live(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    snd_net_dir = DEFAULT_ROOT
    snd_game_dir = Path(args.snd_dir or DEFAULT_SND_DIR)
    if not snd_game_dir.exists():
        local_snd = DEFAULT_ROOT / "snd"
        if local_snd.exists():
            snd_game_dir = local_snd
    classpath = f"{snd_net_dir / 'build'}{os.pathsep}{snd_game_dir}"

    child_env = os.environ.copy()
    child_env["SND_GAME_DIR"] = str(snd_game_dir)
    proc = subprocess.Popen(
        [_default_java_bin(), "-cp", classpath, "LivePlayLauncher", str(args.delay)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        cwd=str(snd_net_dir),
        env=child_env,
    )

    try:
        hello = rpc(proc, {"cmd": "hello"})
        eff_names: list[str] = list(hello.get("eff_names", []))
        meta = {
            "num_eff_types": int(hello["num_eff_types"]),
            "num_keywords": int(hello["num_keywords"]),
            "num_hero_cols": int(hello["num_hero_cols"]),
            "num_ent_sizes": int(hello["num_ent_sizes"]),
            "num_cond_reqs": int(hello.get("num_cond_reqs", 64)),
            "num_bonus_types": int(hello.get("num_bonus_types", 32)),
            "num_allow_types": int(hello.get("num_allow_types", 32)),
            "kw_specs": hello.get("kw_specs", []),
        }

        cfg = ModelConfig.cpu_test(meta) if args.preset == "cpu_test" else ModelConfig.rtx4060(meta)
        model = SNDEntityTransformer(cfg).to(device)
        if not Path(args.ckpt).exists():
            raise FileNotFoundError(
                f"checkpoint not found: {args.ckpt}; pass the actual path via --ckpt"
            )
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"[LivePlay] Loaded checkpoint: {args.ckpt} (update={ckpt.get('update', '?')})")
        model.eval()

        ROLLING_ID = PHASE_TO_ID["ROLLING"]
        obs = rpc(proc, {"cmd": "start_run", "difficulty": args.difficulty})

        while not obs.get("done", False):
            enc = encode_obs(obs)
            batch = collate_obs([enc], device)
            with torch.no_grad():
                out = model(batch)
                val = float(out["value"][0].item())
                pwin = float(torch.sigmoid(out["pwin_logit"][0]).item())

            if enc.phase_id == ROLLING_ID:
                stop_prob = float(torch.sigmoid(out["stop_logit"][0]).item())
                lock_probs = torch.sigmoid(out["lock_logits"][0][: len(enc.hero_alive_mask)]).cpu().numpy()
                stop_act = 1 if stop_prob >= 0.5 else 0
                lock_mask = [
                    (1 if p >= 0.5 else 0) if (alive and can_r) else (1 if alive else 0)
                    for p, alive, can_r in zip(lock_probs, enc.hero_alive_mask, enc.hero_reroll_mask)
                ]
                text = "确认当前骰面" if stop_act else f"重掷骰子 lock={lock_mask}"
                print(f"[Live] Lv{obs['level']} T{obs['turn']} ROLLING | V={val:+.3f} P_win={pwin*100:.1f}% | {text}")
                obs = rpc(
                    proc,
                    {"cmd": "act", "kind": "ROLL", "lock": lock_mask, "stop": stop_act, "val": val, "pwin": pwin, "text": text},
                )
            else:
                probs = F.softmax(out["act_logits"][0], dim=-1).cpu().numpy()
                act_idx = int(probs.argmax())
                text = describe_action_from_obs(obs, {}, eff_names, act_idx)
                print(f"[Live] Lv{obs['level']} T{obs['turn']} {obs['phase']} | V={val:+.3f} P_win={pwin*100:.1f}% | {text}")
                obs = rpc(
                    proc,
                    {"cmd": "act", "kind": "ACTION", "act_idx": act_idx, "val": val, "pwin": pwin, "text": text},
                )

        print(f"[LivePlay] Run ended! Level={obs.get('level')} Victory={obs.get('victory')}")
    finally:
        try:
            rpc(proc, {"cmd": "quit"})
        except Exception:
            pass
        proc.terminate()


def main() -> None:
    p = argparse.ArgumentParser(description="SND-Net Live AI Play inside Real Game Window")
    p.add_argument("--ckpt", type=str, default="checkpoints/snd_net_u100.pt")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="rtx4060")
    p.add_argument("--difficulty", type=int, default=2, help="2=普通, 4=不公")
    p.add_argument("--delay", type=int, default=700, help="每步操作节奏(毫秒)")
    p.add_argument("--snd-dir", type=str, default="")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    run_live(args)


if __name__ == "__main__":
    main()
