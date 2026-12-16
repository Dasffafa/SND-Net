"""Real-game Live Advisor & Input/Output Inspector for SND-Net.

Launches the real graphical Slice & Dice desktop window (player plays freely)
and listens to every state transition in real time, printing:
  1. Raw input-layer representation vs real game text (to spot missing/distorted inputs),
  2. Raw model output-layer tensors (value, pwin_logit, levels_left, non_perma_death,
     stop_logit, lock_logits, raw act_logits, prior residual),
  3. Full probability ranking over every legal action/option,
  4. Full raw JSONL dump saved to logs/live_advisor_<timestamp>.jsonl.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from snd_net.env import _default_java_bin
from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import PHASE_TO_ID, collate_obs, encode_obs


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_STR = r"H:\SND-Net-Data" if os.name == "nt" else "/home/thecatist/SND-Net-Data"
DEFAULT_DATA_ROOT = Path(os.environ.get("SND_DATA_DIR", _DEFAULT_DATA_STR))
SIDE_POS_NAMES = ("顶面", "下面", "左面", "右面", "中面", "最右面")
ACT_KIND_NAMES = {
    0: "USE_DIE",
    1: "CAST_AB",
    2: "END_TURN",
    3: "CHOOSE_OPT",
    4: "PARTY",
    5: "EQUIP",
    6: "NEXT_HERO",
}


def find_default_ckpt() -> str:
    candidates: list[str] = []
    ckpt_root = DEFAULT_DATA_ROOT / "checkpoints"
    if ckpt_root.is_dir():
        candidates.extend(str(p) for p in ckpt_root.rglob("snd_net_u*.pt"))
    for pat in (
        str(DEFAULT_ROOT / "checkpoints" / "snd_net_u*.pt"),
    ):
        candidates.extend(glob.glob(pat))
    if not candidates:
        return ""
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def load_model_compat(
    ckpt_path: str,
    meta: dict[str, Any],
    preset: str,
    device: torch.device,
) -> tuple[SNDEntityTransformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = dict(ckpt["model"] if "model" in ckpt else ckpt["model_state"])
    raw_cfg = ckpt.get("cfg") if isinstance(ckpt.get("cfg"), dict) else (ckpt.get("config") if isinstance(ckpt.get("config"), dict) else None)
    if raw_cfg:
        valid_fields = {f.name for f in ModelConfig.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        if "kw_specs" in filtered and isinstance(filtered["kw_specs"], list):
            filtered["kw_specs"] = tuple(tuple(int(x) for x in r) for r in filtered["kw_specs"])
        cfg = ModelConfig(**filtered)
    else:
        cfg = ModelConfig.cpu_test(meta) if preset == "cpu_test" else ModelConfig.rtx4060(meta)
        if "global_proj.weight" in sd:
            cfg.d_model = int(sd["global_proj.weight"].shape[0])
            cfg.n_heads = next((heads for heads in (6, 4, 8, 2, 1) if cfg.d_model % heads == 0), 1)
            cfg.d_ff = int(sd.get("blocks.0.ff.0.weight", torch.empty(768, cfg.d_model)).shape[0])
            cfg.n_layers = sum(1 for key in sd if key.startswith("blocks.") and key.endswith(".norm1.weight"))
            cfg.num_eff_types = int(sd.get("eff_enc.eff_emb.weight", torch.empty(cfg.num_eff_types, 0)).shape[0])
            kw_w = sd.get("eff_enc.kw_res_emb.weight", sd.get("eff_enc.kw_emb.weight", torch.empty(cfg.num_keywords, 0)))
            cfg.num_keywords = int(kw_w.shape[0])
            cfg.num_hero_cols = int(sd.get("col_emb.weight", torch.empty(cfg.num_hero_cols, 0)).shape[0])
            cfg.num_ent_sizes = int(sd.get("size_emb.weight", torch.empty(cfg.num_ent_sizes, 0)).shape[0])

    model = SNDEntityTransformer(cfg).to(device)

    # 兼容早期 13 维 global_proj 权重 -> 14 维
    gp_key = "global_proj.weight"
    if gp_key in sd and sd[gp_key].shape != model.global_proj.weight.shape:
        old_w = sd[gp_key]
        new_w = torch.zeros_like(model.global_proj.weight)
        rows = min(old_w.shape[0], new_w.shape[0])
        cols = min(old_w.shape[1], new_w.shape[1])
        new_w[:rows, :cols] = old_w[:rows, :cols]
        sd[gp_key] = new_w

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[LiveAdvisor] load_state_dict(strict=False): missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()
    return model, ckpt


TGT_TYPE_NAMES = ("Single", "Self", "Top", "Bot", "Mid", "TopAndBot", "Group", "ALL", "SpellSrc", "Untgt")


def fmt_eff_raw(eff: dict[str, Any] | None, eff_names: list[str], kw_names: list[str]) -> str:
    if not eff:
        return "null"
    t = int(eff.get("t", 0))
    v = int(eff.get("v", 0))
    fr = int(eff.get("fr", 0))
    tgt = int(eff.get("tgt", 0))
    kws = eff.get("kw") or []
    t_name = eff_names[t] if 0 <= t < len(eff_names) else f"T#{t}"
    tgt_name = TGT_TYPE_NAMES[tgt] if 0 <= tgt < len(TGT_TYPE_NAMES) else f"TGT#{tgt}"
    kw_str = ",".join(kw_names[k] if 0 <= k < len(kw_names) else f"KW#{k}" for k in kws)
    orig_txt = ""
    ot = int(eff.get("orig_t", -1))
    if ot >= 0:
        ov = int(eff.get("orig_v", 0))
        ot_name = eff_names[ot] if 0 <= ot < len(eff_names) else f"T#{ot}"
        orig_txt = f", orig={ot_name}({ov})"
    return f"{t_name}(t={t}, v={v}, fr={fr}, tgt={tgt_name}, kw=[{kw_str}]{orig_txt})"




def send_hud(proc: subprocess.Popen[str], status: str, detail: str, guide: dict[str, Any]) -> None:
    if proc.stdin is None or proc.poll() is not None:
        return
    try:
        msg = json.dumps({"cmd": "hud", "status": status, "detail": detail, "guide": guide}, ensure_ascii=False, separators=(",", ":"))
        proc.stdin.write(msg + "\n")
        proc.stdin.flush()
    except Exception:
        pass


def send_act(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    if proc.stdin is None or proc.poll() is not None:
        return
    try:
        msg = json.dumps({"cmd": "act", **payload}, ensure_ascii=False, separators=(",", ":"))
        proc.stdin.write(msg + "\n")
        proc.stdin.flush()
    except Exception:
        pass


class ExternalHudWindow:
    """独立外置 Tk 辅助窗口，避免遮挡原版游戏 UI。"""

    def __init__(self, ckpt_name: str, initial_auto: bool, on_toggle_auto: Any) -> None:
        self.q: queue.Queue[tuple[str, str, list[str]]] = queue.Queue()
        self.auto_enabled = bool(initial_auto)
        self.on_toggle_auto = on_toggle_auto
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            args=(ckpt_name,),
            name="SND-ExternalHud",
            daemon=True,
        )
        self._thread.start()

    def update(self, status: str, detail: str, lines: list[str]) -> None:
        if not self._closed:
            self.q.put((status, detail, lines))

    def _run(self, ckpt_name: str) -> None:
        try:
            import tkinter as tk
        except Exception:
            return
        root = tk.Tk()
        root.title(f"SND-Net 实时建议 ({ckpt_name})")
        root.geometry("560x420+20+20")
        root.configure(bg="#11161f")
        root.attributes("-topmost", False)

        top_frame = tk.Frame(root, bg="#18202c", padx=8, pady=6)
        top_frame.pack(fill="x")

        status_var = tk.StringVar(value="等待进入游戏界面...")
        detail_var = tk.StringVar(value="游戏内按 F8 可开关连线引导，按 F9 或点右侧按钮切换 AI 接管")
        auto_var = tk.StringVar(value=f"AI接管: {'ON' if self.auto_enabled else 'OFF'}")

        def toggle_auto() -> None:
            self.auto_enabled = not self.auto_enabled
            auto_var.set(f"AI接管: {'ON' if self.auto_enabled else 'OFF'}")
            btn.configure(bg="#1f7a3e" if self.auto_enabled else "#394457")
            self.on_toggle_auto(self.auto_enabled)

        btn = tk.Button(
            top_frame,
            textvariable=auto_var,
            command=toggle_auto,
            bg="#1f7a3e" if self.auto_enabled else "#394457",
            fg="#ffffff",
            relief="flat",
            padx=10,
            pady=4,
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        btn.pack(side="right", padx=(8, 0))

        lbl_status = tk.Label(
            top_frame,
            textvariable=status_var,
            bg="#18202c",
            fg="#ffd166",
            anchor="w",
            justify="left",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        lbl_status.pack(fill="x")

        lbl_detail = tk.Label(
            root,
            textvariable=detail_var,
            bg="#11161f",
            fg="#e6edf3",
            anchor="w",
            justify="left",
            wraplength=540,
            padx=8,
            pady=4,
            font=("Microsoft YaHei UI", 9),
        )
        lbl_detail.pack(fill="x")

        text_box = tk.Text(
            root,
            bg="#0d1117",
            fg="#c9d1d9",
            insertbackground="#ffffff",
            relief="flat",
            padx=8,
            pady=6,
            font=("Consolas", 10),
        )
        text_box.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        text_box.configure(state="disabled")

        def poll_queue() -> None:
            latest = None
            while True:
                try:
                    latest = self.q.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                st, dt, lines = latest
                status_var.set(st)
                detail_var.set(dt)
                text_box.configure(state="normal")
                text_box.delete("1.0", "end")
                text_box.insert("1.0", "\n".join(lines))
                text_box.configure(state="disabled")
            if not self._closed:
                root.after(80, poll_queue)

        def on_close() -> None:
            self._closed = True
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", on_close)
        root.after(80, poll_queue)
        root.mainloop()


def run_advisor(args: argparse.Namespace) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ckpt_path = args.ckpt
    if args.curriculum_update is not None:
        curriculum_dir = Path(args.curriculum_dir)
        ckpt_path = str(curriculum_dir / f"snd_net_u{args.curriculum_update}.pt")
    ckpt_path = ckpt_path or find_default_ckpt()
    if not ckpt_path or not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"未找到可用模型权重：{ckpt_path!r}。请通过 --ckpt 指定 .pt 路径。"
        )

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    snd_net_dir = DEFAULT_ROOT
    snd_game_dir = Path(args.snd_dir) if args.snd_dir else Path(os.environ.get("SND_GAME_DIR", str(DEFAULT_ROOT / "snd")))
    if not snd_game_dir.exists():
        snd_game_dir = DEFAULT_ROOT / "snd"
    classpath = f"{snd_net_dir / 'build'}{os.pathsep}{snd_game_dir}"

    log_path: Path | None = None
    log_fp = None
    if args.save_log:
        log_dir = DEFAULT_DATA_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"live_advisor_{ts}.jsonl"
        log_fp = open(log_path, "a", encoding="utf-8")

    child_env = os.environ.copy()
    child_env["SND_GAME_DIR"] = str(snd_game_dir)
    child_env["SND_HUD_TTF"] = os.environ.get("SND_HUD_TTF", "")
    native_dir = snd_net_dir / "build" / "native"
    java_args = [_default_java_bin()]
    if native_dir.is_dir():
        java_args.append(f"-Djava.library.path={native_dir}")
    native_jar = os.environ.get("GDX_FREETYPE_NATIVE_JAR", "")
    if native_jar:
        if not Path(native_jar).is_file():
            raise FileNotFoundError(f"libGDX FreeType native package not found: {native_jar}")
        classpath = f"{classpath}{os.pathsep}{native_jar}"
    java_args.extend(["-cp", classpath, "LiveAdvisorLauncher"])

    print(f"[LiveAdvisor] 启动真实游戏窗口 (classpath={classpath})")
    print(f"[LiveAdvisor] 加载模型: {ckpt_path} (device={device})")
    if args.auto:
        print("[LiveAdvisor] AI 自动接管已开启 (游戏内按 F9 可随时切换 ON/OFF)")
    else:
        print("[LiveAdvisor] 提示: 游戏内按 F9 可随时开启/关闭 AI 自动接管")
    if log_path:
        print(f"[LiveAdvisor] 原始事件与输出日志 -> {log_path}")

    proc = subprocess.Popen(
        java_args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cwd=str(snd_net_dir),
        env=child_env,
    )

    try:
        assert proc.stdout is not None
        hello_line = proc.stdout.readline()
        if not hello_line:
            raise EOFError("LiveAdvisorLauncher 在握手前退出，请确认已编译 build/LiveAdvisorLauncher.class")
        hello = json.loads(hello_line)
        if hello.get("event") != "hello" or not hello.get("ok"):
            raise RuntimeError(f"握手失败: {hello}")
        if args.auto and proc.stdin is not None:
            proc.stdin.write('{"cmd":"set_auto","enabled":1}\n')
            proc.stdin.flush()

        def _toggle_auto_from_gui(enabled: bool) -> None:
            try:
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(json.dumps({"cmd": "set_auto", "enabled": 1 if enabled else 0}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass

        ext_hud: ExternalHudWindow | None = None
        if not args.no_window:
            ext_hud = ExternalHudWindow(Path(ckpt_path).name, args.auto, _toggle_auto_from_gui)

        eff_names: list[str] = list(hello.get("eff_names", []))
        kw_names: list[str] = list(hello.get("kw_names", []))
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

        model, ckpt = load_model_compat(ckpt_path, meta, args.preset, device)
        upd = ckpt.get("update", "?")
        alpha_val = float(model.item_prior_alpha.item())
        print(f"[LiveAdvisor] 模型就绪: update={upd}, item_prior_alpha={alpha_val:.4f}")
        print("[LiveAdvisor] 请在游戏窗口中正常游玩（按 F8 可隐藏/显示窗口顶部 AI 栏，关闭游戏窗口自动退出）。\n")

        ROLLING_ID = PHASE_TO_ID["ROLLING"]
        event_seq = 0

        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") != "state":
                continue

            obs: dict[str, Any] = msg["obs"]
            labels: dict[str, Any] = msg.get("labels", {})
            event_seq += 1

            enc = encode_obs(obs)
            batch = collate_obs([enc], device)

            with torch.no_grad():
                out = model(batch)
                val = float(out["value"][0].item())
                pwin_logit = float(out["pwin_logit"][0].item())
                pwin = float(torch.sigmoid(out["pwin_logit"][0]).item())
                levels_left_raw = float(out["levels_left"][0].item())
                npd = float(out["non_perma_death"][0].item())

                stop_logit = float(out["stop_logit"][0].item())
                stop_prob = float(torch.sigmoid(out["stop_logit"][0]).item())
                n_h = len(enc.hero_alive_mask)
                lock_logits = out["lock_logits"][0, :n_h].cpu().tolist()
                lock_probs = torch.sigmoid(out["lock_logits"][0, :n_h]).cpu().tolist()

                n_act = len(obs.get("actions", []))
                act_logits_total = out["act_logits"][0, :n_act].cpu().tolist() if n_act > 0 else []
                act_priors = batch["act_prior"][0, :n_act].cpu().tolist() if n_act > 0 else []
                act_logits_raw = [tot - alpha_val * pr for tot, pr in zip(act_logits_total, act_priors)]
                act_probs = (
                    F.softmax(out["act_logits"][0, :n_act], dim=-1).cpu().tolist()
                    if n_act > 0
                    else []
                )

            phase = obs["phase"]
            lvl = obs["level"]
            tot_lvl = obs["total_levels"]
            turn = obs["turn"]
            mana = obs["mana"]
            max_mana = obs["max_mana"]
            rerolls = obs["rerolls"]
            p_cls = labels.get("phase_class", "")

            print("=" * 100)
            print(
                f"[Event #{event_seq:03d}] Lv {lvl}/{tot_lvl} (boss={obs['is_boss']}) | Turn {turn} | "
                f"Phase={phase} ({p_cls}) | Mana={mana}/{max_mana} | Rerolls={rerolls} | "
                f"EndTurnDead={obs.get('num_future_dead', 0)}(wipe={obs.get('future_wipe', 0)}) | Done={obs['done']}"
            )
            mod_names = labels.get("mod_names") or []
            if mod_names:
                print(f"  [词缀 Modifiers] 真实={mod_names} | 输入层AST原语={obs.get('modifiers', [])}")

            # 1. 输入层对照（真实游戏 vs 模型实际看到的输入）
            hero_names = labels.get("hero_names") or []
            hero_up_descs = labels.get("hero_up_descs") or []
            hero_items = labels.get("hero_items") or []
            if obs.get("heroes"):
                print("  --- [输入层·英雄 Heroes] (游戏真实状态 vs 输入层编码) ---")
                for i, h in enumerate(obs["heroes"]):
                    hn = hero_names[i] if i < len(hero_names) else f"Hero#{i}"
                    up_i = int(h.get("up_idx", 0))
                    pos_name = SIDE_POS_NAMES[up_i] if 0 <= up_i < 6 else str(up_i)
                    sides = h.get("sides") or []
                    up_eff = sides[up_i] if 0 <= up_i < len(sides) else None
                    real_desc = hero_up_descs[i] if i < len(hero_up_descs) else ""
                    eq_txt = f" 装备=[{hero_items[i]}]" if (i < len(hero_items) and hero_items[i]) else ""
                    dead_tag = " [阵亡]" if h["dead"] else (" [已用]" if h["used"] else "")
                    lock_tag = " [已锁]" if h["locked"] else ""
                    fdead_tag = " [回合末必死!]" if h["future_dead"] else ""
                    print(
                        f"    H{i} {hn}{dead_tag}{lock_tag}{eq_txt} | "
                        f"HP={h['hp']}/{h['max_hp']} 盾={h['shields']} 毒={h['poison']}(+{h.get('in_poison', 0)}) "
                        f"受击={h['incoming']} 未来HP={h['future_hp']}{fdead_tag} "
                        f"自伤={h.get('self_dmg', 0)}(致死={h.get('self_lethal', 0)}) "
                        f"regen={h.get('regen', 0)} traits={len(h.get('traits', []))}"
                    )
                    print(
                        f"       朝上面({pos_name}): 游戏真实=\"{real_desc}\"  <==>  输入层={fmt_eff_raw(up_eff, eff_names, kw_names)}"
                    )

            mon_names = labels.get("monster_names") or []
            mon_intents = labels.get("monster_intents") or []
            if obs.get("monsters"):
                print("  --- [输入层·怪物 Monsters] (游戏真实意图 vs 输入层编码) ---")
                for i, m in enumerate(obs["monsters"]):
                    if m["dead"]:
                        continue
                    mn = mon_names[i] if i < len(mon_names) else f"Mon#{i}"
                    tgts = m.get("tgt_heroes")
                    if tgts is None:
                        th = int(m.get("tgt_hero", -1))
                        tgts = [th] if th >= 0 else []
                    th_str = ",".join(f"H{t}({hero_names[t]})" if 0 <= t < len(hero_names) else f"H{t}" for t in tgts) or "无"
                    real_int = mon_intents[i] if i < len(mon_intents) else ""
                    imm = ""
                    if m["imm_phys"]:
                        imm += " 物理免疫"
                    if m["imm_spell"]:
                        imm += " 法术免疫"
                    sum_txt = f" 召唤={m.get('summon_cnt', 0)}x({m.get('summon_hp', 0)}HP)" if m.get("summon_cnt", 0) > 0 else ""
                    print(
                        f"    M{i} {mn} | HP={m['hp']}/{m['max_hp']} 盾={m['shields']} 毒={m['poison']} "
                        f"总伤={m.get('total_dmg', 0)} 致死威胁={m.get('threatens_lethal', 0)} 目标=[{th_str}]{imm}{sum_txt}"
                    )
                    print(
                        f"       意图: 游戏真实=\"{real_int}\"  <==>  输入层={fmt_eff_raw(m.get('up_eff'), eff_names, kw_names)}"
                    )

            ab_names = labels.get("ability_names") or []
            ab_descs = labels.get("ability_descs") or []
            if obs.get("abilities"):
                print("  --- [输入层·法术/战术 Abilities] (游戏真实描述 vs 输入层编码) ---")
                for i, a in enumerate(obs["abilities"]):
                    an = ab_names[i] if i < len(ab_names) else f"Ab#{i}"
                    ad = ab_descs[i] if i < len(ab_descs) else ""
                    print(
                        f"    A{i} {an} (cost={a['cost']}, can_cast={a['can_cast']}, tactic={a['is_tactic']}, cost_h={a.get('cost_heroes', [])})"
                    )
                    ext_parts = []
                    if a.get("or_f"):
                        ext_parts.append("or_f=" + fmt_eff_raw(a["or_f"], eff_names, kw_names))
                    if a.get("or_t"):
                        ext_parts.append("or_t=" + fmt_eff_raw(a["or_t"], eff_names, kw_names))
                    if a.get("bonus"):
                        ext_parts.append("bonus=" + fmt_eff_raw(a["bonus"], eff_names, kw_names))
                    ext_txt = (" | " + " ; ".join(ext_parts)) if ext_parts else ""
                    print(
                        f"       游戏真实=\"{ad}\"  <==>  输入层={fmt_eff_raw(a.get('eff'), eff_names, kw_names)}{ext_txt}"
                    )

            opt_names = labels.get("option_names") or []
            opt_descs = labels.get("option_descs") or []
            if obs.get("options"):
                print("  --- [输入层·战后选项 Options] (游戏真实描述 vs 输入层编码) ---")
                for i, o in enumerate(obs["options"]):
                    on = opt_names[i] if i < len(opt_names) else f"Opt#{i}"
                    od = opt_descs[i] if i < len(opt_descs) else ""
                    print(
                        f"    O{i} {on} | 游戏真实=\"{od}\""
                    )
                    print(
                        f"       输入层: type={o['type']} tier={o['tier']} col={o['col']} ctype={o.get('choosable_type')} "
                        f"mod_tier={o.get('mod_tier')} potion={o.get('is_potion')} max_hp={o.get('max_hp')} "
                        f"sub_counts={o.get('sub_counts')} traits={len(o.get('traits') or [])} "
                        f"kw={[kw_names[k] if 0 <= k < len(kw_names) else k for k in (o.get('kw') or [])]} "
                        f"mods={len(o.get('mods') or [])} prior={o.get('prior', 0.0):.3f}"
                    )

            # 2. 模型输出层原始信息
            print("  --- [输出层·原始预测 Raw Heads] ---")
            print(
                f"    value={val:+.4f} | pwin_logit={pwin_logit:+.4f} (P_win={pwin*100:.2f}%) | "
                f"levels_left_raw={levels_left_raw:+.4f} (~{levels_left_raw*20:.1f}关) | "
                f"non_perma_death={npd*100:.1f}% | prior_alpha={alpha_val:.4f}"
            )

            hud_status = f"Lv{lvl} T{turn} {phase} | V={val:+.3f} P_win={pwin*100:.1f}% 预测余{levels_left_raw*20:.1f}关"
            hud_detail = ""
            hud_guide: dict[str, Any] = {"phase": phase, "locks": [], "stop": 0, "target": None, "options": []}

            if enc.phase_id == ROLLING_ID:
                rec_stop = "停骰(确认)" if stop_prob >= 0.5 else "继续重掷"
                print(
                    f"  --- [输出层·ROLLING 掷骰头] stop_logit={stop_logit:+.4f} => P(停骰)={stop_prob*100:.2f}% -> 建议: {rec_stop} ---"
                )
                lock_parts = []
                for i in range(n_h):
                    hn = hero_names[i] if i < len(hero_names) else f"H{i}"
                    alive = bool(enc.hero_alive_mask[i])
                    if not alive:
                        print(f"    H{i} {hn}: [已阵亡，不参与锁骰]")
                        continue
                    lp = lock_probs[i]
                    ll = lock_logits[i]
                    rec = "锁" if lp >= 0.5 else "重掷"
                    cur_locked = bool(obs["heroes"][i]["locked"])
                    print(
                        f"    H{i} {hn:<6} | lock_logit={ll:+7.4f} | P(锁)={lp*100:5.1f}% | 建议={rec:<2} | 当前={'已锁' if cur_locked else '未锁'}"
                    )
                    lock_parts.append(f"{hn}:{rec}({lp*100:.0f}%)")
                hud_detail = f"建议:{rec_stop} (P停={stop_prob*100:.0f}%) | " + " ".join(lock_parts)
                hud_guide["stop"] = int(stop_prob >= 0.5)
                hud_guide["locks"] = [int(lock_probs[i] >= 0.5) if i < n_h and bool(enc.hero_alive_mask[i]) else -1 for i in range(len(obs.get("heroes", [])))]
                hud_guide["lock_probs"] = [float(lock_probs[i]) if i < n_h else 0.0 for i in range(len(obs.get("heroes", [])))]
            else:
                print(f"  --- [输出层·动作/选项概率全表] (共 {n_act} 个合法动作) ---")
                act_descs = labels.get("action_descs") or []
                rows = []
                for idx in range(n_act):
                    act = obs["actions"][idx]
                    desc = act_descs[idx] if idx < len(act_descs) else str(act)
                    rows.append((
                        act_probs[idx],
                        idx,
                        act_logits_raw[idx],
                        act_priors[idx],
                        act_logits_total[idx],
                        act,
                        desc,
                    ))
                rows.sort(key=lambda x: x[0], reverse=True)
                for rank, (prob, idx, raw_l, pr, tot_l, act, desc) in enumerate(rows, 1):
                    kname = ACT_KIND_NAMES.get(int(act["kind"]), str(act["kind"]))
                    src_tok = int(enc.act_src_tok[idx])
                    tgt_tok = int(enc.act_tgt_tok[idx])
                    marker = " <= TOP1" if rank == 1 else ""
                    prev = act.get("preview")
                    prev_txt = ""
                    if prev and any(x != 0 for x in prev):
                        tags = []
                        if prev[0]: tags.append(f"自HP{prev[0]:+d}")
                        if prev[1]: tags.append(f"自盾{prev[1]:+d}")
                        if prev[2]: tags.append("自死!")
                        if prev[3]: tags.append(f"友HP{prev[3]:+d}")
                        if prev[4]: tags.append(f"友盾{prev[4]:+d}")
                        if prev[5]: tags.append(f"友死{prev[5]}")
                        if prev[6]: tags.append(f"复活{prev[6]}")
                        if prev[7]: tags.append(f"复面{prev[7]:+d}({prev[8]:+d}点)")
                        if prev[9]: tags.append(f"敌HP{prev[9]:+d}")
                        if prev[10]: tags.append(f"击杀{prev[10]}")
                        if prev[11]: tags.append(f"受击{prev[11]:+d}")
                        if prev[12]: tags.append(f"末死{prev[12]:+d}")
                        if prev[13]: tags.append(f"魔{prev[13]:+d}")
                        if prev[14]: tags.append(f"本面{prev[14]:+d}")
                        if prev[15]: tags.append("变空白")
                        prev_txt = " | 预览[" + " ".join(tags) + "]"
                    print(
                        f"    #{rank:2d} [idx={idx:2d}] P={prob*100:6.2f}% | raw_logit={raw_l:+7.3f} | "
                        f"prior={pr:+.3f}(*{alpha_val:.2f}) | tot={tot_l:+7.3f} | "
                        f"{kname}({src_tok}->{tgt_tok}) | {desc}{prev_txt}{marker}"
                    )
                if rows:
                    top_p, top_idx, _, _, _, top_act, top_desc = rows[0]
                    hud_detail = f"TOP1 ({top_p*100:.1f}%): {top_desc}"
                    if enc.phase_id == PHASE_TO_ID["EQUIP_PHASE"]:
                        hud_guide["options"] = []
                        equip_choices = [
                            (prob, int(act.get("src_idx", -1)), int(act.get("tgt_idx", -1)), desc)
                            for prob, _, _, _, _, act, desc in rows
                            if int(act.get("kind", -1)) == 5
                        ]
                        hud_detail = "装备建议: " + " | ".join(
                            f"物品{bag}→英雄{hero} ({prob*100:.0f}%)"
                            for prob, bag, hero, _ in equip_choices[:3]
                        )
                    if len(rows) >= 2 and enc.phase_id != PHASE_TO_ID["EQUIP_PHASE"]:
                        hud_detail += f"  |  #2 ({rows[1][0]*100:.1f}%): {rows[1][6]}"
                    if enc.phase_id == PHASE_TO_ID["TARGETING"]:
                        hud_guide["target"] = {
                            "kind": int(top_act.get("kind", -1)),
                            "src_type": int(top_act.get("src_type", 0)),
                            "src_idx": int(top_act.get("src_idx", -1)),
                            "tgt_type": int(top_act.get("tgt_type", 0)),
                            "tgt_idx": int(top_act.get("tgt_idx", -1)),
                            "prob": float(top_p),
                            "label": top_desc[:48],
                        }
                    if enc.phase_id in (
                        PHASE_TO_ID["LEVEL_END_HERO"],
                        PHASE_TO_ID["LEVEL_END_ITEM"],
                        PHASE_TO_ID["LEVEL_END_EVENT"],
                        PHASE_TO_ID["PARTY_SELECT"],
                    ):
                        for prob, _, _, _, _, act, desc in rows:
                            if int(act.get("kind", -1)) in (3, 4):
                                hud_guide["options"].append({"idx": int(act.get("src_idx", -1)), "prob": float(prob), "label": desc[:32]})
                                if len(hud_guide["options"]) >= 5:
                                    break
                    elif enc.phase_id == PHASE_TO_ID["EQUIP_PHASE"]:
                        assignments = []
                        for prob, _, _, _, _, act, desc in rows:
                            if int(act.get("kind", -1)) == 5 and int(act.get("src_type", -1)) == 3:
                                assignments.append({
                                    "bag_idx": int(act.get("src_idx", -1)),
                                    "hero_idx": int(act.get("tgt_idx", -1)),
                                    "prob": float(prob),
                                    "label": desc[:32],
                                })
                        hud_guide["equip"] = {"assignments": assignments[:8]}

            if args.raw_json:
                print("  --- [RAW OBS JSON] ---")
                print("  " + json.dumps(obs, ensure_ascii=False, separators=(",", ":")))

            send_hud(proc, hud_status, hud_detail, hud_guide)
            if ext_hud is not None:
                gui_lines: list[str] = []
                if enc.phase_id == ROLLING_ID:
                    gui_lines.append(f"停骰概率: {stop_prob*100:.1f}% (logit={stop_logit:+.3f})")
                    gui_lines.append("")
                    for i in range(n_h):
                        hn = labels.get("hero_names", [])[i] if i < len(labels.get("hero_names", [])) else f"H{i}"
                        hs = labels.get("hero_sides", [])[i] if i < len(labels.get("hero_sides", [])) else ""
                        lp = lock_probs[i] if i < len(lock_probs) else 0.0
                        rec = "锁" if lp >= 0.5 else "重掷"
                        gui_lines.append(f"  {hn} [{rec} {lp*100:4.1f}%] | {hs}")
                else:
                    for rank, (prob, idx, raw_l, pr, tot_l, act, desc) in enumerate(rows[:10], 1):
                        gui_lines.append(f"#{rank:2d} {prob*100:5.1f}% | {desc}")
                ext_hud.update(hud_status, hud_detail, gui_lines)

            # 发送最优动作给 Java 端（仅当游戏内 F9 开启 AI 接管时才会执行）
            if enc.phase_id == ROLLING_ID:
                send_act(proc, {
                    "phase": "ROLLING",
                    "stop": int(stop_prob >= 0.5),
                    "locks": hud_guide.get("locks", []),
                })
            elif n_act > 0:
                best_idx = max(range(len(act_probs)), key=act_probs.__getitem__)
                best_act = obs["actions"][best_idx]
                if enc.phase_id == PHASE_TO_ID["TARGETING"]:
                    send_act(proc, {
                        "phase": "TARGETING",
                        "kind": int(best_act.get("kind", -1)),
                        "src_type": int(best_act.get("src_type", 0)),
                        "src_idx": int(best_act.get("src_idx", -1)),
                        "tgt_type": int(best_act.get("tgt_type", 0)),
                        "tgt_idx": int(best_act.get("tgt_idx", -1)),
                    })
                elif enc.phase_id == PHASE_TO_ID["EQUIP_PHASE"]:
                    send_act(proc, {
                        "phase": "EQUIP_PHASE",
                        "kind": int(best_act.get("kind", 6)),
                        "src_idx": int(best_act.get("src_idx", -1)),
                        "tgt_idx": int(best_act.get("tgt_idx", -1)),
                    })
                elif enc.phase_id in (
                    PHASE_TO_ID["LEVEL_END_HERO"],
                    PHASE_TO_ID["LEVEL_END_ITEM"],
                    PHASE_TO_ID["LEVEL_END_EVENT"],
                    PHASE_TO_ID["PARTY_SELECT"],
                ):
                    send_act(proc, {
                        "phase": phase,
                        "opt_idx": int(best_act.get("src_idx", 0)),
                    })

            if log_fp is not None:
                rec = {
                    "seq": event_seq,
                    "time": time.time(),
                    "obs": obs,
                    "labels": labels,
                    "raw_outputs": {
                        "value": val,
                        "pwin_logit": pwin_logit,
                        "pwin": pwin,
                        "levels_left_raw": levels_left_raw,
                        "non_perma_death": npd,
                        "item_prior_alpha": alpha_val,
                        "stop_logit": stop_logit,
                        "stop_prob": stop_prob,
                        "lock_logits": lock_logits,
                        "lock_probs": lock_probs,
                        "act_logits_raw": act_logits_raw,
                        "act_priors": act_priors,
                        "act_logits_total": act_logits_total,
                        "act_probs": act_probs,
                    },
                }
                log_fp.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                log_fp.flush()

            sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n[LiveAdvisor] 收到中断信号，正在关闭...")
    finally:
        if log_fp is not None:
            log_fp.close()
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass


def main() -> None:
    p = argparse.ArgumentParser(description="SND-Net 真实游戏实机监听与输入/输出层分析工具")
    p.add_argument("--ckpt", type=str, default="", help="模型 .pt 路径；也可用 --curriculum-update 指定课程检查点")
    p.add_argument("--curriculum-update", type=int, default=None, help="加载 curriculum 目录下 snd_net_u<update>.pt")
    p.add_argument("--curriculum-dir", type=str, default=str(DEFAULT_DATA_ROOT / "checkpoints" / "curriculum"), help="课程检查点目录")
    p.add_argument("--preset", choices=["cpu_test", "rtx4060"], default="rtx4060")
    p.add_argument("--snd-dir", type=str, default="", help="snd 游戏目录（默认读取 SND_GAME_DIR 或 ./snd）")
    p.add_argument("--cpu", action="store_true", help="强制使用 CPU 推理")
    p.add_argument("--raw-json", action="store_true", help="在命令行同时打印完整原始 obs JSON 字符串")
    p.add_argument("--save-log", action="store_true", help="可选：额外将原始 JSONL 落盘到 logs/")
    p.add_argument("--auto", action="store_true", help="启动即开启 AI 自动接管（游戏内按 F9 可随时切换）")
    p.add_argument("--no-window", action="store_true", help="不弹出外置 tkinter 建议窗口，仅在终端输出")
    args = p.parse_args()
    run_advisor(args)


if __name__ == "__main__":
    main()
