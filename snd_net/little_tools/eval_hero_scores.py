"""Evaluate a checkpoint's LEVEL_END_HERO preference scores across heroes of a given color/tier."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

from snd_net.model import ModelConfig, SNDEntityTransformer
from snd_net.tokenizer import collate_obs, encode_obs

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SND_DIR = Path(os.environ.get("SND_GAME_DIR", "/home/thecatist/thecatist/snd"))
DEFAULT_CKPT = "/home/thecatist/data/QQ Files/snd_net_u1500.pt"

_JAVA_DUMPER = r"""
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.type.HeroCol;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.ent.type.lib.HeroTypeLib;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

public class HeroEvalDump {
  public static void main(String[] args) throws Exception {
    String outPath = args[0];
    String colName = args[1];
    Set<Integer> tiers = new HashSet<>();
    for (String t : args[2].split(",")) {
      if (!t.isEmpty()) tiers.add(Integer.parseInt(t.trim()));
    }
    Set<String> filterNames = new HashSet<>();
    if (args.length > 3 && !args[3].isEmpty()) {
      for (String n : args[3].split(",")) {
        if (!n.trim().isEmpty()) filterNames.add(n.trim());
      }
    }
    HeadlessBattleController.initOnce();
    HeroCol targetCol = colName.equalsIgnoreCase("ALL") ? null : HeroCol.valueOf(colName);
    StringBuilder sb = new StringBuilder("[");
    boolean first = true;
    for (HeroType ht : HeroTypeLib.getMasterCopy()) {
      if (ht.isMissingno()) continue;
      if (targetCol != null && ht.heroCol != targetCol) continue;
      if (!tiers.isEmpty() && !tiers.contains(ht.getTier())) continue;
      String name = ht.getName(false);
      if (!filterNames.isEmpty() && !filterNames.contains(name)) continue;
      if (!first) sb.append(",");
      first = false;
      Hero h = ht.makeEnt();
      EntState fresh = new EntState(h, null, new ArrayList<>());
      sb.append("{\"name\":\"").append(name.replace("\"", "\\\"")).append("\"")
        .append(",\"tier\":").append(ht.getTier())
        .append(",\"col\":").append(ht.heroCol.ordinal())
        .append(",\"max_hp\":").append(fresh.getMaxHp())
        .append(",\"choosable_type\":1,\"type\":1,\"is_potion\":0")
        .append(",\"mod_tier\":").append(ht.getModTier())
        .append(",\"prior\":0.0,\"hero_idx\":-1,\"hero2_idx\":-1,\"slot_idx\":0")
        .append(",\"sub_counts\":[0,0,0,0,0,0,1,0,0,0,0],\"kw\":[],\"ab\":null")
        .append(",\"sides\":[");
      List<EntSideState> sides = fresh.getAllSideStates();
      for (int i = 0; i < Math.min(6, sides.size()); i++) {
        if (i > 0) sb.append(",");
        HeadlessGymServer.appendEffJson(sb, sides.get(i).getCalculatedEffect());
      }
      sb.append("],\"traits\":");
      HeadlessGymServer.appendTraitsJson(sb, fresh.getActivePersonals());
      sb.append("}");
    }
    sb.append("]");
    Files.writeString(Path.of(outPath), sb.toString());
    System.exit(0);
  }
}
"""


def dump_heroes_json(col: str, tiers: str, heroes: str, snd_dir: Path) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        java_file = tmp_dir / "HeroEvalDump.java"
        out_json = tmp_dir / "heroes.json"
        java_file.write_text(_JAVA_DUMPER, encoding="utf-8")
        cp_build = f"{ROOT / 'build'}{os.pathsep}{snd_dir}"
        subprocess.run(["javac", "-encoding", "UTF-8", "-cp", cp_build, str(java_file)], check=True)
        env = os.environ.copy()
        env.setdefault("JAVA_TOOL_OPTIONS", f"-Duser.home={tmp_dir}")
        cp_run = f"{tmp_dir}{os.pathsep}{cp_build}"
        subprocess.run(
            ["java", "-cp", cp_run, "HeroEvalDump", str(out_json), col, tiers, heroes],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(out_json.read_text(encoding="utf-8"))


def load_model_for_ckpt(ckpt_path: Path, preset: str) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"]
    if "trig_enc.prim_proj.weight" in sd or "eff_enc.kw_res_emb.weight" in sd:
        if isinstance(ckpt.get("cfg"), dict):
            raw_cfg = dict(ckpt["cfg"])
            if "kw_specs" in raw_cfg and isinstance(raw_cfg["kw_specs"], list):
                raw_cfg["kw_specs"] = tuple(tuple(int(x) for x in r) for r in raw_cfg["kw_specs"])
            cfg = ModelConfig(**raw_cfg)
        else:
            cfg = ModelConfig.cpu_test() if preset == "cpu_test" else ModelConfig.rtx4060()
        model = SNDEntityTransformer(cfg)
        model.load_state_dict(sd, strict=True)
    else:
        model_src = subprocess.check_output(["git", "-C", str(ROOT), "show", "eeea897:snd_net/model.py"], text=True)
        mod = types.ModuleType("legacy_model_eeea897")
        sys.modules["legacy_model_eeea897"] = mod
        exec(model_src, mod.__dict__)
        cfg = mod.ModelConfig.cpu_test() if preset == "cpu_test" else mod.ModelConfig.rtx4060()
        model = mod.SNDEntityTransformer(cfg)
        model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def make_dummy_hero(col: int = 0, hp: int = 6) -> dict:
    return {
        "hp": hp, "max_hp": hp, "shields": 0, "poison": 0, "incoming": 0,
        "future_hp": hp, "future_dead": 0, "in_buffs": 0, "buffs": 0,
        "tier": 1, "dead": 0, "used": 0, "locked": 0, "up_idx": 0,
        "col": col, "size": 1, "sides": [{"t": 0, "v": 0, "kw": [], "fr": 0, "tgt": 0}] * 6,
        "traits": [],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Score LEVEL_END_HERO options with a trained checkpoint.")
    p.add_argument("--ckpt", type=str, default=DEFAULT_CKPT, help="Checkpoint .pt path")
    p.add_argument("--preset", type=str, default="rtx4060", choices=("cpu_test", "rtx4060"))
    p.add_argument("--col", type=str, default="橙色", help="HeroCol name (e.g. 橙色, 黄色, 灰色, 红色, 蓝色, ALL)")
    p.add_argument("--tiers", type=str, default="2,3", help="Comma-separated hero tiers")
    p.add_argument(
        "--heroes",
        type=str,
        default="赌徒,游荡者,咒刃,游侠,游乐,密使,剧毒,刺客,神射",
        help="Comma-separated hero names (leave empty for all matching col/tiers)",
    )
    p.add_argument("--snd-dir", type=str, default=str(DEFAULT_SND_DIR))
    args = p.parse_args()

    opts = dump_heroes_json(args.col, args.tiers, args.heroes, Path(args.snd_dir))
    model = load_model_for_ckpt(Path(args.ckpt), args.preset)

    tiers_sorted = sorted({int(o["tier"]) for o in opts})
    for tier in tiers_sorted:
        tier_opts = [o for o in opts if int(o["tier"]) == tier]
        obs = {
            "phase": "LEVEL_END_HERO",
            "level": 4 if tier == 2 else (8 if tier == 3 else 1),
            "total_levels": 20,
            "is_boss": 0,
            "turn": 0,
            "rerolls": 0,
            "mana": 0,
            "max_mana": 3,
            "heroes": [make_dummy_hero(c, 5 + c) for c in range(5)],
            "monsters": [],
            "abilities": [],
            "options": tier_opts,
            "actions": [
                {"kind": 1, "src_type": 3, "src_idx": i, "tgt_type": 0, "tgt_idx": 0, "prior": 0.0, "preview": [0.0] * 16}
                for i in range(len(tier_opts))
            ],
        }
        batch = collate_obs([encode_obs(obs)], torch.device("cpu"))
        with torch.no_grad():
            out = model(batch)
            logits = out["act_logits"][0].numpy()
            probs = torch.softmax(out["act_logits"][0], dim=-1).numpy()
        ranked = sorted(zip(tier_opts, logits, probs), key=lambda x: -x[1])
        print(f"\n=== Tier {tier} ({args.col}) 英雄评分 ===")
        for o, lg, pr in ranked:
            print(f"  {o['name']:<8s} (HP={o['max_hp']}) | logit={lg:+.4f} | P={pr*100:5.2f}%")


if __name__ == "__main__":
    main()
