"""Export Slice & Dice campaign/effect data from the running headless game into Markdown.

Usage:
    SND_GAME_DIR=/path/to/snd python -m scripts.export_game_rules [--difficulty 2] [--out docs/game_rules]

The data comes from the game's own classes (ContextConfig, Zone.validMonsters,
BossTemplateLibrary, HeroTypeLib, ItemLib, EffType, Keyword), never from hand-written tables.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

from snd_net.env import SNDGymEnv


def _fmt_sides(sides: list[dict]) -> str:
    parts = []
    for side in sides:
        t = side.get("t") or "空白"
        v = int(side.get("v") or 0)
        kw = side.get("kw") or []
        desc = f"{t}({v})" if v else t
        if kw:
            desc += "[" + ",".join(kw) + "]"
        parts.append(desc)
    return " / ".join(parts)


def _write_campaign(rules: dict, path: Path) -> None:
    lines = [
        "# 关卡与 Boss（运行时导出）",
        "",
        f"- 难度: `{rules['difficulty_name']}` (id={rules['difficulty']})",
        f"- 总关卡数: {rules['total_length']}",
        f"- Boss 关卡: {', '.join(str(x) for x in rules['boss_levels'])}",
        "",
        "## 关卡序列",
        "",
        "| 关 | 地区 | Boss |",
        "|---:|---|:--:|",
    ]
    for lv in rules["levels"]:
        lines.append(f"| {lv['level']} | {lv['zone']} | {'是' if lv['boss'] else ''} |")

    lines += ["", "## 地区分组", "", "| 地区 | 关卡数 |", "|---|---:|"]
    for t in rules["level_types"]:
        lines.append(f"| {t['zone']} | {t['count']} |")

    lines += ["", "## 各地区 Boss 候选", ""]
    for z in rules["zones"]:
        bosses = z["boss_monsters"]
        if not bosses:
            continue
        lines.append(f"### {z['zone']}")
        lines.append("")
        lines.append("| 怪物 | HP | 体型 | 骰面 |")
        lines.append("|---|---:|---|---|")
        for m in bosses:
            lines.append(
                f"| {m['name']} | {m['hp']} | {m['size']} | {_fmt_sides(m['sides'])} |"
            )
        lines.append("")

    lines += ["## 各地区普通敌人", ""]
    for z in rules["zones"]:
        if not z["monsters"]:
            continue
        lines.append(f"### {z['zone']}")
        lines.append("")
        lines.append("| 怪物 | HP | 体型 | 出现数量 | 骰面 |")
        lines.append("|---|---:|---|---:|---|")
        for m in z["monsters"]:
            count = f"{m['min_in_fight']}-{m['max_in_fight']}"
            lines.append(
                f"| {m['name']} | {m['hp']} | {m['size']} | {count} | {_fmt_sides(m['sides'])} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_heroes_items(rules: dict, path: Path) -> None:
    lines = [
        "# 英雄与物品（运行时导出）",
        "",
        "## 英雄",
        "",
        "| 英雄 | HP | 体型 | 基础骰面 |",
        "|---|---:|---|---|",
    ]
    for h in rules["heroes"]:
        lines.append(f"| {h['name']} | {h['hp']} | {h['size']} | {_fmt_sides(h['sides'])} |")

    lines += ["", "## 物品", "", "| 物品 | 阶 |", "|---|---:|"]
    for it in sorted(rules["items"], key=lambda x: (x["tier"], x["name"])):
        lines.append(f"| {it['name']} | {it['tier']} |")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_effects(rules: dict, path: Path) -> None:
    lines = [
        "# 效果类型与关键词（运行时导出）",
        "",
        "## 效果类型 (EffType)",
        "",
        ", ".join(f"`{x}`" for x in rules["eff_types"]),
        "",
        "## 空白面子类",
        "",
        "服务端把 `EffType.空白` 按描述细分为：",
        "",
        ", ".join(f"`{x}`" for x in rules["blank_subtypes"]),
        "",
        "## 关键词 (Keyword)",
        "",
        ", ".join(f"`{x}`" for x in rules["keywords"]),
        "",
        "## 说明",
        "",
        "- 骰面数值是游戏资源中的基础值；装备、词条、诅咒会在运行时改写最终结算面。",
        "- 条件触发、随机与状态依赖效果无法静态展开，训练与评估以引擎结算结果为准。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_provenance(rules: dict, path: Path, out_dir: Path) -> None:
    lines = [
        "# 数据来源",
        "",
        f"- 生成时间: {_dt.datetime.now().isoformat(timespec='seconds')}",
        f"- 难度: `{rules['difficulty_name']}` (id={rules['difficulty']})",
        "- 导出程序: `scripts/export_game_rules.py`（经 `HeadlessGymServer` 的 `game_rules` 命令）",
        "- 数据来源: 运行中游戏的 `ContextConfig` / `Zone` / `BossTemplateLibrary` / `HeroTypeLib` / `ItemLib` / `EffType` / `Keyword`",
        "",
        "## 文件",
        "",
        "- `CAMPAIGN.md`：关卡序列、Boss 标记、地区敌人与 Boss 候选",
        "- `HEROES_AND_ITEMS.md`：英雄基础骰面与物品阶数",
        "- `EFFECTS_AND_KEYWORDS.md`：效果类型、空白子类、关键词",
        "",
        "## 待核实",
        "",
        "- Boss 与地区分组由 `ContextConfig.isBoss()` 和标准关卡类型序列导出；模式或版本变化后应重新生成。",
        "- 物品对骰面的具体改写需运行时结算，未静态展开。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("docs/game_rules"))
    p.add_argument("--json", type=Path, default=None, help="可选：同时保存原始 JSON")
    args = p.parse_args()

    env = SNDGymEnv(difficulty=args.difficulty)
    try:
        rules = env.get_game_rules()
    finally:
        env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    _write_campaign(rules, args.out / "CAMPAIGN.md")
    _write_heroes_items(rules, args.out / "HEROES_AND_ITEMS.md")
    _write_effects(rules, args.out / "EFFECTS_AND_KEYWORDS.md")
    _write_provenance(rules, args.out / "PROVENANCE.md", args.out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] wrote rule docs to {args.out}")


if __name__ == "__main__":
    main()
