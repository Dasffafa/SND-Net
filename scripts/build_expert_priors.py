"""Parse Slice & Dice 3.1 Unfair Tier List Excel into data/expert_priors.json."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl

TIER_SCORE = {
    "最优先选": 0.8,
    "S": 0.8,
    "Very Happy": 0.8,
    "很乐意选": 0.5,
    "A": 0.5,
    "乐意选": 0.5,
    "较乐意选": 0.25,
    "B": 0.25,
    "一般": 0.0,
    "C": 0.0,
    "不太想选": -0.25,
    "D": -0.25,
    "很不想选": -0.5,
    "绝对不选": -0.8,
    "F": -0.8,
    "最大的悲伤": -0.8,
}


def build_priors(xlsx_path: Path, out_path: Path) -> dict[str, dict[str, float]]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    heroes: dict[str, float] = {}
    items: dict[str, float] = {}
    modifiers: dict[str, float] = {}

    # 1. Heroes 3.1 (name col=3, rating col=13)
    ws_h = wb["Heroes 3.1 "]
    for r_i, row in enumerate(ws_h.iter_rows(values_only=True)):
        if r_i < 4 or len(row) <= 13:
            continue
        name, rating = row[3], row[13]
        if isinstance(name, str) and isinstance(rating, str) and rating.strip() in TIER_SCORE:
            heroes[name.strip()] = TIER_SCORE[rating.strip()]

    # 2. Items Tier 1-9 3.1 (name col=0, rating col=4)
    ws_i = wb["Items Tier 1-9 3.1 "]
    for r_i, row in enumerate(ws_i.iter_rows(values_only=True)):
        if r_i < 8 or len(row) <= 4:
            continue
        name, rating = row[0], row[4]
        if isinstance(name, str) and isinstance(rating, str) and rating.strip() in TIER_SCORE:
            items[name.strip()] = TIER_SCORE[rating.strip()]

    # 3. All Curses 3.1 A-Z (name col=0, rating col=5)
    ws_c = wb["All Curses 3.1 A-Z "]
    for r_i, row in enumerate(ws_c.iter_rows(values_only=True)):
        if r_i < 1 or len(row) <= 5:
            continue
        name, rating = row[0], row[5]
        if isinstance(name, str) and isinstance(rating, str) and rating.strip() in TIER_SCORE:
            modifiers[name.strip()] = TIER_SCORE[rating.strip()]

    # 4. Blessings 3.1 (name col=0, rating col=3)
    ws_b = wb["Blessings 3.1 "]
    for r_i, row in enumerate(ws_b.iter_rows(values_only=True)):
        if r_i < 1 or len(row) <= 3:
            continue
        name, rating = row[0], row[3]
        if isinstance(name, str) and isinstance(rating, str) and rating.strip() in TIER_SCORE:
            modifiers[name.strip()] = TIER_SCORE[rating.strip()]

    data = {"heroes": heroes, "items": items, "modifiers": modifiers}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


if __name__ == "__main__":
    src = Path("/home/thecatist/data/QQ Files/Slice and Dice 3.1 Unfair Tier lists. 95%wr_汉化评级排序配色版.xlsx")
    dst = Path(__file__).resolve().parent.parent / "data" / "expert_priors.json"
    res = build_priors(src, dst)
    print(f"Built {dst}: heroes={len(res['heroes'])}, items={len(res['items'])}, modifiers={len(res['modifiers'])}")
