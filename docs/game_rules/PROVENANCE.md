# 数据来源

- 生成时间: 2026-12-12T10:51:25
- 难度: `普通` (id=2)
- 导出程序: `scripts/export_game_rules.py`（经 `HeadlessGymServer` 的 `game_rules` 命令）
- 数据来源: 运行中游戏的 `ContextConfig` / `Zone` / `BossTemplateLibrary` / `HeroTypeLib` / `ItemLib` / `EffType` / `Keyword`

## 文件

- `CAMPAIGN.md`：关卡序列、Boss 标记、地区敌人与 Boss 候选
- `HEROES_AND_ITEMS.md`：英雄基础骰面与物品阶数
- `EFFECTS_AND_KEYWORDS.md`：效果类型、空白子类、关键词

## 待核实

- Boss 与地区分组由 `ContextConfig.isBoss()` 和标准关卡类型序列导出；模式或版本变化后应重新生成。
- 物品对骰面的具体改写需运行时结算，未静态展开。