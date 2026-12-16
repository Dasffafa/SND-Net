# Slice & Dice 游戏机制详解（逆向整理）

> 本文基于 `/home/thecatist/thecatist/snd` 中的游戏字节码，使用 CFR 0.152 反编译后阅读核心逻辑整理。
> 运行时数据表（关卡、敌人、英雄、物品、效果、关键词清单）见 [`docs/game_rules/`](game_rules/PROVENANCE.md) 下的自动导出文件。
> 本文描述的是游戏引擎的实际实现，不是官方手册的复述；涉及模式差异处以经典模式 / 普通难度为基准，并在对应章节注明。

---

## 1. 数据来源与逆向范围

主要反编译并核对的类：

| 模块 | 类 |
|---|---|
| 整局流程 | `gameplay.context.DungeonContext`、`gameplay.context.config.ContextConfig` |
| 难度与模式 | `gameplay.battleTest.Difficulty`、`context.config.difficultyConfig.*` |
| 战斗状态机 | `gameplay.fightLog.FightLog`、`Snapshot`、`EntState`、`EntSideState` |
| 回合阶段 | `phase.gameplay.PlayerRollingPhase`、`TargetingPhase`、`DamagePhase`、`EnemyRollingPhase`、`SurrenderPhase` |
| 战后/事件 | `phase.levelEndPhase.*`、`rewardPhase.decisionPhase.*` |
| 效果与状态 | `effect.eff.Eff`、`EffType`、`Keyword`、`gameplay.trigger.personal.*` |
| 实体 | `content.ent.Hero`、`Monster`、`Ent`、`die.Die`、`die.side.EntSide`、`group.Party` |
| 物品与词缀 | `content.item.Item`、`gameplay.modifier.Modifier`、`ModifierType` |
| 关卡生成 | `battleTest.BattleTestUtils`、`Zone`、`template.LevelTemplate`、`testProvider.TierStats` |
| 选项/事件 | `choice.ChoicePhase`、`ChoiceType`、`choosable.*`、`trade.TradePhase`、`challenge.ChallengePhase`、`misc.*` |

注意：

- 游戏内容数值（英雄、敌人、物品、关键词表）随版本可能变化，`data/game_rules_normal.json` 和 `docs/game_rules/` 是以运行时导出为准的快照。
- 条件触发、随机数、外部存档和特殊模式（诅咒、创意、夜间模式等）有大量分支；本文列出的是通用主干规则和所有主要决策阶段。
- 所有“当前/未来”快照区分来自 `FightLog.Temporality.Present / Future / Visual`：`Present` 是当前已结算状态，`Future` 是当前排队的敌方/延时命令全部执行后的预测状态。

---

## 2. 实体的核心概念

### 2.1 Ent / Hero / Monster

- `Ent` 是英雄和怪物的父类，持有类型 `EntType`、骰子 `Die`、特性/词缀 `Trait[]`、物品槽（英雄）等。
- `Hero` 属于玩家方：
  - 有颜色 `HeroCol`（红/蓝/黄/橙/绿/灰等，决定职业池和构筑体系）
  - 有等级 `level`（升级改变 `HeroType`，替换骰面和特性/法术）
  - 初始通常为 5 名英雄；`PartyLayoutType`（基础、绿色、强力、魔法、灵活等）规定初始队伍颜色组成，某些布局允许 `null` 颜色，表示随机补全
  - 英雄物品栏由 `Item` 改写骰面、增加遗物/法术/属性
- `Monster` 属于敌方：
  - 有体型 `EntSize`：`small` / `reg` / `big` / `huge`
  - 有 HP、骰面、特性（如锁血、免疫、死亡后召唤、反伤等）
  - 可以出现在后排（被 `远程` 关键词才能选中）或通过召唤/援军进入战场

### 2.2 Die / EntSide / EntSideState

- `Die` 是一个英雄或怪物当前持有的骰子，默认 6 个面。
- `EntSide` 是基础骰面定义；`EntSideState` 是该实体在当前快照下的**结算后面**：
  - 经过物品词条、Buff、削弱/强化、特性、状态等修正
  - 包含最终 `Eff` 和关键词列表
- 骰子状态 `Die.DieState`：
  - `Rolling` / `Stopped` / `Locked` / `Unlocking` 等
  - `Locked` 的骰子在重掷阶段不会被重掷
- 骰面归属关系由实体持有；在 SND-Net 输入中表现为每个实体下的子实体列表。

### 2.3 Eff / Keyword / Trait / Buff

- `Eff`（效果）由以下部分组成：
  - `EffType`（核心作用于哪个方面）
  - `value`（点数/数值）
  - `TargetingType`（单体、群体、自身、顶/底/中、TopAndBot、ALL 等）
  - `keywords`（关键词集合）
  - 可选条件奖励 `ConditionalBonus`、额外效果 `bonus`、极性（友方/敌方）、目标限制等
- `Keyword`（关键词）是对基础效果的修饰/触发规则，例如：
  - 条件增伤：`残酷`、`交锋`、`崭新`、`求死`、`沉重`、`沉重` 等
  - 范围/目标：`顺劈`、`沉降`、`远程`、`集中`、`反斥`
  - 状态施加：`毒素`、`削弱`、`强化`、`易伤`、`再生`、`石化`、`催眠`、`驱逐`
  - 使用方式：`单次使用`、`双次使用`、`四次使用`、`超越使用`、`强制`、`静滞`
  - 资源/成长：`获取魔力`、`魔力消耗`、`生长`、`超越生长`、`潜长`、`生长长长长`、`衰萎`
  - 复制/共享：`复制`、`共享`、`废味`、`共呜` 等
  - 花色/数列条件：`对子`、`三条`、`五条`、`七条`、`踱步`、`奔跑`、`冲刺`、`逆差`、`倍差`
  - 组合关键词：`交能`、`残肉`、`崭铁`、`求血` 等（由基础关键词组合而成）
- `Trait` 是实体固有特性（英雄类型/怪物类型定义），内部包装 `Personal` 触发器。
- `Buff` 是带持续时间的效果实例：
  - `turns = -1` 表示持续整场战斗
  - `turns = 0/1` 通常表示“本回合”
  - 相同类型的 `Merge` Buff 可以合并层数（如中毒、再生、易伤、削弱）
  - 回合结束会 tick Buff，到期移除；脱困/净化可以减少或清除带 `CleanseType` 的负面 Buff

### 2.4 Snapshot 与 Future 预测

`FightLog` 维护命令日志和多个时间点快照：

- `Present`：当前已结算状态
- `Future`：按当前 `futureCommands` 顺序执行预计命令后的状态
- `Visual`：播放动画时的中间状态

`FightLog.recalculateToFuture()` 会从 `Present` 复制快照，逐条执行未来命令，因此：

- 敌人当前掷出的骰面、预计攻击目标、预计伤害都体现在 `Future`
- 玩家/怪物都可以读取 `Future` 来做预览（例如 `getIncomingDamage()`、`isDead()` for future）
- 实际执行敌方行动时，`enemyTurn()` 把 `futureCommands` 放进 `pastCommands`，再逐条结算

这也是 SND-Net 输入层同时包含当前状态和 `future_hp/future_dead/incoming` 等字段的来源。

---

## 3. 一局游戏流程

### 3.1 模式与关卡结构

经典模式 `Mode.CLASSIC` 的标准关卡：

- 总长度默认 **20 关**（可被 `Global.affectTotalLength` 修改）
- 每 4 关一个地区，共 5 个地区：
  - `Forest`：1–4
  - `Dungeon`：5–8
  - `Catacombs`：9–12
  - `Lair`：13–16
  - `Pit`：17–20
- 第 **4 / 8 / 12 / 16 / 20 关为 Boss 关**
- 运行时导出的具体敌人/Boss 名单见 `docs/game_rules/CAMPAIGN.md`

`DungeonContext.getTotalLength()` 会遍历所有激活的 `Global`，允许词缀改变总关数；`isAtLastLevel()` 判断是否最后一关。

### 3.2 初始队伍与初始物品

`Party.generate(...)`：

- 按 `PartyLayoutType` 决定英雄颜色序列和人数（经典基础布局为 5 名英雄，颜色为橙/黄/灰/红/蓝）
- 英雄等级按起始关和队伍人数分配，早期关卡会从对应颜色/等级的英雄池随机
- 升级英雄会替换成同颜色、更高 `HeroType`，同时替换骰面和特性
- `Party.onFirstInit()` 会生成初始物品：
  - 从第 3 关开始，每隔 2 关（3、5、7……）生成一件对应品质的物品
  - 生成时会遍历当前区域的全局词缀，物品在开局时直接进入队伍库存/配装系统

### 3.3 难度与开局词缀

`Difficulty` 枚举：

| 难度 | 最大怪物种类 | 开局调整目标值 | 说明 |
|---|---:|---:|---|
| 天堂 | 2 | +2 | 一堆高价值祝福 |
| 简单 | 2 | +5 | 一项祝福 |
| 普通 | 3 | 0 | 一项微调（可被选项禁用） |
| 困难 | 3 | -4 | 一项诅咒 |
| 不公 | 4 | -10 | 一堆诅咒 |
| 凶残 | 5 | -20 | 更强诅咒 |
| 地狱 | 6 | -40 | 极端诅咒 |

开局时 `PhaseGeneratorDifficulty` 根据难度生成一个 `ChoicePhase`：

- 普通难度包含“跳过”选项（是否出现由 `Feature.NORMAL_TWEAKS` / 选项设置决定）
- 高难度使用 `PointBuy` 风格，在总阶数预算内选择多个诅咒/祝福
- 难度会同时影响 `BattleTest` 关卡生成的目标强度和怪物种类上限

### 3.4 关卡内流程

每关基本流程：

```text
进入关卡
  -> 生成敌人（普通关：BattleTest 模拟筛选；Boss 关：BossTemplateLibrary）
  -> 战斗：ROLLING -> TARGETING -> 敌方行动 -> 下一回合（直到一方全灭）
  -> 胜利：onWinLevel()
       -> 若已是最后一关：RunEndPhase(victory)
       -> 否则 nextLevel() 并进入 LevelEndPhase（奖励/事件）
  -> 失败：RunEndPhase(loss)
```

`DungeonContext.onWinLevel()` 会：

1. 移除带 `GlobalTemporary` 的临时词缀
2. 判断是否到达最后一关
3. 调用 `nextLevel()` 推进关卡号
4. 返回 `LevelEndPhase`

`LevelEndPhase` 会收集当前关卡的所有全局事件/奖励阶段（见 `GAME_PHASES_AND_EVENTS.md`）。

### 3.5 死亡、复活与永死

HUD/战斗中的死亡规则：

- 一次伤害将 HP 降到 0 或触发即死时，`EntState` 进入死亡：
  - 某些特性可以阻止死亡（`allowDeath`/`preventDeath`，例如“不死/Undying”类效果）
  - 死亡后可能在本场内被 `Resurrect` 效果复活；带 `Permadeath.stopResurrect()` 的实体无法被复活
- 战斗结束时的处理：
  - `EntState.endLevel()` 对英雄记录 `diedLastRound`（本场 `deathsForStats > 0` 且没有 `avoidDeathPenalty()` 时）
  - 下一场战斗开始时 `EntState.updateBaseStats(bl=true)` 会把该英雄的初始 HP 取半（向下取整，至少 1）
  - 若英雄持有 `Permadeath` 特性，`Permadeath.endOfLevel()` 会在战斗结束调用 `Party.kill(hero)` 将其从队伍永久移除
- 全体英雄死亡（`Snapshot.isLoss()`）时整局失败

因此注意区分：

- **战斗内阵亡**：本场后续不可行动，可能被复活；通关后下关半血复活
- **永久死亡（Permadeath）**：战斗结束后移除英雄
- **整局失败**：当前场上所有英雄同时死亡

---

## 4. 战斗规则

### 4.1 回合流程

一个完整玩家回合的逻辑顺序：

1. **回合开始**（`Snapshot.startTurn()`）
   - `turn += 1`
   - 重置最大重掷次数和剩余重掷次数（`resetMaxRolls` / `resetRolls`）
   - 处理 `FutureAbility`
   - 触发所有实体的 `startOfTurn` 和全局 `startOfTurnGeneral`
   - 清空本回合已使用骰子/法术记录
   - 第一回合还会调用所有实体的 `startOfFight()`
   - 护盾清理规则在实体 `startOfTurnShieldStuff()`：默认上一回合护盾清空，只有带 `keepShields()` 的特性保留

2. **玩家掷骰阶段**（`PlayerRollingPhase`，SND-Net 中 `phase=ROLLING`）
   - 每回合默认拥有最多 **2 次重掷**（`Snapshot.getMaxRolls()` 初始为 2，可被 `Global` 的 `affectMaxRerolls` / `affectFinalRerolls` 修改；有些词缀可保留重掷次数）
   - 每个存活英雄有一个 6 面骰子
   - 玩家可以先锁定任意子集的骰子，然后消耗 1 次重掷进行重掷；也可以提前停止
   - 骰面落定后会触发 `Cantrip`（`戏法`）类关键词、自动锁骰等逻辑
   - `粘着` 关键词的骰面不能重掷；`静滞` 等也会限制骰面变化
   - 所有存活英雄都有骰面结果后可以确认进入出骰阶段

3. **目标选择/使用阶段**（`TargetingPhase`，SND-Net 中 `phase=TARGETING`）
   - 玩家可以使用任意未使用的英雄骰子（`USE_DIE`）
   - 可以在任意时点施放法术（`CAST_ABILITY`，消耗法力）
   - 可以使用战术（`Tactic`），消耗指定的骰子/法术资源
   - 可以随时结束回合（`END_TURN`）
   - 如果有 `强制` 骰面且尚未使用，或还有可用骰子但未用完，游戏 UI 可能弹出“确定结束回合吗”确认；SND-Net 的合法动作生成中把它作为普通合法动作处理，并允许策略选择 `END_TURN`

4. **伤害/敌方行动阶段**（`DamagePhase` -> `enemyTurn()`）
   - 玩家 `END_TURN` 后，先触发玩家侧的回合结束逻辑：
     - `Snapshot.endTurn(player=true)`：法力上限截断（`mana = min(mana, maxMana)`），并更新回合状态
     - 结算所有 `endTurn()` 效果：再生、中毒、个人触发器、Buff 计时
   - 随后把 `futureCommands`（敌方骰子行动等）加入 `pastCommands` 并逐条执行
   - 敌方行动可能是攻击、削弱、治疗、召唤、施加 Buff 等

5. **回合结束检查**
   - 若所有怪物死亡/逃跑，战斗胜利
   - 若所有英雄死亡，战斗失败
   - 否则 `resetTurn()` 把当前 `Future` 复制为新基础状态，进入下一回合

> SND-Net 无头服务端为了性能跳过了动画，直接在 `step` 后调用 `instantCatchup()` 并推进到下一回合，但保留了上述状态语义。

### 4.2 伤害与护盾

`EntState` 的结算顺序（简化）：

1. **物理/常规伤害** `damage(n, ...)`
   - 如果 `immuneToDamage(false)` 则完全免疫并返回 0
   - 先用护盾吸收：`blocked = min(shield, n)`，`shield -= blocked`
   - 剩余部分调用 `directDamage(n - blocked, ...)`
2. **直接伤害** `directDamage(n, ..., isMagic)`
   - 再次检查 `immuneToDamage(isMagic)`；`true` 通常表示法术/非物理免疫（具体由 `Personal` 重写决定）
   - 让所有 `Personal.alterTakenDamage` 修改伤害值（例如易伤、减伤、锁血等）
   - 若伤害足以致死且存在 `preventDeath` 特性，则把伤害限制到 `hp - 1`
   - 扣 HP，更新本回合受伤统计，触发 `damageTaken` 回调
3. **死亡检查** `checkHpLimits()`
   - HP 归零或 `waitingToDie` 时进入 `die()` 流程
   - 再加上 `Hp` 上限截断和 overHeal 回调

补充：

- `易伤`（`Vulnerable`）在受到骰子或法术来源的伤害/带 `伤害` 关键词效果时增加固定额外伤害
- `削弱`（`Weaken`）在计算骰面时给所有面的 `Eff.value` 减去层数
- `强化`（`Strength` 类）给面值加固定点数
- 锁血/阈值（如 Boss 的 `TriggerHP`、`minTriggerPipHp`）通过 `Personal.damageTaken` 等回调在扣血后触发
- 护盾不是永久资源，通常每回合开始清空，除非拥有 `keepShields` 特性

### 4.3 治疗、再生、中毒

- **治疗**：受 `immuneToHealing` 限制；溢出治疗可通过 `overHeal` 转为伤害/护盾（取决于特性，例如“溢出治疗转伤害”）
- **再生（Regen）**：在实体 `endTurn()` 时计算 `regen - poison`：
  - 若净值为正，则治疗
  - 若净值为负，则视为酸/中毒伤害，调用 `directDamage`
  - 再生和中毒可被 `Cleansed` 净化或对应免疫特性影响
- **中毒（Poison）**：每回合结束造成不可被护盾格挡的直接伤害（`directDamage`）；多层中毒会合并为更高数值
- 回合结束顺序：先应用再生/中毒，再执行 `Personal.endOfTurn`，最后 tick 所有 Buff

### 4.4 骰面结算与关键词

骰面最终使用 `EntSideState.getCalculatedEffect()`，它合并了：

- `HeroType`/`MonsterType` 的基础 `EntSide`
- 装备物品的 `AffectSides` 修改器（替换面、加关键词、加数值、移除关键词、改变顺序等）
- 状态 Buff（如削弱/强化/催眠/石化）
- 条件的 `ConditionalBonus` 加成

关键词不是装饰文本，而是直接改变效果结算：

- 目标限制/扩展：`顺劈`、`沉降`、`远程`、`沉重`、`残酷`、`集中`
- 数值条件：`技巧`、`纪元`、`嗜血`、`违抗`、`注能`、`钢铁`、`血肉`、`彩虹`、`囤积`、`瘟疫`、`酸性`、`值守`、`疾速`、`时尚`、`齐备`、`效益`、`影响`
- 使用消耗/次数：`单次使用`（本场战斗后变空白）、`双次使用`、`四次使用`、`超越使用`、`强制`、`静滞`、`耗尽`
- 成长：`生长`（使用后本场战斗该面永久 +1）、`超越生长`、`潜长`、`生长长长长`、`衰萎`
- 状态触发：`毒素`、`再生`、`易伤`、`削弱`、`强化`、`石化`、`催眠`、`驱逐`
- 死亡/击杀触发：`狂暴`、`拯救`、`愧疚`、`邪恶`
- 复制关系：`复制`、`共享`、`废味`、`共呜`、`回声`、`拷贝`、`共振`

完整关键词清单及其基础描述由运行时导出见 `docs/game_rules/EFFECTS_AND_KEYWORDS.md`；实际结算以 `Keyword` 枚举和 `EntState`/`Profile` 逻辑为准。

### 4.5 法力、法术与战术

- 默认最大法力 `Snapshot.getMaxMana()` 为 **3**，可被全局/物品/特性修改
- 法力来源：
  - 骰面 `EffType.魔力`（按面值获得）
  - 关键词 `获取魔力`
  - 法术或特殊效果直接给法力
- 玩家回合结束 `endTurn(true)` 时法力会被截断到 `maxMana`
- **法术 `Spell`**：
  - 有基础费用 `cost`，实际费用经过 `Global.affectSpellCost` 修正
  - 条件：`snapshot.getSpellCost(spell) <= snapshot.getTotalMana()`
  - 施放会消耗法力，并触发 `onUseAbility` / `Personal.onSpendAbilityCost`
  - 每回合可重复使用，除非带 `单次施放` / `冷却`（`冷却` 关键词限制本回合使用次数）
- **战术 `Tactic`**：
  - 消耗已指定的英雄骰子/资源（`TacticCost`），不消耗法力
  - `Tactic.isUsable(snapshot)` 检查费用对应的骰子/资源是否可用
  - 使用后会消耗对应英雄骰子

---

## 5. 生物、英雄类型与物品

### 5.1 英雄

英雄由 `HeroType` 定义，包含：

- 颜色 `HeroCol`
- 等级 `level` / `tier`
- HP 和体型
- 6 个骰面 `EntSide`
- 固有 `Trait[]`（特性）
- 可选法术 `Spell`（部分英雄自带）
- 可能的特殊规则（禁止重复、生成英雄、替换等）

运行时导出的全部英雄与基础骰面见 `docs/game_rules/HEROES_AND_ITEMS.md`。注意：

- 英雄升级时 `Hero.levelUpTo()` 会替换 `entType`、骰面、特性和等级，但保留颜色；升级后英雄会重新计算被动全局效果
- 升级选项通常来自 `PhaseGeneratorLevelup`：从可升级英雄中随机生成 2 个左右的升阶选项，另附随机升阶/跳过选项（首次教学或特定模式除外）
- 升级是“替换”而不是叠加：旧英雄类型的基础骰面被新类型替换，但已装备物品会保留（并通过 `LevelEndPhase.unequipHero` 处理需要脱装的情况）

### 5.2 怪物

怪物由 `MonsterType` 定义：

- 体型（small/reg/big/huge）
- HP
- 最大同时出现数量 `max_in_fight`
- 骰面
- `Trait[]`（例如锁血、死亡召唤、反伤、免疫、后排等）
- 是否唯一（Boss/特殊单位）
- 出现区域 `Zone` 和稀有度

关卡生成时，`BattleTestUtils` 会：

- 用 `LevelTemplate` 从对应 `Zone` 的怪物池选初始种类
- 对随机组合跑 `BattleTest` 模拟，筛选玩家可胜利且掉血比例接近 **45%** 的配置（允许 ±8%，最低约 15% 掉血）
- 限制最多 8 个敌人（单体模板最多 12 个）
- 避免最近 2 关的怪物组合哈希重复
- Boss 关使用 `BossTemplateLibrary` 的固定 Boss 模板加随机修饰

### 5.3 物品

`Item` 是玩家可装备/持有的奖励，分为：

- 普通物品：给装备英雄增加/替换骰面、添加关键词、添加特性、改变属性、附加法术等
- 负面物品/诅咒物品：阶数为负，通常有代价但可能提供强力效果
- 特殊物品：例如药水、组件、可合成物品等

`Item` 通过 `ItBill`/`prs` 定义效果，常见操作包括：

- `AffectSides`：指定骰面位置（`SpecificSidesType`，如 Left/Right/Middle/Wings/LeftTwo 等）或按条件筛选骰面
- `ReplaceWith`、`AffectByIndex`、`FlatBonus`、`AddKeyword`、`RemoveKeyword`、`RemoveAllKeywords`
- `SwapSides`、`Flip`、`ReturnToInnate` 等改变骰面布局/恢复原始面
- 增加全局/个人特性（`Personal`）或 `Spell`
- 物品品质/阶数决定掉落池；`ItemLib` 负责按难度/关卡/全局词缀生成物品

物品的具体改写是运行时叠加的，`docs/game_rules/HEROES_AND_ITEMS.md` 只列基础名称/阶数；装备后的最终骰面必须调用游戏引擎的 `EntSideState` 计算。

### 5.4 词缀（Modifier）

`Modifier` 是局内词缀，按阶数分四类：

- 阶数 > 0：祝福 `Blessing`（绿色）
- 阶数 < 0：诅咒 `Curse`（紫色）
- 阶数 = 0：微调 `Tweak`（黄色）
- 特殊未评级：`Unrated`

每个 `Modifier` 包含一个或多个 `Global` 规则对象，影响：

- 骰面/装备/法术/法力/重掷次数
- 关卡总长度、奖励数量/品质、怪物池
- 战后阶段（事件、额外挑战、额外奖励）
- 战斗中的触发器（回合开始/结束、受到伤害、击杀等）

词缀在 `DungeonContext` 中持续存在；`onWinLevel` 会移除带 `GlobalTemporary` 的临时词缀；开局难度选择产生的词缀会贯穿整局。

---

## 6. 关卡生成、奖励与事件

详细阶段和事件清单见 [`GAME_PHASES_AND_EVENTS.md`](GAME_PHASES_AND_EVENTS.md)。这里只列主干：

### 6.1 战后阶段（LevelEndPhase）

战斗胜利后，`DungeonContext.addPhasesFromCurrentLevel()` 收集并压入 `LevelEndPhase` 的嵌套阶段：

- **标准奖励**（`offerStandardRewards`）：
  - 每个关卡 mod 20 = 0 时：英雄升级 `PhaseGeneratorLevelup`
  - 关卡 mod 20 = 1 且不是第 20 关时：物品奖励 `PhaseGeneratorStandardLoot`
- **随机事件**（`offerChanceEvents`）：`GlobalAddPhaseBag` 从 `EventUtils.makeEvents()` 中按概率和强度抽取，最多 4 个事件阶段，总强度目标约 0.7，并避免超过 0.3 的过冲
- **模式专属阶段**：`ContextConfig.getSpecificModeAddPhases()`
- 事件阶段在 UI 中可能同时展示为多个可选按钮，玩家可以按任意顺序处理（`LevelEndPanel` 管理嵌套阶段）；SND-Net 无头服务器把所有待处理选择展平成 `pendingChoices` 并逐项决策

常见事件/决策阶段类型（详见事件文档）：

- `ChoicePhase`：通用选择
- `TradePhase`：接受/拒绝交易
- `ChallengePhase`：接受/拒绝挑战
- `ItemCombinePhase`：物品合成/砸碎
- `PositionSwapPhase`：交换两个英雄位置
- `HeroChangePhase`：重掷/替换英雄
- `RandomRevealPhase`：展示随机结果
- `ModifierPick*`：选择祝福/诅咒/微调
- `ResetPhase` / `MessagePhase` 等

### 6.2 奖励与选项（Choosable）

关键抽象是 `Choosable`，用于所有奖励、事件选项和商店式选项：

- `LevelupHeroChoosable`：某个英雄升阶
- `Item`：物品
- `Modifier`：词缀
- `RandomTieredChoosable` / `RandomTieredChoosableRange`：随机生成指定阶数的物品/词缀/英雄/升级
- `OrChoosable`：多个选项中随机获得一个
- `ReplaceChoosable`：失去旧选项并替换为新选项（诅咒转化/旧物品替换）
- `SkipChoosable`：跳过
- `MissingnoChoosable`：占位/错误项（通常被过滤）

`ChoiceType` 决定选择规则：

- `Number`：必须选指定数量
- `UpToNumber`：最多选指定数量
- `PointBuy`：在总阶数预算内选择，至少大于阈值（`v > 0` 时总阶数不少于 `0.7*v`，`v < 0` 时不少于 `1.5*v`，且不超过 `v`）
- `Optional`：接受/拒绝二选一

### 6.3 事件（LEVEL_END_EVENT）

游戏实际存在大量事件型决策，且它们不只是“选一个英雄/物品”。完整分类与每个类的行为见事件文档；对 SND-Net 的关键结论：

- 事件阶段不能只归入 `LEVEL_END_HERO`/`LEVEL_END_ITEM`
- 事件选项可能是复合对象：交易、合成、交换、挑战、随机揭示、替换、点买
- 事件可能有“接受/拒绝”语义、多选语义、多步后续阶段
- 事件输入不能复用当前英雄/物品专用字段而不加扩展，需要通用的 `MetaOption/EventOption` 结构

---

## 7. 模式与变体（源码中可见）

除经典模式外，反编译代码还包含：

- 诅咒/祝福变体：`CurseMode`、`CurseModeHyper`、`CurseModeUltra`、`BlursedMode`、`BlurtraMode`、`BlyptraMode`
- 创意/自定义：`CustomMode`、`WishMode`、`PasteMode`
- 元模式：`FolderMode`、`RootFolder`、`BasicFolderMode`
- 普通模式变体：`InstantMode`、`DreamMode`、`LootMode`、`RaidMode`、`ShortcutMode`、`GenerateHeroesMode`、`AlternateHeroesMode`
- 夜间模式：`NightmareMode`（使用 Nightmare Zone，怪物倍率和特殊能力不同）
- 测试/调试：`DebugMode`、`BalanceMode`、`CustomFightMode` 等

SND-Net 当前主要训练的是经典普通/不公课程，不应把这些模式行为默认套用到当前环境；但它们可能通过 `Modifier` 或将来模式扩展影响输入字段。

---

## 8. 与 SND-Net 输入层相关的要点

从引擎语义映射到当前网络输入时，必须注意：

1. **英雄数值不是静态面板**：装备/词缀/Buff 会改写每个骰面最终 `EntSideState`，输入应以 `getCalculatedEffect()` 的结果为准，而不是 `HeroType` 基础面。
2. **Present 与 Future 双层信息**：
   - `future_*` 字段来自 `FightLog.Future` 快照
   - 敌方 `up_eff`、`tgt_hero`、`incoming` 也来自预测/命令队列
3. **死亡/复活跨战斗状态**：
   - 每场战斗开始 HP 重置（阵亡过则减半）
   - `Permadeath` 会真正删除英雄
   - 这些不是单纯战斗内 HP 变化，宏决策（升级/配装）需要考虑
4. **骰面/关键词/特质数量理论无硬上限**：
   - 固定宽度 `MAX_*` 会在极端词缀下静默截断
   - 层级归属应通过 ragged/segment 表示，而不是采样一个“当前最大值”
5. **事件阶段不是单一枚举**：
   - `LEVEL_END_EVENT` 内部有多个事件子类型和决策语义
   - 需要事件/选项通用 schema，而不是直接映射到 `LEVEL_END_HERO` 的选项字段
6. **随机性来源**：
   - 骰子重掷、随机奖励、事件选项生成、随机揭示都使用游戏 RNG
   - 当前训练/评估固定 seed 时需要保持环境种子与策略采样 RNG 分离
7. **平局与胜利判定**：
   - 战斗胜利条件是场上存活怪物数为 0（逃跑也视为不存活）
   - 失败条件是存活英雄数为 0
   - 某些敌人（例如蛋/桶）可能通过逃跑/非战斗逻辑处理

---

## 9. 待核实与维护建议

- 物品/英雄/怪物内容随游戏版本增长（当前导出：128 个英雄、470 个物品、191 个关键词），内容表应继续由 `scripts/export_game_rules.py` 从运行中游戏导出，不要手工抄写。
- `LEVEL_END_EVENT` 已同步加入 `HeadlessGymServer.getCurrentPhaseName()`、`snd_net/tokenizer.py`（7 维 `PHASES`）与 `snd_net/eval_replay.py`（`OPTION_PHASES` / `MACRO_PHASES`），并通过统一的 9 类 `Option` schema + 13 元组 AST 原语覆盖多选/点买 `ChoicePhase` 与 5 类事件阶段。
- `EventUtils.makeEvents()` 里的概率/关卡范围是当前版本实现，可能随版本改变；自动导出脚本目前未覆盖事件生成配置，后续可扩展 `game_rules` 命令导出事件权重。
- 具体判定公式（例如伤害优先级、条件关键词结算顺序）应以游戏运行结果为准；本文只描述静态源码可确认的主干规则。
