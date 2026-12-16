# Slice & Dice 阶段、奖励与事件系统详解

> 配套文档：[`GAME_MECHANICS.md`](GAME_MECHANICS.md)。
> 本文基于 `/home/thecatist/thecatist/snd` 反编译出的 `gameplay.phase.levelEndPhase.*`、`context.config.EventUtils`、`trigger.global.phase.addPhase.phaseGen.*` 等类整理。

---

## 1. 决策阶段总览

从无头服务和游戏状态机角度看，玩家会遇到的决策可以分成五类：

| 类别 | 典型游戏阶段 | 动作空间 | 频率 |
|---|---|---|---|
| 掷骰决策 | `ROLLING`（`PlayerRollingPhase`） | 逐英雄锁骰/重掷 + 停止 | 每回合多次 |
| 战斗动作 | `TARGETING`（`TargetingPhase`） | 使用骰子、施法、战术、结束回合 | 每回合多次 |
| 战斗结束奖励 | `LEVEL_END_HERO` / `LEVEL_END_ITEM` | 选择升级/物品/跳过 | 每关战后 |
| 配装决策 | `EQUIP_PHASE` | 把物品装到英雄/槽位/跳过 | 获得物品后 |
| 事件与元决策 | `LEVEL_END_EVENT` 等 | 选择/接受/拒绝/交易/合成/交换/挑战…… | 关卡之间，按随机事件出现 |

**重要结论**：`LEVEL_END_EVENT` 不是一个单一固定动作空间，而是包含多种 `Phase` 子类和多种 `Choosable` 组合的“宏观决策族”。

---

## 2. 战后阶段的组装方式

战斗胜利后：

```text
DungeonContext.onWinLevel()
  -> 若最后一关: RunEndPhase(victory)
  -> 否则 nextLevel() -> LevelEndPhase
       -> LevelEndPhase.activate()
          -> DungeonContext.addPhasesFromCurrentLevel(phases)
          -> LevelEndPanel 展示这些嵌套阶段
```

`DungeonContext.addPhasesFromCurrentLevel()`：

```text
对每个激活的 Global（来自 ContextConfig 模式全局 + 当前 Modifier 全局）：
  phases += global.getPhases(dungeonContext)
  global.affectPhasesPost(currentLevel, dungeonContext, phases)
```

模式全局由 `ContextConfig.getModeGlobals()` 构造：

- `GlobalContainerGameRules`
- `EventUtils.makeAddPhaseContainer(this)`
- 模式/难度专属全局

### 2.1 标准奖励的关卡条件

`EventUtils.makeAddPhaseContainer()` 中：

| 阶段 | 条件 | 生成器 |
|---|---|---|
| 英雄升级 | 每关 `level % 2 == 0`（`LevelRequirementMod(2, 0)`，且非第一关） | `PhaseGeneratorLevelup` |
| 物品奖励 | `level % 2 == 1` 且非第 20 关（`LevelRequirementAND(Mod(2,1), Not(Mod(20,1)))`） | `PhaseGeneratorStandardLoot` |
| 难度开局调整 | 仅第一关 | `PhaseGeneratorDifficulty` |
| 随机事件包 | `offerChanceEvents()` 且未锁定 `EVENTS_SIMPLE` | `GlobalAddPhaseBag(EventUtils.makeEvents(), 0.7)` |
| 模式专属阶段 | `getSpecificModeAddPhases()` | 各模式自定义 |

`LevelRequirementMod` 说明：`validFor()` 在第一关返回 false，因此升级/物品按**当前关号**的奇偶触发：

- 偶数关（2,4,...,18）：升级奖励
- 奇数关（3,5,...,19）：物品奖励；第 20 关不额外生成标准物品奖励（Boss 关结束即整局结束）

第一关的开局难度调整和模式初始化通过 `LevelRequirementFirst` 单独绑定。

### 2.2 升级奖励 `PhaseGeneratorLevelup`

1. 计算选项数：`levelupOptions = base 2 + Global.affectLevelupChoices`（可能被词缀修改）
2. 选出可升级英雄中**等级最低**的那一批；随机打乱后取前 `N` 个作为候选
   - 若可升级英雄数量不足 `N`，从其中随机重复取
   - 英雄顺序按队伍颜色顺序排序
3. 对每个候选英雄用 `HeroTypeUtils.getOption(...)` 生成对应的下一阶 `HeroType`
4. 生成 `LevelupHeroChoosable` 列表
5. 已进行过至少一次升级教学或候选列表为空时，额外追加：
   - 一个 `RandomTieredChoosable(最低队友等级+1, 1, Levelup)`（随机升阶）
   - 一个 `SkipChoosable`（跳过升级）
6. 返回 `SimpleChoicePhase`（单选项时通常可直接确认）

注意：升级是替换英雄原型，会替换骰面与特性；装备物品保留并重新参与结算。

### 2.3 物品奖励 `PhaseGeneratorStandardLoot`

调用 `DungeonContext.getLootForPreviousLevel()`：

- 根据当前关号（`getCurrentMod20LevelNumber()`）计算标准品质 `ItemLib.getStandardItemQualityFor(n)`
- 物品数量 = `2 + 1`（`getNumLootItems()` 基础 2，加 `Global.affectLootQuantity`，最终生成时包含最后一个随机奖励）
- 尝试生成不碰撞（`ItemLib.collides` 检查）的选项集合，最多尝试 10 次
- 失败则使用 failsafe 物品 `dead crow.tier...`
- 物品阶数还会被 `getLootBonusLevel()` 的全局词缀修正
- 结果包装为 `SimpleChoicePhase`，选项为具体 `Item` + 一个随机物品奖励（`ItemRewardUtils.getFinalReward`）

---

## 3. 事件随机包 `GlobalAddPhaseBag`

`EventUtils.makeEvents()` 定义候选事件；`GlobalAddPhaseBag(adds, 0.7)` 从候选池中按权重抽取一组事件。

### 3.1 抽取算法

`GlobalAddPhaseBag.attemptToGetActives()`：

- 目标总强度 `targetTotalStrength = 0.7`
- 最多取 **4** 个事件
- 逐个从剩余候选中按 `chance` 加权随机抽取
- 每个 `EventGenerator` 的有效强度：
  ```text
  strength = eventStrength * levelRequirement.getEventStrengthMultiplier(dc)
  ```
- 若累计强度超过 `0.7 + 0.3 = 1.0`，丢弃这次尝试重来（最多 50 次）
- `LevelRequirementHash` 额外使用 `takenLevels` 防止两个事件在同一关触发
- 一旦达到目标强度（>= 0.7）即停止；最多 4 个
- 找不到合法组合时返回空（某些局面可能没有随机事件）

### 3.2 事件触发条件

`LevelRequirementHash(min, max)`：

- 通过 `dc.seed` 和 `seedOffset` 计算一个确定性的挑战关卡：
  ```text
  level = min + tettHash(seed + offset, max - min)
  ```
- 只有当前关卡 `getCurrentMod20LevelNumber() == level` 时才有效
- 强度倍率随关卡变化（`CurseDistribution.getMultLevelRange` 与线性衰减平均）

因此随机事件并不是每关独立随机，而是**按局种子在指定关卡范围内预先确定触发关卡**；同一局重放时事件位置可复现。

### 3.3 事件池（当前反编译版本）

`EventUtils.makeEvents()` 按功能分成三个特性组（受 `Feature` 解锁状态控制）：

#### 简单事件（`EVENTS_SIMPLE`）

| 概率权重 | 强度 | 关卡范围 | 阶段生成器 | 含义 |
|---:|---:|---|---|---|
| 0.1 | 0.01 | 2–18 | `PhaseGeneratorPositionSwap` | 交换两个随机英雄位置 |
| 0.01 | 2.0 | 2–19 | `PhaseGeneratorModifierPick(3,1,2,true)` | 3 选 1 的 2 阶祝福/词缀，最后附随机项 |
| 1.0 | 0.2 | 2–19 | `PhaseGeneratorReroll(BASIC)` | 随机重掷一名英雄为随机基础英雄 |
| 0.4 | 0.15 | 2–18 | `PhaseGeneratorChallenge(Easy)` | 简单挑战 |
| 0.2 | 0.8 | 2–19 | `PhaseGeneratorTweakPick` | 可选微调词缀 |

#### 复杂事件（`EVENTS_COMPLEX`）

| 概率权重 | 强度 | 关卡范围 | 阶段生成器 | 含义 |
|---:|---:|---|---|---|
| 1.0 | 0.3 | 2–19 | `PhaseGeneratorReroll()` | 重掷随机英雄为随机基础或生成英雄 |
| 0.4 | 0.3 | 2–6 | `PhaseGeneratorChallenge(Standard)` | 标准挑战（早期） |
| 0.4 | 0.6 | 10–15 | `PhaseGeneratorChallenge(Standard)` | 标准挑战（中后期） |
| 0.4 | 0.8 | 8–19 | `ItemCombinePhase` | 合成/砸碎物品 |
| 0.1 | 0.15 | 2–19 | `TradePhase([RandomTieredChoosable(0,1,Modifier)])` | 接受/拒绝一个随机 0 阶词缀 |
| 0.3 | 0.3 | 2–3 | `TradePhase([RandomTieredChoosable(-1,1,Modifier), RandomTieredChoosable(1,4,Item)])` | 交易：负面词缀换 1 阶 4 个随机物品 |
| 0.2 | 0.2 | 3–20 | `TradePhase([RandomTieredChoosable(-1,1,Item), RandomTieredChoosable(4,1,Item)])` | 交易：1 阶随机物品换 4 阶随机物品 |

#### 怪异事件（`EVENTS_WEIRD`）

| 概率权重 | 强度 | 关卡范围 | 阶段生成器 | 含义 |
|---:|---:|---|---|---|
| 0.07 | 0.13 | 3–10 | `ChoicePhase(Optional, [OrChoosable(Random 4阶物品, Random -1阶物品)])` | 可选：随机获得 4 阶物品或 -1 阶物品之一 |
| 0.0001 | 0.8 | 3–20 | `TradePhase([Random 2阶英雄, RandomTieredChoosableRange(-6,-8,1,Modifier)])` | 极稀有交易：随机 2 阶英雄换 -6~-8 阶词缀 |
| 0.05 | 0.8 | 3–19 | `PhaseGeneratorTrade` | 生成总阶数约 0 的公平交易（多个祝福+诅咒） |

> 以上概率/范围是当前反编译版本的值，后续版本可能变化。若要做训练环境统计，应直接从运行中的 `EventUtils` 导出，而不是写死在推理代码里。

---

## 4. 各类事件/决策阶段的详细行为

### 4.1 `ChoicePhase`（通用选择）

核心类：`decisionPhase.choice.ChoicePhase`、`ChoiceType`、`choosable.*`

`ChoiceType.ChoiceStyle` 四种语义：

| 风格 | 约束 | 游戏行为 |
|---|---|---|
| `Number` | 必须选恰好 `v` 项 | 选满后立即确认；若只有 1 个选项且为 `Number` 会自动选中 |
| `UpToNumber` | 最多选 `v` 项，允许确认 | 有“确认”按钮；允许选 0 项（点击确认） |
| `PointBuy` | 所选选项的 `Tier` 总和 > 0 时至少 `0.7*v`，< 0 时至少 `1.5*v`，且 `<= v`，不能为空 | 显示总阶数计数器和确认按钮；累计超预算不可选 |
| `Optional` | 接受/拒绝 | 弹出 `ChoiceDialog`，接受即执行 `onChoose(options)`（可能全部选项），拒绝执行 `onReject`/结束 |

通用选项 `Choosable`：

| 类型 | 说明 | 典型来源 |
|---|---|---|
| `Item` | 具体物品 | 战利品、交易、挑战奖励 |
| `Modifier` | 祝福/诅咒/微调词缀 | 难度调整、微调事件、交易 |
| `LevelupHeroChoosable` | 对某个具体英雄进行一次升阶替换 | 升级奖励 |
| `RandomTieredChoosable` | 随机指定阶数的物品/词缀/英雄/升级，选中后才揭示 | 战利品保底、祝福事件、交易 |
| `RandomTieredChoosableRange` | 在阶数范围内随机 | 交易、祭坛 |
| `OrChoosable` | 选中后从内部列表随机选一个实际选项 | 怪异事件 |
| `ReplaceChoosable` | 先失去 `lose` 选项再获得 `gain` 选项 | 诅咒同源替换、旧物品替换 |
| `SkipChoosable` | 跳过 | 升级/可选奖励 |
| `AndChoosable` | 多个选项作为一个组合处理 | 特殊事件 |
| `EnumChoosable` | 枚举选项（如选择某类效果/颜色） | 特殊事件 |
| `MissingnoChoosable` | 缺失/占位项，通常视为不可用 | 错误处理/生成失败 |

`ChoicePhase.choose(list, confirmed)` 的行为要点：

- 调用 `choosable.onChoose(dungeonContext, index)` 执行获得效果
- 对未选中的选项调用 `onReject(dungeonContext)`
- `RandomTieredChoosable` 选中后在 `onChoose` 里生成实际选项并压入 `RandomRevealPhase`
- `Item` 选中后会进入物品分配/装备流程（`Item.onChoose` 通常交给配装界面/自动装备）
- 某些模式/选项会触发 `anticheeseReroll` 或特殊保存逻辑

### 4.2 `TradePhase`（交易/被诅咒的宝箱）

核心类：`decisionPhase.trade.TradePhase`

- 构造时持有一组 `gain: List<Choosable>`（玩家可选择接受或拒绝）
- 界面是 `ChoiceDialog("打开被诅咒的宝箱？", ..., AcceptDecline)`
- 接受：`ChoosableUtils.checkedOnChoose(gain, ctx, "trade")` 执行所有奖励
- 拒绝：什么都不发生
- 交易本身不做“失去”扣除；损失逻辑由放入 `gain` 列表中的 `RandomTieredChoosable(-tier, ...)`（负阶词缀/物品）等表达
- `PhaseGeneratorTrade` 会尝试生成总阶数约 0 的公平交易（多个正面+负面词缀，碰撞检查，最多 200 次尝试、最多 3 个元素）

### 4.3 `ChallengePhase`（挑战）

核心类：`decisionPhase.challenge.ChallengePhase`、`ChallengeType`、`ChallengeReward`

- `ChallengePhase.generate(difficulty, level, ctx)` 生成：
  - `ChallengeType`：额外怪物列表
  - `ChallengeReward`：挑战奖励物品列表
- 玩家通过 `ChoiceDialog(AcceptDecline)` 选择接受或拒绝
- 接受：
  1. 统计 `onChallenge(true)`
  2. `ChallengeType.activate(fightLog)`：把额外怪物加入当前关卡的 `monsterList`，重建战斗（`resetDueToFiddling`）
  3. `ChallengeReward.activate(fightLog)`：立即把奖励物品加入检查/获得流程（`checkedOnChoose`）
  4. 展示 `RandomRevealPhase` 让你看到奖励
- 拒绝：
  1. 统计 `onChallenge(false)`
  2. 对奖励调用 `onReject`
- 挑战类型：
  - `Easy`：从固定低阶怪物列表（流浆滴、老鼠、箭手、巨鸦蛋、龙蛋、幻象）中随机选一种，按关卡强度倍率复制若干只
  - `Standard`：按当前地区 `Zone.validMonsters` 随机组合 1–2 只，使其模拟强度落在 (4+n)*0.33 的约 1.2 倍范围内
- 奖励生成：按挑战强度 `rewardLevel ≈ power*0.33` 生成对应阶数的物品；标准挑战还有概率拆成多个低阶物品

### 4.4 `ItemCombinePhase`（铁砧/合成）

核心类：`decisionPhase.misc.ItemCombinePhase`

`CombineType` 两种：

| 类型 | 失去的物品 | 获得的奖励 |
|---|---|---|
| `ZeroToThreeToSingle`（“交易你的 0–3 阶物品？”） | 所有阶数在 0..3 的物品 | 1 个随机物品，阶数为 `floor((总阶数 + 物品数) * 0.5)` |
| `SecondHighestToTierThrees`（“砸碎这个物品？”） | 第二高（列表排序后倒数第二）且阶数 > 0 的物品；若只有 1 件则取该件 | `ceil((总阶数+2)/3)` 个 3 阶随机物品 |

- 界面是 AcceptDecline 确认对话框
- 接受：丢弃/移除失去的物品，`choosable.onChoose()` 获得随机奖励
- 拒绝：不损失任何物品，直接结束
- 构造不传类型时随机选择一种 `CombineType`

### 4.5 `PositionSwapPhase`（交换位置）

核心类：`decisionPhase.misc.PositionSwapPhase`

- `PhaseGeneratorPositionSwap` 在 `party.getHeroes().size()` 个英雄中随机选两个不同位置
- 界面询问“交换英雄 A 与英雄 B 的位置？（没有副作用）”
- 接受：`party.swapHeroes(ctx, a, b)` 并 `fightLog.resetDueToFiddling()`
- 拒绝：无变化
- 该阶段是纯排列操作，影响后续战斗中的相邻/前后排/顺劈/沉降等空间关系；不改变英雄属性

### 4.6 `HeroChangePhase`（英雄重掷/替换）

核心类：`decisionPhase.misc.HeroChangePhase`

- 由 `PhaseGeneratorReroll` 生成：
  - 随机挑选一个队伍英雄索引
  - 若生成时 `HeroRerollType == null`，随机从 `BASIC` / `GENERATED` 中选
  - `BASIC("重掷 Z 的职业")`：在英雄同颜色、同等级的普通英雄类型池中找一个不同的类型替换
  - `GENERATED("将 Z 替换为一位随机生成的英雄")`：用 `PipeHeroGenerated.generate(color, level)` 生成新英雄
- 界面询问是否替换该英雄
- 接受：替换 `hero.levelUpTo(...)`；如果替换导致旧装备不再适用/需要脱装，`LevelEndPhase.unequipHero` 处理并移除/退还相关物品；显示随机揭示
- 拒绝：无变化
- `HeroChangePhase` 本身不改变该英雄的等级/颜色，只替换职业原型

### 4.7 `RandomRevealPhase`（随机揭示）

核心类：`decisionPhase.reveal.RandomRevealPhase`

- 展示一组刚刚获得的 `Choosable`（可能是英雄类型、物品、词缀等）
- 唯一按钮确认 `onOk()`，关闭并保存
- 无策略决策，只是把“随机结果”从“选择时”延迟到“揭示时”展示
- 注意它对 RL step 的影响：随机揭示通常不需要动作，或服务器会将其视为等待确认的空动作；需要按无头服务实现处理

### 4.8 `ModifierPick` / `ModifierPickAdvanced` / `TweakPick`

核心类：`trigger.global.phase.addPhase.phaseGen.PhaseGeneratorModifierPick` 等

- 通用方式是生成 `ChoicePhase`：
  - `PhaseGeneratorModifierPick(numOptions, amt, tier, lastRandom, context)`：
    - 生成 `numOptions`（若 `lastRandom` 则少一个）个指定阶数附近的随机词缀
    - 若 `lastRandom` 追加一个 `RandomTieredChoosable(tier, amt, Modifier)`
    - 选项为 `ChoiceStyle.Number(amt)`（选择指定数量）
    - `Cursed` 上下文下，若同源词缀存在，会把部分选项替换成 `ReplaceChoosable(old, new)`（旧的被替换为新的）
  - `PhaseGeneratorModifierPickAdvanced(numOptions, totalValue, context)`：
    - 使用 `ChoiceStyle.PointBuy(totalValue)`，约束总阶数
  - `PhaseGeneratorTweakPick`：
    - 使用 `Optional` 的 `ChoicePhase`，生成 1 个 0 阶微调词缀（可拒绝）
- `PhaseGeneratorModifierPick(3, 1, 2, true, Difficulty_But_Midgame)`（简单事件中的 `blessTwo`）：
  - 3 个 2 阶左右词缀中选 1 个，最后追加 1 个随机词缀选项

### 4.9 其余阶段生成器

| 生成器 | 行为 |
|---|---|
| `PhaseGeneratorAltar` | 用 `TradePhase` 表达祭坛交易：失去队伍最顶部英雄类型对应的 `add.<hero>` 词缀，获得指定 `ChoosableType` 的随机阶数奖励 |
| `PhaseGeneratorChoosableOffer` | 抽象基类：生成 `ChoiceStyle.Optional` 的 `ChoicePhase`（可接受/拒绝一组 choosable） |
| `PhaseGeneratorLootSpecificTier` | 生成指定阶数掉落 |
| `PhaseGeneratorDifficulty` | 根据难度生成开局祝福/诅咒选择：普通/简单/困难通常单选项或点买；天灾/不公/凶残/地狱使用 `PointBuy` |
| `PhaseGeneratorTransformPhase` | 把内部生成器产生的阶段包装成 `TransformPhase`（延迟生成/条件转换） |
| `PhaseGeneratorHardcoded` | 直接返回预先构造好的 `Phase` 实例（事件池大量使用） |
| `SeqPhase` / `LinkedPhase` | 元阶段：顺序执行多个子阶段，或把前后两个阶段串起来 |
| `BooleanPhase` | 按条件选择两个阶段之一 |
| `PhaseGeneratorModifierPickAdvanced` | 点买词缀 |
| `PhaseGeneratorStandardLoot` / `Levelup` / `Trade` / `Challenge` / `Reroll` / `PositionSwap` | 见上文 |

---

## 5. 事件/奖励与阶段的状态变化

这些阶段对 `DungeonContext` / `Party` 的实际影响：

| 操作 | 影响的游戏状态 |
|---|---|
| 选择 `Item` | 物品加入队伍/装备英雄；后续 `Hero` 骰面结算、物品特性、法术、属性改变 |
| 选择 `Modifier` | `DungeonContext.addModifier()`；全局规则、怪物池、奖励品质、额外阶段、战斗触发器变化 |
| `LevelupHeroChoosable` | 英雄 `HeroType` 替换、骰面/特性/等级变化；旧物品可能被检查/卸下 |
| `HeroChangePhase` | 替换 `HeroType`；同样触发卸装/重新计算 |
| `TradePhase` 接受 | 执行 `gain` 中所有 choosable；负阶项施加诅咒/负面物品 |
| `ItemCombinePhase` 接受 | 丢弃指定物品，获得随机新物品 |
| `PositionSwapPhase` 接受 | 交换队伍英雄顺序（影响位置/相邻/前后排规则） |
| `ChallengePhase` 接受 | 当前关卡追加额外怪物并重建战斗；发放挑战奖励物品 |
| `PhaseGeneratorDifficulty` | 开局加入难度对应的祝福/诅咒/微调 |
| `ResetPhase` / `MessagePhase` | 重置/提示，不改变策略状态（具体实现可能含特殊规则） |

---

## 6. 在 SND-Net 中的落地实现与架构约定

1. **`LEVEL_END_EVENT` 已完整接入 7 阶段协议**
   - `snd_net/tokenizer.py` 的 `PHASES` 已扩展为 7 个阶段（新增 `LEVEL_END_EVENT`），`snd_net/eval_replay.py` 的 `OPTION_PHASES` 与 `MACRO_PHASES` 已同步收录。
   - `HeadlessBattleController.PendingDecision` 与 `HeadlessGymServer.getCurrentPhaseName()` 现精确区分英雄升阶（`LEVEL_END_HERO`）、标准物品掉落（`LEVEL_END_ITEM`）以及点买/多选/可选 `ChoicePhase` 与全部非 `ChoicePhase` 事件（`LEVEL_END_EVENT`）。

2. **统一的 9 类事件/奖励 Option Schema（模块化 $\mathbb{R}^d$ 加性编码）**
   - `TradePhase` / `Optional ChoicePhase` / `ChallengePhase` / `ItemCombinePhase` / `PositionSwapPhase` / `HeroChangePhase` 均编码为接受（`type=6`）与拒绝（`type=7`）选项，多选与 `PointBuy` 支持确认提交动作（`type=8`），并在 `global_vec` 中实时提供剩余可选次数 `picks_left` 与点买预算 `budget_left`。
   - 复合得失（含 `ReplaceChoosable` 失去旧词缀/物品并获得新项、`ItemCombinePhase` 失去背包物品合成新物品、`ChallengePhase` 追加额外怪物数量与总 HP）统一汇总进 11 维 `sub_counts` 与 13 元组 AST 触发器原语，双英雄换位通过 `(opt_hero_tok, opt_hero2_tok)` 双指针关联目标英雄。

3. **训练组织方式**
   - 所有事件与战斗、升级、配装共享同一个分表紧凑型 Entity Transformer 主干与 Macro/Micro 半马尔可夫 GAE 价值头。
   - 选项中的祝福、诅咒与稀有物品被动均拆解为游戏引擎 AST 原语并复用 `EffEncoder` 与 `kw_table()`，使低频事件具备零样本机制泛化能力。

4. **随机性与可复现性**
   - 事件触发关卡由 `seed` 通过 `tettHash` 决定；`HeroChangePhase` 已改为纯无头实现（不依赖 `DungeonScreen`），并在升级/重随时保留兼容的已穿戴装备。
