# SND-Net 网络输入层评估与奖励函数设计规范

本文档基于对 `/home/thecatist/thecatist/snd` 的实际逆向分析与无头控制实测结果编写，说明当前无头引擎的运行状况、神经网络输入层（Observation）的完整结构设计，以及基于游戏统计系统的奖励函数设计方案。

---

## 1. 无头控制实现现状（零动画开销验证）

已在 `/home/thecatist/thecatist/SND-Net/envs/` 中实现纯无头战斗控制器，**未修改原游戏任何文件**：
* [HeadlessBattleController.java](file:///home/thecatist/thecatist/SND-Net/envs/HeadlessBattleController.java)
* [HeadlessBattleTest.java](file:///home/thecatist/thecatist/SND-Net/envs/HeadlessBattleTest.java)
* [HeadlessRunTest.java](file:///home/thecatist/thecatist/SND-Net/envs/HeadlessRunTest.java)

### 已实现并实测通过的功能
1. **零动画/零物理等待**：
   * 绕过 `Die.roll()` 的 Bullet 3D 物理抛掷与 `SlidingToMiddle` 动画，改用 `die.setSide(sideIdx)` + `die.setState(Die.DieState.Stopped)` 瞬间完成骰子落面。
   * 绕过 `DamagePhase` 的 `Tann.delay(0.1f, ...)` 延时，直接调用 `fl.enemyTurn()` + `fl.instantCatchup()` + `fl.resetTurn(true)` 推进回合。
2. **完整战斗动作控制**：
   * 敌人掷骰与意图生成（`futureCommands` -> `Future` 快照预计伤害）。
   * 玩家初始掷骰与 2 次锁骰重掷（`rerollHeroes(boolean[] lockMask)`）。
   * 骰子执行：**攻击（`伤害`）、格挡（`格挡`）、治疗（`治疗`/`治疗与格挡`）、产魔（`魔力`）**，自动过滤 `EffType.空白` 无效面。
   * 魔法/技能施放：通过 `SpellUtils.getAvailableSpells(present)`、`present.isAbilityAvailable(ab)`、`Spell.canCast(present)` 与 `present.getAbilityCost(sp)` 精确校验合法性后执行。
3. **完整 1~20 关战后升阶/选装与 `Modifier` 预留**：
   * 通过 `ctx.onWinLevel()`、`ctx.addPhasesFromCurrentLevel()` 以及对 `TransformPhase` 的递归解包，实现战后英雄升阶（`ChoicePhase`）和物品奖励选择与自动穿戴。
   * 预留 `getActiveModifiers()` / `addModifier()` 接口；第一阶段普通模式（`Difficulty.普通`）中 `activeModifiers` 为空（`0`），后续不公模式直接复用。
4. **实测吞吐性能**：
   * 单场战斗基准（200 场，[HeadlessBattleTest.java](file:///home/thecatist/thecatist/SND-Net/envs/HeadlessBattleTest.java)）：`4552` 步耗时 `1874 ms`，**`2429.0 steps/sec`（`106.7 battles/sec`）**，随机策略第 1 关胜率 `63.5%`。
   * 完整多关流程（20 局，[HeadlessRunTest.java](file:///home/thecatist/thecatist/SND-Net/envs/HeadlessRunTest.java)）：共战斗 `64` 场、完成 `44` 次战后升阶/选装决策，耗时 `1037 ms`。

---

## 1.1 骰子面价值评估用于“物品初始权重”的合理性实测评估

在 `HeadlessBattleController` 中已实现 `evaluateItemEquipDelta(Hero, Item)`：通过无副作用地临时试穿物品并用 `new EntState(hero, null, globals)` 重新结算 6 个骰子面，计算装备前后 `EntSide.getValueFromEffect()` 的总分差值 $\Delta \text{Tier}$。

* **合理的部分（为什么值得用作初始先验）**：
  * 对直接加点数或替换空白/弱面的装备，该指标能准确区分“装给谁收益最大”。例如实测中`箭矢`装在`战士`上为 `+4.03`，装在`盗贼`上仅 `+0.37`；`箭袋`装在`无赖`上为 `+3.80`，装在`战士`上仅 `+0.30`。在训练第 0 步能有效避免随机乱装。
* **不合理/有局限的部分（为什么只能做可学习的初始权重，不能写死）**：
  1. **纯 `Trait` 物品算不出面差值**：如`记忆`等不直接改写骰面的物品，$\Delta \text{Tier} = 0$（目前已补充 `0.1 * item.getTier()` 的微弱兜底）。
  2. **复杂机制/词条替换会被低估为负分**：实测显示，部分 Tier 1 正面物品（如`玩偶` `-4.40`、`咒术笔记` `-2.82`、`蝴蝶刀` `-1.00`）因替换了高白值基础面，在静态面估值公式下反而得出**负差值**，因为该公式无法理解关键词联动和法术协同。
* **结论**：将该机制作为**初始冷启动先验偏置（Initial Prior）是合理的**，但必须在后续 PPO 训练中允许神经网络自由修正甚至推翻它。

---

## 2. 网络输入层（Observation）完整评估与设计

由于游戏存在**队伍人数不固定（如棺材/双子）**、**物品动态修改骰子面**、**Buff/特质叠加**以及**跨实体指向**，输入层必须采用 **Entity Transformer（变长实体表 + 子实体池化）** 结构，而不是固定维度的一维向量。

### 2.1 实体表总览（Main Tokens）

| 实体类型 | 数量 | 作用 |
| :--- | :--- | :--- |
| **`GLOBAL` Token** | 固定 `1` 个 | 承载全局局势、当前阶段、魔力与重掷次数；最终输出挂载 Value/Win/Aux 头 |
| **`HERO` Tokens** | 变长 $N_H$（通常 5，兼容 1~8+） | 存活/阵亡英雄状态，池化了各自的 6 个骰子面、特质与 Buff |
| **`MONSTER` Tokens** | 变长 $N_M$ | 场上敌人状态、当前掷出的骰子面及预计攻击目标 |
| **`ABILITY` Tokens** | 变长 $N_A$ | 当前可用的法术（Spells）与战术（Tactics） |
| **`OPTION` Tokens** | 变长 $N_O$（仅战外） | 战后升阶英雄选项、待选物品、诅咒/祝福选项 |
| **`ACTION` Rows** | 变长 $N_{\text{act}}$ | 每一条合法动作（含 `(source_idx, target_idx)` 指针）与 `act_mask` |

*(注：所有可能无上限增长的数值字段在送入网络前统一做 `symlog(x) = sign(x) * log1p(|x|)` 缩放；空白面占位值 `-999` 统一置 `0`。)*

---

### 2.2 各 Token 详细特征字段（均已对应游戏引擎真实 API）

#### A. `GLOBAL` Token
* **关卡进度**：`ctx.getCurrentLevelNumber()`、`ctx.getTotalLength()`、进度比例 `level / total`、是否 Boss 战（`ctx.isBossFight()`）。
* **当前阶段（One-Hot `Kind`）**：`ROLLING`（掷骰锁骰阶段）/ `TARGETING`（出骰与施法阶段）/ `LEVEL_END_HERO`（战后升阶）/ `LEVEL_END_ITEM`（战后选装）。
* **回合与资源**：`present.getTurn()`、剩余重掷次数 `rerollsRemaining`（0/1/2）、当前魔力 `present.getTotalMana()`、魔力上限 `present.getMaxMana()`。
* **全局词缀（`Modifier` / `Global`）**：`ctx.getCurrentModifiers()` 作为全局子实体池化进 `GLOBAL` Token。

#### B. `HERO` Token（每个英雄 1 行）
* **基础生存（来自 `Present` 与 `Future` 双快照）**：
  * 当前 HP / MaxHP 及其比例（`hs.getHp()`, `hs.getMaxHp()`）
  * 当前护盾 `hs.getShields()`
  * **预计受击与濒死预警**（来自 `Future` 快照）：`futureHs.getIncomingDamage()`、`futureHs.getHp()`、**`futureHs.isDead()`（本回合结束后是否即将阵亡——可直接辅助触发 Rescue/拯救 类特质与免死/护盾救援决策）**，以及是否有即将到来的 Buff（`hasIncomingBuffs()`）
  * 中毒层数/预计毒伤 `hs.getPoisonDamageTaken()`、Buff 数量 `hs.numBuffs()`
  * 英雄颜色 `HeroCol`（One-Hot）、体型 `EntSize`（`small` / `reg` / `big` / `huge` One-Hot）、等级/Tier、是否阵亡 `hs.isDead()`（是否永久死亡作为英雄身上的一项 `Trait` 特性，由下面的 `Trait / Buff` 子实体池化统一传入，无需额外单独硬编码）
* **行动与骰子状态**：
  * 本回合是否已使用骰子（`usedHeroesThisTurn`）
  * 骰子状态（是否锁定 `DieState.Locked`）
  * **当前朝上骰子面索引**（`die.getSideIndex()`，0~5）
* **子实体池化（Kids -> 汇入对应 `HERO` Token）**：
  1. **6 个结算后的骰子面（`EntSideState`）**：直接读取 `side.getCalculatedEffect()`，编码为：
     * `EffType`（20 种枚举：伤害、格挡、治疗、治疗与格挡、魔力、空白、状态效果、击杀、重掷、召唤等）
     * `symlog(eff.getValue())`（空白面置 `0`）
     * `eff.getKeywords()` 的 Multi-Hot 向量（如顺劈、毒、生长、超越、刷新等）
     * `is_current_up` 标记（是否为当前掷出的那一面）
  2. **英雄特性与当前 Buff（`Trait` / `Buff`）**：作为子实体池化进英雄向量。

#### C. `MONSTER` Token（每个敌人 1 行）
* **基础生存**：怪物类型 ID（+ 静态特征先验）、**体型 `EntSize`（`small` / `reg` / `big` / `huge` 4 维 One-Hot）**、当前 HP / MaxHP 及其比例、护盾 `getShields()`、毒伤 `getPoisonDamageTaken()`、是否已逃跑/死亡。
* **特殊血条与免疫机制（直接调 `EntState` 原生接口）**：
  * `ms.immuneToDamage(false)`（当前是否物理/骰子伤害免疫）
  * `ms.immuneToDamage(true)`（当前是否法术伤害免疫 / 魔免）
  * `ms.getMinTriggerPipHp()`（下一个锁血/阶段血条阈值，如 Boss 阶段线或特殊血格边界）
  * `ms.getActivePersonals()` 作为子实体池化进 `MONSTER` Token（自动覆盖板岩“每次最多掉 1 血”、反伤、闪避等全部特殊规则，无需手写 `if/else`）
* **当前意图（来自 `Future` 与 `Die`）**：
  * 本回合掷出的具体骰子面 `EntSideState`（同上：`EffType + symlog(value) + keywords`）
  * 意图指向的目标英雄索引（通过关系指针或边特征连接到对应 `HERO` Token，让网络一眼看出“野猪这回合要撞谁”）。

#### D. `ABILITY` Token（每个可用法术/战术 1 行）
* 法术 ID / 效果拆解（`EffType + symlog(value) + keywords`）
* 当前魔力消耗 `present.getAbilityCost(ab)`
* 是否可施放标志 `canCast`（魔力是否足够）

#### E. `ACTION` Rows（动作空间与掩码）
1. **掷骰阶段（`ROLLING`）**：输出长度为 $N_H$ 的 `Multi-Binary` 锁定掩码（决定锁住哪几颗英雄骰子重掷其余）+ 1 个“直接确认停止重掷”动作。
2. **出骰/施法阶段（`TARGETING`）**：每条合法动作带指针 `(source_tok_idx, target_tok_idx)`，包含：
   * 使用英雄 $i$ 的当前骰子面 -> 指向合法目标 $j$（或 `untargeted`）
   * 施放法术 $k$ -> 指向合法目标 $j$（或 `untargeted`）
   * `END_TURN`（结束本回合）
   * 所有非法或补齐空行在 Softmax 前掩码为 `-inf`。

---

## 3. 基于通关统计数据的奖励函数设计

在 `HeadlessBattleTest` 中，我们从 `DungeonStatManager` 实测提取了游戏内置的统计维度，可分为四类：

| 类别 | 游戏内置统计量 | 在 RL 奖励中的角色 |
| :--- | :--- | :--- |
| **进度与胜负** | `TotalBattleWinsStat`、`FurthestReachedStat`、`ModeWinStat`、`TotalLossesStat` | **核心奖励主干**（唯一鼓励推进与赢下游戏） |
| **击杀与阵亡** | `KillsStat` / `TotalKillsStat`、`HeroDeath` / `TotalDeathsStat` | **强局内事件奖励/惩罚**（击杀加分、英雄阵亡扣分） |
| **战损与有效操作** | `DamageTakenStat`、`BlockedStat`（有效格挡）、`HealingStat`（非溢出治疗）、实际伤害 | **带单场上限与退火的微小稠密助推项** + 血量势能塑形 |
| **中间资源与效率** | `SpellsCastStat`、获取魔力、`TurnsTakenStat`、`CrossesRolledStat` | **原则上不直接奖励（防双重计费与刷无限）**，仅作诊断监控 |

### 3.1 为什么“实际成功格挡 / 非溢出治疗 / 伤害”可以加，但必须设上限并退火？
* **早期助推价值**：只奖励“实际抵挡了即将到来的伤害（Effective Block）”、“非溢出治疗（实际恢复的 HP）”和“对敌人造成的伤害”，能在训练最早期给 AI 极清晰的局部梯度（知道打怪、挡致命伤、奶残血是好事），大幅加快前几万步的冷启动速度。
* **为什么必须防“刷无限”与“双重计费”**：
  1. 游戏存在“生长+超越”、“顺劈+刷新”等无限循环机制，或者“敌人打一下、我奶一口”的拖延循环。如果过程奖励不封顶，AI 仍可能卡在残局刷分。
  2. **魔力（Mana）的特殊性**：魔力是中间货币，最终会转化为法术的伤害、格挡或治疗。如果“产魔”和“法术效果”同时给分，属于**双重计费**，可能诱导 AI 优先产魔空转而非直接斩杀。因此**建议不直接奖励获取魔力**（仅在冷启动期如有必要给极小系数并严格封顶，中后期清零）。

### 3.2 推荐的奖励函数公式（兼顾冷启动推进动力与防溢出）

每一步转移 $s_t \xrightarrow{a_t} s_{t+1}$ 的总奖励：
$$r_t = r^{\text{prog}}_t + r^{\text{event}}_t + r^{\text{dense}}_t + r^{\text{hp}}_t + r^{\text{term}}_t + r^{\text{step}}_t$$

1. **推进奖励 $r^{\text{prog}}_t$**（核心主干）：
   * 赢下普通战斗：`+0.05`
   * 赢下 Boss 关（第 4/8/12/16/20 关）：`+0.15`
2. **局内关键事件 $r^{\text{event}}_t$**（强推荐，且按规则与体型动态区分）：
   * **击杀/驱逐敌人（按体型 `EntSize` 加权，防召唤刷分）**：每击杀或吓跑（`isFled()`，如劫匪因邻位溢出 > 2 逃跑）1 个敌人，按其 `ent.getSize()` 给分（**仅对开局初始敌人计分，或以初始敌人分值总和作为单场硬上限，后召唤的小怪不额外产分**）：
     * `small`（小型）：`+0.005`
     * `reg`（常规）：`+0.015`
     * `big`（大型）：`+0.03`
     * `huge`（巨型 / Boss）：`+0.06`
   * **英雄阵亡**（区分普通半血复活 vs 永久死亡）：
     * **普通情况（下场半血复活）**：轻量惩罚 `-0.015` / 人（体现本场少一颗骰子与下场半血起步的代价，同时保留“必要时卖掉残血队友强杀 Boss”的战术空间）。
     * **永久死亡情况（英雄身上持有永久死亡 `Trait`，无论是模式/诅咒自带还是物品赋予）**：重度惩罚 `-0.12` / 人（反映不可逆的永久减员损失）。
3. **局内稠密助推项 $r^{\text{dense}}_t$**（小系数 + 单场封顶 + 可选后期退火 $\alpha \in [1 \to 0]$）：
   * **造成有效伤害**：`+0.002 * effective_damage`（仅计算实际扣减的敌方 HP，不奖励普通溢出伤害，避免 AI 把高伤浪费在 1 血怪上；若溢出触发了劫匪逃跑，由上面的“击杀/驱逐敌人 `+0.015`”直接覆盖其收益）
   * **实际成功格挡**：`+0.002 * effective_blocked`（仅计算实际抵消掉 `incomingDamage` 的部分，空套盾不给分）
   * **非溢出有效治疗**：`+0.002 * effective_healed`（仅计算实际恢复的 HP，满血空奶不给分；若触发“溢出治疗转伤害”，该部分已自动计入 `damage_dealt`）
   * **获取魔力**：**默认 `0.0`**（靠法术本身的伤害/格挡/击杀自然体现价值，避免双重计费）
   * **防溢出硬约束**：单场战斗内 $r^{\text{dense}}$ 的累计总和**硬性封顶**（例如上限 `+0.03`，严格低于直接赢下战斗的 `+0.05`），确保 AI 永远不会为了刷过程分而放弃速胜。
4. **局内血量势能塑形 $r^{\text{hp}}_t$**（**仅在单场战斗内部生效**，不跨战斗结转）：
   * **游戏机制约束**：与《杀戮尖塔》不同，本游戏中**存活的残血英雄在下一场战斗会自动回满血**（1 血过关与满血过关在下一场开局等价，唯一跨关惩罚是阵亡英雄半血复活或永久死亡）。
   * 因此，血量势能函数 $\Phi(s) = c_{\text{hp}} \cdot \frac{1}{N_H} \sum_{i=1}^{N_H} \frac{\max(\text{hp}_i, 0)}{\text{max\_hp}_i}$ **只在单场战斗内部使用，且战斗结束时 $\Phi(\text{BATTLE\_END}) = 0$**（不在跨战斗回满血时产生虚假势能差）。这样 AI 不会为了“把幸存者奶回满血”而拖延斩杀，只专注“保人不死 + 赢下战斗”。
5. **终局奖励 $r^{\text{term}}_t$**：
   * 整局通关（`ModeWinStat`）：`+1.0`
   * 全员阵亡（Loss）或 **触发步数/回合硬上限（防无限流死循环）**：`-0.2`
6. **时间与死循环兜底 $r^{\text{step}}_t$**：
   * 单回合动作超过安全阈值（如 64 步）强制结束回合；单场战斗超过 50 回合直接判负；每步加极微小时间惩罚（如 `-0.0002`）迫使 AI 用最短路径斩杀。

### 3.3 辅助监督头（Auxiliary Targets）
利用游戏统计数据同时训练辅助预测头，大幅加速 Transformer 表征收敛（**移除不适用于本游戏的 `hp_post` 幸存残血头**）：
* `pwin_logit`：预测整局是否通关（`0/1`）
* `levels_left`：预测距离通关/失败还能推进几关
* `non_perma_death_rate`：预测当前战斗结束时**非永久死亡英雄的阵亡率**（直接对应下场半血复活的战损代价；存活英雄下场自动回满血，故不再监督 `hp_post`）
