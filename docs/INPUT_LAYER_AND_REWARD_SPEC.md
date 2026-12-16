# SND-Net 网络输入层架构与奖励函数规范

本文档记录 SND-Net 当前已落地的无头仿真协议、**分表紧凑型实体 Transformer 输入层（Type-Segmented Entity Transformer Input Layer）**、**游戏引擎 AST 原语分解机制**，以及强化学习奖励与辅助监督头实现规范。

---

## 1. 无头控制与全阶段状态机现状

无头控制器与 NDJSON 服务端位于 [envs/](file:///home/thecatist/catist_treasures/SND-Net/envs)（**未修改原游戏任何文件**）：
- [HeadlessBattleController.java](file:///home/thecatist/catist_treasures/SND-Net/envs/HeadlessBattleController.java)
- [HeadlessGymServer.java](file:///home/thecatist/catist_treasures/SND-Net/envs/HeadlessGymServer.java)
- [LiveAdvisorLauncher.java](file:///home/thecatist/catist_treasures/SND-Net/envs/LiveAdvisorLauncher.java) / [LivePlayLauncher.java](file:///home/thecatist/catist_treasures/SND-Net/envs/LivePlayLauncher.java)
- [HeadlessBattleTest.java](file:///home/thecatist/catist_treasures/SND-Net/envs/HeadlessBattleTest.java) / [HeadlessRunTest.java](file:///home/thecatist/catist_treasures/SND-Net/envs/HeadlessRunTest.java) / [DifferentialTest.java](file:///home/thecatist/catist_treasures/SND-Net/envs/DifferentialTest.java)

### 已落地能力
1. **零动画/零物理等待**：跳过 Bullet 3D 骰子物理与 `DamagePhase` 延时，单核吞吐稳定在 **`2100+ steps/sec`（`100+ battles/sec`）**。
2. **全 7 类游戏阶段闭环（`PHASES`）**：
   - `ROLLING`：掷骰、自动锁定判定（`Sticky`/`AutoLock` -> `can_reroll=0`）、锁骰重掷与停骰决策。
   - `TARGETING`：出骰、施放法术/战术、结束回合，附带**完整复刻 `FightLog.addCommand`（含 `preEnact`、`lockSave`、`onRescue` 拯救/邪恶、`onKill` 狂暴/愧疚）的 1 步原生快照差分预览 `act_preview`**（经 [DifferentialTest.java](file:///home/thecatist/catist_treasures/SND-Net/envs/DifferentialTest.java) 逐动作严格对齐校验）。
   - `PARTY_SELECT`：开局队伍布局选择（导出队伍颜色构成直方图与初始英雄面板）。
   - `LEVEL_END_HERO`：英雄升阶选择（修复 `LevelupHeroChoosable` 的 `optIdx` 传入、被替换英雄指针 `hero_idx` 与**保留原装备后的真实 6 面升级预览**）。
   - `LEVEL_END_ITEM`：物品奖励选择（支持单选、多选与跳过）。
   - `LEVEL_END_EVENT`：完整覆盖多选/点买 `ChoicePhase`（`UpToNumber`、不公/诅咒模式 `PointBuy`、`Optional`）以及非 `ChoicePhase` 事件阶段（`TradePhase` 祭坛/交易、`ChallengePhase` 额外怪物挑战、`ItemCombinePhase` 铁砧合成、`PositionSwapPhase` 英雄换位、`HeroChangePhase` 英雄重随）。
   - `EQUIP_PHASE`：战前逐英雄配装（保护 `ForceEquip` 诅咒绑定装备不被卸下，并向选项导出 `evaluateEquipChangedSides` 穿戴后实际改变的骰面预览）。
3. **战外干净面板与下关怪物 6 面情报预览**：
   - 所有战外阶段（含课程跳关 Step 0 的 `LEVEL_END_*` 与 `EQUIP_PHASE`）统一基于 `Party` 干净 `EntState` 序列化全队英雄（绝不出现空列表 `[]` 或残留上场战斗尸体状态），并同时导出下一场战斗敌人的完整 6 面骰子分布预览（`up_eff: null`）。

---

## 2. 分表紧凑型输入层与游戏引擎原语设计

### 2.1 设计原则：消除宽稀疏矩阵、重复特征与 Hash 碰撞

早期输入层曾将所有子表按主序列总长 `[T, ...]` 补齐、拼接 `845` 维宽稀疏选项向量，并对 `Personal`（特质/Buff/装备被动）与 `Modifier`（全局祝福/诅咒）采用 `hashCode() % 512` 编码。重构后的输入层（[tokenizer.py](file:///home/thecatist/catist_treasures/SND-Net/snd_net/tokenizer.py) + [model.py](file:///home/thecatist/catist_treasures/SND-Net/snd_net/model.py)）遵循四项原则：

1. **按类型分表紧凑存储（Type-Segmented Compact Tensors）**：
   - `Heroes [N_H]`、`Monsters [N_M]`、`Abilities [N_A]`、`Options [N_O]` 各自独立成表，不再分配 `[T, ...]` 80%+ 全零行。
   - 战斗阶段 `N_O = 0` 时，整个 `Option` 编码器直接跳过（**0 内存、0 FLOPs**）；已阵亡/逃跑且未被任何动作引用的怪物在主序列 `tok_mask` 中直接置 `False`，移出 $O(T^2)$ 自注意力计算，同时彻底清零尸体残留 HP/护盾/意图（`up_eff: null -> PAD=0`）。
2. **游戏引擎 AST 原语分解替代 Hash ID**：
   - 彻底移除 `trait_emb (513×d/2)` 与 `mod_emb (513×d)`，消除全部 `AffectSides` 碰撞到同一 ID、低频诅咒/物品零样本失明的问题。
   - 所有 `Personal` 与 `Global`/`Modifier` 在 Java 端递归拆解为 **13 元组引擎原语**，由共享 `TriggerEncoder` 编码，并**直接复用 `EffEncoder` 与 `kw_table()`**。
   - 全部 191 个 `Keyword` 通过 Java 导出的 10 维引擎原语表 `kw_specs` 做**无偏线性子空间合成（`bias=False`）+ 小方差自由残差（`std=0.01`）**，初始化第 0 步即可令稀有长尾词条（如`四次使用`、`如三`、`超越生长`）与同机制高频词条在余弦空间自然聚类。
3. **空间槽位显式建模（`slot_emb` + `rel_pos`）**：
   - 针对游戏内的 `Top` / `Bot` / `Mid` / `顺劈（Cleave）` / 相邻与前后排（`backRow`）空间拓扑，为英雄和怪物引入离散纵向槽位嵌入 `slot_emb (1..16)` 与归一化相对位置 `rel_pos`，替代对槽位盲目的纯无序集合假设。
4. **特征正交去重与角色标签加性组合**：
   - 移除 `side_proj` 内破坏重掷对称性的 `up_flag_emb` 与动作头 `act_scorer` 中重复拼接的第 3 份 `src_face_feat`；将 `ab_proj`（原 `4*d` 稀疏拼接）与 `opt_detail_in`（原 `845` 维稀疏拼接）改为 $\mathbb{R}^d$ 内的角色标签加性组合，**输入层参数量精简 ~45%**（`rtx4060` 预设下输入层从 `~1.71M` 降至 `957k`，总参数 `3.26M`；`cpu_test` 总参数 `1.24M`）。

---

### 2.2 13 元组 AST 触发器原语规范（`TriggerEncoder`）

Java 端 `HeadlessGymServer.decomposePersonal` / `decomposeGlobal` / `decomposeModifier` 递归解包 `AffectSides`、`LinkedPersonal`、`MonsterPassive`、`OnHit`、`StartOfTurn`、`GlobalHeroes`、`GlobalMonsters`、`GlobalTurnRequirement` 等包装器（并过滤 `skipNetAndIcon()` 纯 UI 占位特质），输出如下 13 维整数元组：

| 槽位 | 字段名 | 取值范围 | 语义说明 |
| ---: | :--- | :--- | :--- |
| 0 | `scope` | `1..8` | 作用范围：`1=SELF`, `2=ALLY_HEROES`, `3=ENEMY_MONSTERS`, `4=ALL_ENTITIES`, `5=HERO_FILTERED`, `6=MONSTER_FILTERED`, `7=EVERY_NTH`, `8=GLOBAL_RULE` |
| 1 | `filter_arg` | 整数 | 范围过滤参数（如等级、槽位、每第 $N$ 个实体） |
| 2 | `when` | `1..12` | 触发时机：`1=PASSIVE_SIDE`, `2=PASSIVE_STAT`, `3=START_COMBAT`, `4=START_TURN`, `5=END_TURN`, `6=AFTER_USE_DIE`, `7=AFTER_USE_ABILITY`, `8=ON_HIT_TAKEN`, `9=ON_DEATH`, `10=ON_KILL_OR_RESCUE`, `11=ON_HEAL_OR_SHIELD`, `12=CAMPAIGN_META` |
| 3 | `cond` | `0..10` | 触发条件：`0=ALWAYS`, `1=SPECIFIC_SIDES`, `2=HAS_EFF_TYPE`, `3=KEYWORD_COND`, `4=PIP_COND`, `5=HP_COND`, `6=SHIELD_COND`, `7=TURN_COND`, `8=POS_COND`, `9=COUNT_COND`, `10=OTHER_COND`（Python 侧偏移 `+1`，保留 `0=PAD`） |
| 4 | `side_bits` | `0..63` | 6-bit 骰面掩码（指示作用于 `0..5` 哪几个骰面） |
| 5 | `op` | `1..28` | 原子操作码：`1=ENACT_EFF`, `2=FLAT_BONUS`, `3=ADD_KEYWORD`, `4=REMOVE_KEYWORDS`, `5=REPLACE_SIDE`, `6=CHANGE_EFF_TYPE`, `7=MULT_BONUS`, `8=SET_VALUE`, `9=GRANT_ABILITY`, `10=MAX_HP_DELTA`, `11=INCOMING_BONUS`, `12=SHIELD_HEAL_BONUS`, `13=POISON_MOD`, `14=IMMUNITY`, `15=MAX_HP_CAP_OR_PIP`, `16=REGEN`, `17=DODGE`, `18=STAT_RULE`, `19=BACK_ROW`, `20=KEEP_RESOURCE`, `21=AUTO_LOCK`, `22=STOP_RESURRECT`, `23=DEATH_PENALTY_MOD`, `24=MANA_CAP_DELTA`, `25=REROLL_DELTA`, `26=SPELL_COST_DELTA`, `27=MONSTER_COUNT_OR_SUMMON`, `28=LOOT_OR_LEVEL_RULE` |
| 6 | `val` | 整数 | 原子操作主数值（点数加成、血量增减、上限阈值等） |
| 7 | `turns` | `>= 0` | 剩余持续回合数（`0` 表示永久被动，`>0` 表示临时 Buff/Debuff） |
| 8..11 | `eff_t/v/fr/tgt` | 1-based / int | 内嵌 `Eff` 效果原语（`eff_t=0` 表示无内嵌效果；非零时直接送入共享 `EffEncoder`） |
| 12 | `kw_id` | `0..num_kw` | 关联的 `Keyword` 1-based ID（`0` 表示无；直接查共享 `EffEncoder.kw_table()`） |

---

### 2.3 各分表详细特征字段

所有连续/整数标量统一采用线性截断归一化 `norm_lin(x, scale, lo, hi)`，保留小整数精确可加减性。

#### A. `GLOBAL` Token（`NUM_GLOBAL_SCALARS = 26` + 变长 AST 词缀原语 `global_mod_*`）
- `[0..3]`：当前关卡 `level/20`、总关卡 `total/20`、进度比 `level/total`、`is_boss`。
- `[4..10]`：连续 7 维 `phase` One-Hot（`ROLLING`, `TARGETING`, `LEVEL_END_HERO`, `LEVEL_END_ITEM`, `PARTY_SELECT`, `EQUIP_PHASE`, `LEVEL_END_EVENT`；未知阶段名显式抛出 `ValueError`，不再静默映射为 `TARGETING`）。
- `[11..16]`：回合数 `turn`、剩余重掷 `rerolls/2`、当前魔力 `mana`、魔力上限 `max_mana`、回合末预计阵亡人数 `num_future_dead/5`、团灭预警 `future_wipe`（已移除冗余 `any_future_dead`）。
- `[17..20]`：**本回合行动历史**——已用骰子数 `dice_used`（支撑`序列`/`连锁`/`首发`/`第六`）、已施法数 `spells_used`（支撑`集聚`）、`has_last_pip` 与上一动作点数 `last_pip`（支撑`仿效`/`回响`/`既视感`）。
- `[21..25]`：**事件/点买控制上下文**——`is_multi_or_pointbuy`、`is_event_offer`、剩余可选数 `picks_left`、剩余点买预算 `budget_left`、`in_battle` 标志。

#### B. `HERO` Table（`[N_H, ...]`，`NUM_HERO_SCALARS = 32`）
- **离散嵌入**：颜色 `hero_col`、体型 `hero_size`、纵向槽位 `hero_slot (1..16)`。
- **生存与双快照特征**：`hp`、`max_hp`、`hp_ratio`、`shields`、`poison`、`incoming`、**有符号 `future_hp`（`lo = -30.0`，完整保留过量致死缺口以便精确计算救援所需盾/奶量）**、`future_dead`、`in_buffs`、`buffs`、`regen`、`in_poison`、`future_buffs_d`。
- **行动、重掷与跨战斗状态**：`tier`、`dead`、`used`、`locked`、**`can_reroll`（区分 `AutoLock`/`黏着` 不可重掷骰）**、`is_equip_target`、`open_slots`、`eq_cnt`、`eq_tier`、`has_forced`、`is_perma`（永死标记）、`died_penalty`（曾阵亡半血惩罚）、`cantrip_up`（当前朝上面是否含`戏法`）、`stunned`、`dodge`、`keep_shields`、`back_row`、`cleansable`、连续相对槽位 `rel_pos`。
- **6 个固有骰面（`h_sides_proj [N_H, 6, d]`）**：共享 `_encode_sides`（`EffEncoder` + `side_pos_emb(0..5)` + 石化/耗竭/虚弱可恢复原面 `orig_t/orig_v`，无原面时 `orig_t=-1 -> PAD=0`），经非空掩码 **Mean + Max 双池化**汇入英雄特征；战斗内寸活英雄的当前朝上面 `hero_up_eff` 通过独立 `hero_up_proj` 注入。
- **特质与 Buff**：`hero_trig_* [N_H, max_tr_H, ...]` 经共享 `TriggerEncoder`（Python 侧动态变长 ragged padding + Mean/Max 池化；Java 侧保留防御性安全上限：单实体最多导出 256 条原语、AST 递归深度上限 6）。

#### C. `MONSTER` Table（`[N_M, ...]`，`NUM_MONSTER_SCALARS = 16`）
- **离散嵌入**：体型 `mon_size`、纵向槽位 `mon_slot (1..16)`。
- **去重后正交标量**：`hp`、`max_hp`、`hp_ratio`、`shields`、`poison`、`dead`、`back_row`、`stunned`、`imm_phys`、`imm_spell`、`trig_pip`、`summon_cnt`、`summon_hp`、`summon_sz`、`is_reinforcement`、`rel_pos`（已移除可由意图/目标线性推出的冗余 `total_dmg`、`threatens_lethal`、`hp - trig_pip`）。
- **当前意图 + 完整 6 面分布 + 目标指针**：
  - `mon_up_*`：当前掷出意图（阵亡/逃跑或战前预览时严格为 `null -> PAD=0`，绝无假伤害意图）。
  - **`mon_sides_* [N_M, 6, ...]`**：复用与英雄完全相同的 `_encode_sides` + `_pool_sides`，赋予网络评估敌方下回合掷骰威胁分布及战前针对性选装/配装的能力。
  - `mon_tgt_toks [N_M, 6]`：直接索引 `h_tok` 聚合受击英雄表征。
  - `mon_trig_* [N_M, 12, ...]`：怪物被动与 Buff 的 AST 原语池化。

#### D. `ABILITY` Table（`[N_A, ...]`，`NUM_ABILITY_SCALARS = 18`）
- **正交标量**：魔力消耗 `cost`、`can_cast`、`is_tactic`（已移除共线项 `1 - is_tactic`）、消耗骰子英雄数 `len(cost_heroes)/5`、**本回合已使用次数 `used_turn`**（支撑`枯竭`/`引导`/`单次施放`）、以及 `13` 维战术骰面需求向量。
- **角色标签加性效果组合**：主效果 `eff` 与存在时的 `or_f`、`or_t`、`bonus` 通过 `ab_role_emb(3, d)` 在 $\mathbb{R}^d$ 内加性融合，并聚合 `cost_heroes` 的当前朝上面表征。

#### E. `OPTION` Table（`[N_O, ...]`，`NUM_OPTION_SCALARS = 27`，战斗阶段 `N_O = 0`）
- **统一 9 类选项 One-Hot（`[0..8]`）**：
  `0=HERO_UPGRADE`, `1=ITEM_REWARD`, `2=MODIFIER_CHOICE`, `3=OTHER_CHOOSABLE`, `4=PARTY_LAYOUT`, `5=EQUIP_BAG_ITEM`, `6=EVENT_ACCEPT`, `7=EVENT_DECLINE`, `8=CHOICE_CONFIRM`。
- **通用代价/收益标量（`[9..26]`）**：`tier`、`slot_idx`、`is_potion`、`mod_tier`、`max_hp`（或升级/穿戴 $\Delta\text{MaxHP}$）、`has_sides`、`has_ability`，以及 **11 维 `sub_counts`**（物品得失数/阶数和、诅咒数/阶数和、祝福数/阶数和、英雄/颜色计数、随机标志、`Or` 标志、挑战额外怪物数量与总血量；已移除与动作头重复的 `prior`）。
- **模块化 $\mathbb{R}^d$ 加性子编码**：按需叠加关联英雄 `opt_hero_tok`（升阶被替换英雄 / 最佳试穿英雄 / 换位英雄 A）、第二关联英雄 `opt_hero2_tok`（`PositionSwapPhase` 英雄 B）、装备改面掩码与目标原面 `opt_mod_side_mask`、候选/改后 6 面池化 `opt_sides_*`、AST 触发器原语 `opt_trig_*`（同时覆盖物品被动与祝福/诅咒原语）、关键词 `opt_kw` 与附带技能 `opt_ab_*`。

---

## 3. 奖励函数与辅助监督头（与代码严格对齐）

单步奖励由 `HeadlessGymServer.computeStepBattleReward` 与关卡结算共同构成：

| 奖励项 | 当前实现数值 | 说明 |
| :--- | :--- | :--- |
| 每步时间惩罚 | `-0.0002` | 配装阶段（`EQUIP_PHASE`）为 `0.0` |
| 有效伤害 | `+0.001 * effDmg` | 仅统计实际扣减的敌方 HP |
| 有效格挡 + 非溢出治疗 | `+0.003 * (effBlock + effHeal)` | 仅统计抵消即将受击或恢复真实缺失 HP 的部分 |
| 当步阻止未来阵亡 | `+0.015 * effSave` | 当步使 `Future` 快照中即将阵亡的存活英雄数减少 |
| 单场稠密助推上限 | `DENSE_BATTLE_CAP = 0.05` | 严防刷盾/刷奶死循环 |
| 击杀/驱逐敌人（按体型） | `small +0.005 / reg +0.015 / big +0.03 / huge +0.06` | 受开局初始敌人总分池 `remainingKillCap` 硬封顶，召唤小怪不额外刷分 |
| 英雄阵亡惩罚 | 普通 `-0.06` / 永死 `-0.18` | 区分下关半血复活与不可逆永久减员 |
| 战内血量势能差分 | `0.02 * (mean_hp_ratio' - mean_hp_ratio)` | 仅在单场战斗内部逐步计算，跨战斗自动归零 |
| 战斗胜利推进 | 普通 `0.08 + 0.010 * level`；Boss `0.30 + 0.018 * level` | 随关卡深度递增的核心推进奖励 |
| 整局 / 课程目标胜利 | `+5.0` | 第 20 关通关或课程目标 Boss 胜利 |
| 战败 / 50 回合上限判负 | `-0.5` | 全灭或触发 `MAX_TURNS_PER_BATTLE = 50` |

### 辅助监督头（Auxiliary Heads）
1. `pwin_logit`（`0.1 * BCE`）：预测当前局/课程段最终胜率。
2. `levels_left`（`0.05 * MSE`）：预测剩余可推进关卡比例（`/ 20.0`）。
3. `non_perma_death`（`0.1 * MSE`）：预测当前战斗结束时的非永死英雄阵亡率。
4. `side_val_pred`（`0.05 * MSE`）：在有效存活英雄的非空骰面掩码 `hero_valid_mask & hero_alive_mask & hero_sides_nonblank`（形状 `[B, max_H, 6]`，排除阵亡英雄与空白/石化/耗竭/已用面）上拟合引擎静态骰面估值 `hero_sides_base_val`，加速共享骰面表征 `h_sides_proj` 收敛。
