# SND-Net 技术栈与系统设计

本文档说明 SND-Net 当前实际使用的技术、模块边界、数据流、训练算法与工程约定，并记录代码核对后发现的已知问题。内容以仓库当前实现为准，不以设计草案或旧版本文档为准。

---

## 1. 项目定位

SND-Net 是一个针对 Java/libGDX 回合制骰子 Roguelike（*Slice & Dice*）的无头强化学习智能体。

核心目标：

- 用 **分表紧凑型 Entity Transformer + 游戏引擎 AST 原语编码器** 处理变长实体集合（英雄、怪物、法术、战后与事件选项），消除宽稀疏张量与 Hash ID 碰撞。
- 用 **PPO + 双尺度 GAE** 同时学习战斗内操作（4 步期望 DP 掷骰锁骰、出骰、施法、结束回合）和全阶段战外决策（选队伍、升级、选物品、多选/点买诅咒祝福、随机事件、战前配装）。
- 用 Java 无头服务端提供高吞吐、可复现的游戏环境，Python 侧只负责观测编码、模型推理、PPO 更新与训练编排。
- 保留人类可读复盘、固定 seed 评估、实机建议/实机游玩等工程能力。

---

## 2. 总体架构

```mermaid
flowchart LR
  game["Slice & Dice<br/>Java + libGDX 资源"]
  controller["HeadlessBattleController<br/>无头战斗/奖励/配装"]
  gym["HeadlessGymServer<br/>NDJSON IPC 服务"]
  env["SNDGymEnv<br/>Python 子进程客户端"]
  tok["tokenizer.py<br/>Obs -> EncodedObs -> batch"]
  model["model.py<br/>Entity Transformer + PPO heads"]
  train["train_ppo.py<br/>rollout / GAE / PPO / checkpoint"]
  ckpt[("checkpoints<br/>.pt")]
  logs[("logs<br/>.jsonl")]
  replays[("replays<br/>.md")]

  game --> controller
  controller --> gym
  gym -->|"stdin/stdout<br/>一行一个 JSON"| env
  env --> train
  train --> tok
  tok --> model
  model --> train
  train --> ckpt
  train --> logs
  train --> replays
```

关键分工：

| 层 | 主要文件 | 职责 |
| :--- | :--- | :--- |
| 游戏逻辑层 | `envs/HeadlessBattleController.java` | 直接驱动游戏内部 `DungeonContext`、`FightLog`、`Snapshot`、`EntState`、`SaveState`，绕过渲染/动画 |
| 环境协议层 | `envs/HeadlessGymServer.java` | 将游戏状态序列化为 JSON 观测；执行动作；计算奖励；维护课程/快照/配装状态 |
| Python 环境客户端 | `snd_net/env.py` | 启动 Java 子进程；发送 NDJSON 命令；异常时重启 JVM |
| 观测编码层 | `snd_net/tokenizer.py` | 将 JSON 观测编码为定长/变长张量；动作行、掩码、实体指针 |
| 模型层 | `snd_net/model.py` | EffEncoder、FiLM Transformer、掷骰头、动作指针头、价值/辅助头 |
| 训练层 | `snd_net/train_ppo.py` | 多环境并行采样、Macro/Micro GAE、PPO-Clip、辅助损失、课程/重试/快照、checkpoint |
| 评估/复盘层 | `snd_net/eval_replay.py` | 固定 seed 贪心评估、人类可读战报、训练中轨迹复盘 |
| 实机层 | `snd_net/live_advisor.py`、`snd_net/play_live.py`、`envs/LiveAdvisorLauncher.java`、`envs/LivePlayLauncher.java` | 在真实游戏窗口中显示建议或让 AI 操作；HUD 字体渲染 |

---

## 3. 游戏侧技术

### 3.1 Java / libGDX 无头化

- 运行时：**JDK 17+**，仓库约定使用 **JDK 21**。
- 游戏本体：Java + libGDX，资源位于 `SND_GAME_DIR`（默认 `/home/thecatist/thecatist/snd`）。
- `HeadlessBattleController.initOnce()` 使用 libGDX Headless backend，并构造无纹理的 atlas 占位对象，使游戏逻辑可在无窗口环境运行。
- 通过反射访问游戏内部字段/方法，例如 `TransformPhase.makePhase`、`ChoicePhase.choiceType`、`FightLog.futureCommands`、`Personal` 数值字段。
- 通过 `Die.setSide()` + `Die.setState(Stopped)` 跳过 3D 掷骰动画；通过 `FightLog.enemyTurn()`、`instantCatchup()`、`resetTurn(true)` 跳过伤害阶段延时。

### 3.2 游戏内核心数据结构

| 类型 | 用途 |
| :--- | :--- |
| `DungeonContext` | 整局进度、队伍、背包、当前关卡、统计 |
| `FightLog` | 战斗命令日志与快照时间线 |
| `Snapshot` | 某一时刻的完整战斗状态（Present/Future） |
| `EntState` | 单个实体的状态（HP、护盾、Buff、骰面、意图等） |
| `EntSideState` | 单个骰面的结算后效果 |
| `SaveState` | 可序列化的整局/战前快照，用于重试与固定场景 |
| `Personal` | 被动/特性/Buff 的通用触发单元 |

### 3.3 Gym 协议

`HeadlessGymServer` 从 stdin 读取一行一个 JSON，向 stdout 写一行一个 JSON；启动时把 `System.out` 重定向到 `System.err`，避免游戏日志污染协议。

主要命令：

| 命令 | 作用 |
| :--- | :--- |
| `hello` | 返回效果/关键词/颜色/体型枚举维度及 191 个关键词的 10 维引擎原语拆解表 `kw_specs` |
| `reset` | 新开一局；支持 `seed`、`difficulty`、`curriculum_start_level` |
| `reset_snapshot` | 从 `SaveState` 字符串恢复 |
| `step` | 执行 `ROLLING`、`TARGETING`、`LEVEL_END_HERO`、`LEVEL_END_ITEM`、`LEVEL_END_EVENT`、`EQUIP_PHASE`、`PARTY_SELECT` 动作 |
| `get_loadout_obs` | 返回候选配装对应的观测（当前未实际启用） |
| `select_loadout` | 应用候选配装（当前未实际启用） |
| `loadout_summary` | 返回当前队伍配装摘要 |
| `trace_labels` | 返回人类可读名称、动作描述、Paste 码 |
| `game_rules` | 导出关卡/地区/敌人/英雄/物品/词表 |
| `quit` | 关闭服务端 |

每个 Python 环境对应一个 Java 进程；多环境通过 `ThreadPoolExecutor` 并行推进，阻塞在管道读取时释放 GIL。

---

## 4. 观测与特征工程

### 4.1 分表紧凑实体协议（Type-Segmented Tensors）

主注意力序列仍由变长 `tok_type [T]` 与 `tok_mask [T]` 索引，但底层特征**按实体类型独立分表存储**（`Heroes [N_H]`、`Monsters [N_M]`、`Abilities [N_A]`、`Options [N_O]`），彻底消除了旧版 `[T, ...]` 80%+ 全零补齐矩阵：

| `tok_type` | 类型 | 分表维度 | 说明 |
| ---: | :--- | :--- | :--- |
| 0 | `PAD` | — | 批处理对齐补齐位（`tok_mask=False`） |
| 1 | `GLOBAL` | `[1]` | 关卡、7 维阶段 One-Hot、魔力、重掷、本回合历史（`dice_used`/`spells_used`/`last_pip`）、点买/多选状态与全局词缀 AST 原语 |
| 2 | `HERO` | `[N_H]` | 英雄双快照生存状态、空间槽位 `slot`、6 个固有骰面（Mean+Max 池化）、朝上面、特质/Buff 的 13 元组 AST 原语 |
| 3 | `MONSTER` | `[N_M]` | 怪物生存/免疫/空间槽位、当前意图、**完整 6 面威胁分布**、目标英雄指针、被动 AST 原语（阵亡且无动作引用的尸体在 `tok_mask` 中置 `False`） |
| 4 | `ABILITY` | `[N_A]` | 可用法术/战术、本回合使用次数 `used_turn`、角色标签加性融合的 `Or`/`Bonus` 分支、战术消耗英雄 |
| 5 | `OPTION` | `[N_O]` | 升级/选装/配装/选队伍/点买/事件选项（战斗阶段 `N_O = 0`，整个 `Option` 编码器直接跳过） |

动作不是主序列 token，而是独立的动作行 `[A]`：

- `(act_src_tok, act_tgt_tok, act_tgt_toks)` 指针；
- `act_kind`（出骰/施法/结束回合/选奖励或事件/选队伍/穿戴装备/跳到下一英雄）；
- `act_preview`（完整复刻 `FightLog.addCommand` 含 `onRescue`/`onKill` 副作用的 16 维 1 步快照差分预览）；
- `act_prior`（仅在动作头注入一次的静态面差值与专家先验，避免在 `opt_scalars` 中双重计费）；
- `act_mask`（非法动作在 softmax 前置 `-inf`）。

### 4.2 标量与原语规模

| 常量 | 当前值 | 说明 |
| :--- | ---: | :--- |
| `PHASES` | 7 | `ROLLING`, `TARGETING`, `LEVEL_END_HERO`, `LEVEL_END_ITEM`, `PARTY_SELECT`, `EQUIP_PHASE`, `LEVEL_END_EVENT` |
| `NUM_GLOBAL_SCALARS` | 26 | 含 7 阶段 One-Hot、回合历史与多选/点买预算特征 |
| `NUM_HERO_SCALARS` | 32 | 含 `can_reroll`、`is_perma`、`died_penalty`、`eq_cnt/tier`、有符号 `future_hp`、`rel_pos` |
| `NUM_MONSTER_SCALARS` | 16 | 去重后的正交生存/免疫/召唤/槽位标量 |
| `NUM_ABILITY_SCALARS` | 18 | 5 维基础消耗/状态（含 `used_turn`，移除共线项）+ 13 维战术骰面需求 |
| `NUM_OPTION_SCALARS` | 27 | 9 类选项 One-Hot + 7 维属性 + 11 维 `sub_counts`（含挑战额外怪物数/血量） |
| `NUM_ACT_PREVIEW` | 16 | 1 步快照差分预览 |
| `NUM_TRIG_IDS` / `NUM_TRIG_VALS` | 8 / 5 | 13 元组引擎 AST 触发器原语拆分为 8 个离散 ID + 6-bit 骰面掩码 + 5 个连续值 |
| `MAX_SIDES` / `MAX_SLOTS` | 6 / 16 | 引擎固有骰面数与纵向空间槽位容量（`kw`/`traits`/`mods`/`cost_heroes`/`act_tgts`/`mon_tgts` 在 Python 侧采用动态 ragged padding；Java 侧 AST 展开保留防御性上限 `256` 原语与递归 `depth <= 6`） |

数值归一化使用线性截断 `norm_lin(x, scale, lo, hi)`，保留小整数精确等距与可加减性；`future_hp` 允许负值下界 `lo = -30.0` 以保留过量致死缺口。

### 4.3 游戏引擎原语分解与子实体池化

- **共享骰面编码与 Mean+Max 池化（`_encode_sides` + `_pool_sides`）**：英雄 6 面、怪物 6 面与选项候选/改后 6 面共用同一套无偏面编码器（`EffEncoder` + `side_pos_emb` + 可恢复原面 `orig_t/orig_v`，移除了会污染重掷期望对称性的 `up_flag_emb`），对有效骰面做掩码均值 + 最大值双池化；战斗中存活英雄的当前朝上面 `hero_up_eff` 单独通过 `hero_up_proj` 注入。
- **共享 AST 触发器编码器（`TriggerEncoder`）**：将英雄/怪物/选项特质与全局 `Modifier` 统一拆解为 `(scope, when, cond, op, side_mask, vals, embedded_eff, kw_id)` 原语，内嵌效果与关键词直接复用 `self.eff_enc` 与 `self.eff_enc.kw_table()`，做掩码 Mean+Max 池化，彻底替代旧版 512 桶 Hash ID 嵌入。
- **角色标签加性组合**：`Ability` 的 `or_f`/`or_t`/`bonus` 分支通过 `ab_role_emb(3, d)` 在 $\mathbb{R}^d$ 内按需相加；`Option` 的关联英雄（支持双英雄换位 `opt_hero_tok`/`opt_hero2_tok`）、改面掩码、候选骰面、AST 原语、关键词与附带技能均在 $\mathbb{R}^d$ 内按需加性融合后过 `opt_fuse`。

### 4.4 批处理

`collate_obs()` 将 `EncodedObs` 按各分表当前 batch 实际最大长度独立补齐：

- 主序列补齐到 `max_T`；
- 各实体分表分别补齐到 `max_H`、`max_M`、`max_Ab`、`max_O`（当纯战斗 batch 中无选项时 `max_O = 0`，生成 0 字节空张量并跳过 `Option` 分支），附带 `*_valid_mask`；
- 掷骰掩码同时提供 `hero_alive_mask` 与 `hero_reroll_mask`（排除阵亡及 `AutoLock`/`黏着` 不可重掷英雄）。

---

## 5. 模型架构

### 5.1 规模预设与参数量

| 预设 | `d_model` | `n_layers` | `n_heads` | `d_ff` | 输入层参数 | 主干参数 | 输出头参数 | 总参数量 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_test` | 128 | 3 | 4 | 512 | 444,368 | 694,144 | 102,414 | **1,240,926** |
| `rtx4060` | 192 | 4 | 6 | 768 | 956,856 | 2,076,288 | 227,342 | **3,260,486** |

相比旧版宽稀疏拼接与 Hash 嵌入架构，输入层参数量减少约 **45%**，且所有嵌入表采用小方差初始化（`std=0.02`，关键词自由残差 `std=0.01`）。

### 5.2 `EffEncoder` 与 `TriggerEncoder`

- `EffEncoder`：
  - 将 191 个 `Keyword` 按 10 维引擎原语（条件、加成类型、加成数值、目标约束、允许类型、双重触发、`meta1/2`、施加词条、分组）经过**无偏置线性映射 `kw_meta_proj (bias=False)`** 与小残差 `kw_res_emb` 相加，使未充分训练的长尾关键词在零样本状态下即具备精确的机制几何相似性；
  - 输出严格乘以 `(eff_t > 0)` 掩码，确保任何空效果/缺失面（`eff_t = 0`）输出精确零向量。
- `TriggerEncoder`：编码 13 元组 AST 原语，仅对 `trig_mask & (eff_t > 0)` 的扁平活跃条目按需调用 `EffEncoder`，兼顾完整表达力与高吞吐。

### 5.3 空间感知 FiLM 条件 Transformer

`TransformerBlock`：

1. Pre-Norm Self-Attention（通过 `key_padding_mask=~tok_mask` 屏蔽补齐位与无关阵亡怪物）；
2. 残差；
3. 用全局 token `g` 生成 `gamma/beta` 做 FiLM 调制；
4. FFN + 残差。

序列本身不加序列下标位置编码，而是在英雄与怪物特征中注入真实的纵向棋盘槽位嵌入 `slot_emb`，兼顾集合排列等变性与 `Top`/`Bot`/`顺劈`/`相邻` 空间几何。

### 5.4 输出头

| 头 | 输入 | 输出/用途 |
| :--- | :--- | :--- |
| `face_scorer` + 4 步 DP Rolling 头 | `(h_feats, h_sides_proj)` + `hero_sides_base_val` | 计算逐面价值 $Q(h, s)$ 与 $1\text{--}4$ 步最优停时重掷期望 $V_1..V_4$，生成一致的 `lock_logits` 与基于 `hero_reroll_mask` 的 `stop_logit`（附零初始化残差头） |
| `act_scorer` | `(src_feat, tgt_feat, kind_feat, act_preview)` | 每个合法动作的 logit（已去除重复的 `src_face_feat`）；加 `item_prior_alpha * act_prior` |
| `value_head` | 全局 token | 状态价值 `V(s)` |
| `pwin_head` | 全局 token | 胜率 logit（辅助） |
| `levels_left_head` | 全局 token | 可推进关卡数（辅助） |
| `non_perma_death_head` | 全局 token | 非永久死亡阵亡率（辅助，sigmoid） |
| `side_val_aux_head` | `h_sides_proj [B, max_H, 6, d]` | 在 `hero_valid_mask & hero_alive_mask & hero_sides_nonblank` 上拟合静态骰面估值 `hero_sides_base_val`（辅助） |

---

## 6. 强化学习算法

### 6.1 PPO-Clip

- Actor-Critic，策略梯度使用 PPO-Clip；
- 非掷骰动作使用 `Categorical`；
- 掷骰阶段拆成两类因子：
  - 停骰：`Bernoulli(stop_logit)`；
  - 每英雄锁骰：`Bernoulli(lock_logit)`。
- 旧策略对数概率在 rollout 时记录；更新时按 minibatch 重算新对数概率；
- 动作掩码在 logits 阶段完成，非法动作概率为 0。

### 6.2 损失

| 损失 | 系数/形式 |
| :--- | :--- |
| 策略损失 | PPO-Clip，`clip=0.2`，按停骰/锁骰/普通动作的有效因子数归一化 |
| 价值损失 | `0.5 * MSE(V, return)` |
| 熵正则 | 普通步 `0.01`，宏观步 `0.03` |
| 胜率辅助 | `0.1 * BCEWithLogits(pwin_logit, target_win)` |
| 关卡辅助 | `0.05 * MSE(levels_left, target_levels_left)` |
| 阵亡率辅助 | `0.1 * MSE(non_perma_death, target_npd)` |
| 梯度裁剪 | `clip_grad_norm_(..., 1.0)` |

### 6.3 双尺度 GAE

`compute_macro_micro_gae()` 按环境分别计算：

- **Micro 流**：战斗内 `TARGETING`/`ROLLING` 决策，标准 GAE；
- **Macro 流**：`PARTY_SELECT`、`LEVEL_END_*`、`EQUIP_PHASE`，把中间战斗的奖励按真实决策距离折现后接到下一个宏观决策；
- 终止步（`done=True`）重置两条流；
- rollout 截断用最后状态的 `V` bootstrap；
- 优势按 macro/micro 两个组分别标准化，`return = advantage + value`。

### 6.4 奖励实现

战斗内单步奖励（`HeadlessGymServer.computeStepBattleReward`）：

| 项 | 数值 |
| :--- | :--- |
| 每步时间惩罚 | `-0.0002`（配装阶段除外） |
| 有效伤害 | `0.001 * damage` |
| 有效格挡/治疗 | `0.003 * (block + heal)` |
| 当步阻止未来阵亡 | `0.015 * saved` |
| 战斗内稠密奖励总上限 | `0.05` |
| 击杀/驱逐（按体型） | `small 0.005 / reg 0.015 / big 0.03 / huge 0.06`，受开局敌人分值池封顶 |
| 英雄阵亡 | 普通 `-0.06`，永久 `-0.18` |
| HP 势能 | `0.02 * mean(hp/max_hp)` 的逐步差分 |
| 战斗胜利 | 普通 `0.08 + 0.010 * level`；Boss `0.30 + 0.018 * level` |
| 整局胜利 | `+5.0` |
| 失败/回合上限 | `-0.5` |
| 课程目标关胜利 | 额外 `+5.0` 并结束该局 |

硬限制：

- 单回合最多 64 个动作，超过后强制结束回合；
- 单场战斗最多 50 回合，超过判负；
- 战前快照用于一次重试与高危关卡快照池。

### 6.5 训练循环

1. 多环境并行 rollout：主线程批量前向，线程池并行推进 Java 环境；
2. 每步记录 `StepRecord`（观测、动作、旧 log-prob、价值、奖励、done、episode/battle id、辅助目标）；
3. 按环境分别做 GAE；
4. 打乱样本，按 minibatch 做 PPO + 辅助损失更新；
5. 周期保存 checkpoint、生成复盘、写 JSONL 日志；
6. 支持 `--resume`、`--auto-resume`、`--fresh`。

### 6.6 课程、重试与快照池

- `--curriculum-levels` 只接受 `4n-1` 关卡；脚本自动赢下更早关卡，模型负责目标关战前升级/选装/配装、目标关战斗与下一关 Boss；
- 课程模式下课程目标关胜利即结束该局，并计入 `curriculum_stats`；
- 普通模式下，战败可按 `--retry-on-death-prob` 从战前快照原地重试一次；
- 高危关卡快照进入 `failure_pool`，按 `--snapshot-mix-prob` 在普通重置时混入；
- 快照局与 fresh 局分别统计，避免把快照通关当成完整新局能力。

### 6.7 可选调整（Tweak）

`SND_SKIP_OPTIONAL_TWEAKS` 默认开启：普通模式中的可选调整（仅有 Modifier 与 skip 的 Optional ChoicePhase）会被自动拒绝，不进入模型动作空间。设置 `SND_SKIP_OPTIONAL_TWEAKS=0` 可恢复为模型选择。

---

## 7. 训练入口与数据布局

### 7.1 常用命令

```bash
# 编译无头服务端
javac -encoding UTF-8 -cp "$SND_GAME_DIR" -d build \
  envs/HeadlessBattleController.java envs/HeadlessGymServer.java

# GPU 训练
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 --num-envs 6 --rollout-steps 2048 --minibatch 256 \
  --updates 10000 --save-dir checkpoints --save-every 500

# 断点续训
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 --num-envs 6 --rollout-steps 2048 --minibatch 256 \
  --resume checkpoints/snd_net_u2000.pt --updates 10000

# 课程训练
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 --num-envs 6 --curriculum-levels "3,7,11,15,19" \
  --updates 300 --save-dir checkpoints_curriculum

# 固定 seed 评估
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.train_ppo \
  --preset rtx4060 --eval-episodes 16 --eval-seed 30000 --eval-level 19 \
  --resume checkpoints_curriculum/snd_net_u300.pt

# 生成战报
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.eval_replay \
  --preset rtx4060 --ckpt checkpoints/snd_net_u2000.pt --seed 1001
```

### 7.2 产物目录

仓库约定训练/评估产物不进入代码仓库，统一放在 `SND_DATA_DIR`（Windows 默认 `H:\SND-Net-Data`，Linux/POSIX 默认 `/home/thecatist/SND-Net-Data`）：

```text
SND-Net-Data/
├── checkpoints/<run_name>/*.pt
├── replays/<run_name>/*.md
├── logs/<run_name>/*.jsonl
└── evals/<eval_name>/*.json
```

`--run-name` 会自动拼出 `checkpoints/<run_name>`、`replays/<run_name>`、`logs/<run_name>`，跨平台均不会在代码仓库内误建字面量目录。

### 7.3 日志字段

训练 JSONL 包含：

- run header：设备、preset、难度、环境数、rollout、minibatch、epochs、lr、gamma、lambda、clip、熵系数、seed、参数量；
- 每次 update：样本数、macro/micro 样本数、fresh/snapshot 样本数、sps、loss/pi/v/entropy、macro/micro entropy 与近似 KL、macro/micro advantage 均值、平均回报、alpha、胜负、最高关卡、fresh/snapshot 完成与胜负、课程统计、checkpoint/replay 路径。

---

## 8. 评估、复盘与实机

### 8.1 固定 seed 评估

`evaluate_fixed_seeds()`：

- 使用 `model.eval()`；
- 掷骰阶段用 0.5 阈值确定停骰/锁骰；
- 其他阶段对 `act_logits` 取 `argmax`；
- 支持 `curriculum_start_level`；
- 输出每局 seed、是否完成、是否胜利、到达关卡、步数、是否截断，以及总胜率。

### 8.2 人类可读复盘

- `generate_replay_from_model()`：用模型跑一局，输出 Markdown；
- `save_recorded_trace()`：把训练过程中实际轨迹保存为 Markdown，避免重放 RNG 偏差；
- 复盘包含关卡、回合、英雄状态、怪物意图、动作描述、概率、`V(s)`、Paste 导入码等。

### 8.3 实机建议与实机游玩

- `LiveAdvisorLauncher`：在真实游戏窗口中叠加 AI 建议，不接管操作；HUD 默认显示，`F8` 隐藏；
- `LivePlayLauncher` + `play_live.py`：让 AI 在真实窗口中操作，用于录屏展示；
- HUD 使用 libGDX FreeType 从 Fusion Pixel TTF 增量渲染 10px 字体；
- 全部训练/评估/实机入口统一通过 `snd_net/model.py` 的 `load_checkpoint_model()` 加载权重：优先读取 `ckpt["cfg"]` 重建模型并默认 `strict=True`；旧架构默认直接显式报错（若显式传 `--allow-partial-load`，仅加载名称与 shape 均匹配的张量，跳过不匹配层并保持随机初始化）。默认数据目录统一由 `snd_net/env.py` 的 `default_data_dir()` 解析。

---

## 9. 工程与运维技术

| 技术/约定 | 说明 |
| :--- | :--- |
| Python 3.11+ | `pyproject.toml` 要求 |
| NumPy >= 1.26 | 观测编码、GAE、采样索引 |
| PyTorch >= 2.2 | 模型、PPO、GPU/CPU |
| `pytest >= 8.0` | `pyproject.toml` 已配置 `pythonpath = ["."]`，直接运行 `pytest -q` 执行 `tests/test_input_and_ckpt.py` |
| JDK 17+ / JDK 21 | 编译并运行无头服务端与确定性测试（如 `java -Duser.home=/tmp -cp "build:<snd>" EventPhaseTest`、`HeadlessBattleTest`） |
| libGDX Headless | 无窗口运行游戏逻辑 |
| NDJSON over stdin/stdout | Python ↔ Java 协议 |
| `ThreadPoolExecutor` | 多环境并行推进与标签获取 |
| JVM 回收 | 默认每 60 次 reset 或 20000 步重启 JVM，防止堆累积 |
| JVM 内存 | 默认 `-Xmx1g`，可用 `SND_JAVA_MAX_HEAP` 调整；`ExitOnOutOfMemoryError` |
| checkpoint | `model + optimizer + update + cfg`；统一通过 `load_checkpoint_model()` 以 `weights_only=True`、`strict=True` 加载 |
| 日志 | JSONL，UTF-8 |
| 复盘 | Markdown，UTF-8 |
| 跨平台 | Windows PowerShell 脚本与 Linux/macOS shell 命令并存 |

---

## 10. 已解决历史问题与剩余工程关注点

### 10.1 已在当前版本解决的问题
- **输入层稀疏膨胀与重复特征**：已切换为按实体类型分表的紧凑张量（`[N_H]`, `[N_M]`, `[N_A]`, `[N_O]`），战斗阶段跳过 `Option` 编码器，去除共线标量与重复骰面拼接，输入层参数精简 ~45%。
- **特质与词缀 `hashCode % 512` 碰撞与长尾失明**：已替换为 13 元组游戏引擎 AST 原语分解 + 共享 `TriggerEncoder` + 无偏置关键词原语线性合成。
- **空效果被误编码为“伤害 0”**：`_fill_eff(None)` 现严格返回 `t=0`（PAD），且 `EffEncoder` 对 `eff_t == 0` 乘零掩码；无原面骰面默认 `orig_t=-1 -> PAD=0`。
- **战外阶段英雄/敌人面板缺失与升阶/配装预览失真**：所有 `LEVEL_END_*`（含 `LEVEL_END_EVENT` 点买与 5 类事件阶段）均导出干净队伍面板与下关怪物 6 面分布预览；`LevelupHeroChoosable` 保留兼容装备重算 6 面并传入真实 `optIdx`；`EQUIP_PHASE` 保护 `ForceEquip` 装备并导出改后骰面。
- **动作预览缺失 `onRescue`/`onKill` 副作用**：`appendActionPreviewJson` 已完整对齐 `FightLog.addCommand`（含`拯救`/`邪恶`/`狂暴`/`愧疚`与个人触发器），通过 `DifferentialTest` 校验。
- **随机种子可复现性、Rolling 期望头与跨平台数据路径**：`train_ppo.py` 已统一固定 Python/NumPy/PyTorch 随机种子，落地 4 步最优停时 DP Rolling 头 + `hero_reroll_mask`，并按 OS 自动切换默认 `SND_DATA_DIR`。

### 10.2 剩余已知工程关注点

| 级别 | 问题 | 证据/影响 |
| :--- | :--- | :--- |
| 中 | **连续宏观动作会截断 Macro GAE trace** | `train_ppo.py`：若连续多步均为宏观决策（如点买多条诅咒或升级后紧接选物品），当前半马尔可夫回扫在相邻宏观步间重置 `next_macro_adv=0`，仅通过 `next_values[t]` bootstrap。 |
| 中 | **HP 势能为无折扣差分** | `HeadlessGymServer.java` 使用 `currPhi - prevPhi` 而非 `gamma * currPhi - prevPhi`，在 `gamma=0.995` 下存在极轻微的高血量偏好。 |
| 中 | **`pwin` 辅助头在课程模式下预测的是当前课程段胜率** | 课程模式下打赢目标 Boss 即计 `victory=true`，因此 `pwin` 头在课程训练期反映“当前两关胜率”而非完整 20 关通关率。 |
| 低 | **单回合 64 步硬上限替换动作** | 当极端无限流单回合超过 64 步被环境强制替换为 `END_TURN` 时，rollout 记录的仍是原采样动作索引。 |
| 低 | **IPC 管道无独立超时** | `SNDGymEnv._rpc` 采用阻塞式 `readline()`；若外部强杀或挂起 JVM 需依赖进程退出唤醒。 |

---

## 11. 术语表

| 术语 | 含义 |
| :--- | :--- |
| Macro / Micro | 战外宏观决策 / 战内微观决策 |
| Rolling | 掷骰后的锁骰/重掷/停骰阶段 |
| TARGETING | 出骰、施法、结束回合阶段 |
| LEVEL_END_* | 战后升级/选物品阶段 |
| EQUIP_PHASE | 战前配装阶段 |
| PARTY_SELECT | 开局选队伍模板阶段 |
| Snapshot | 游戏 `SaveState` 快照，用于重试/固定场景 |
| Fresh episode | 从完整新局开始的 episode |
| Snapshot episode | 从战前快照恢复的 episode |
| Curriculum | 从指定 `4n-1` 关开始的课程训练 |
| Value Reranking | 用价值头对候选配装做 one-step lookahead（当前未生效） |
