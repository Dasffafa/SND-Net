# SND-Net Rolling 骰面价值期望对比方案（$Q(h, s)$ 架构设计）

## 1. 背景与现有问题诊断

在多轮实测（`curr_fresh_s1`、`s1b`、`s2b`、`curr_lvl3_v2`）中，现有 Rolling 输出头（独立的 `roll_stop_head` + `roll_lock_head`）暴露出以下结构性瓶颈：

1. **停骰与锁骰概率分裂**
   - 现有 `stop_logit` 和 `lock_logits` 由两个相互独立的线性头输出，没有共享同一套“当前面 vs 重掷期望”的数学标尺。
   - 实测中多次出现 `P停 = 73%~97%`（直接停骰），而同时对空白面与有用面输出相近锁率（例如 `15%~38%` 或早期 `62%~64%`）。
2. **`roll_valid` 梯度断流与初期洗牌负收益**
   - 训练初期 `lock_logits` 接近随机（~50%），重掷会顺手洗掉约一半的好面，外加 `gamma = 0.995` 的逐决策折扣（多重掷 1 步隐性扣掉约 `0.005~0.025`），导致 `stop = 1` 在初期反而占优。
   - 一旦 `P停` 升至 75%~95%，[train_ppo.py](file:///c:/Users/pc/SND-Net/snd_net/train_ppo.py) 中的 `roll_valid = roll_alive & (stop == 0)` 会屏蔽绝大多数样本的 `lock_logits` 梯度，使 `lock_head` 长期收敛缓慢。
3. **5 个英雄共用单一标量优势 `adv_t`**
   - 单步 `step_rolling` 同时提交 5 个英雄的锁骰结果，却只对应 1 个整步优势 `adv_t`，导致单个英雄的骰面优劣信号被队友动作稀释。

---

## 2. 核心设计：基于环境价值 $Q(h, s)$ 的期望对比

《Slice & Dice》中每次重掷对未锁定的骰子是严格等概率 $1/6$ 抽样。因此可以将 Rolling 决策拆解为“**评估每个面的当前环境价值**”与“**严格期望对比**”两步。

### 2.1 输入先验：`base_val(h, s)`
复用游戏引擎现成的估值接口 `EntSide.getValueFromEffect(eff, 1, hero.getEntType(), true)`（[HeadlessBattleController.java](file:///c:/Users/pc/SND-Net/envs/HeadlessBattleController.java#L1009) 已使用）：
- 在观测 JSON 的每个英雄 `sides` 中新增归一化静态分 `val`（例如 `value / 5.0f`，空白面为 `0.0f`，纯负面自残面为负）。
- **不将静态面价值写入奖励函数**，避免静态估值与残血补刀、凑魔力、物理免疫等真实局势冲突。

### 2.2 网络结构：复用 `side_proj_out` 与 `h_feats`
在 [model.py](file:///c:/Users/pc/SND-Net/snd_net/model.py#L224-L227) 中，网络已经计算出了：
- `h_feats`（`[B, max_H, d]`）：经过 3 层 Transformer Self-Attention 的英雄上下文向量（已融合全队血量/护盾/魔力/已锁朝上面与全部敌人意图）；
- `hero_sides_emb`（`[B, max_H, 6, d]`）：每个英雄 6 个骰面的编码向量（含效果、数值、关键词、可恢复原面提示）。

在此基础上，为每个英雄的 6 个骰面分别计算当前环境下的价值：

$$Q(h, s) = \alpha_{\text{face}} \cdot \text{base\_val}(h, s) + Q_{\text{net}}(h_{\text{feats}}, \text{side\_emb}[h, s])$$

其中：
- $Q_{\text{net}}$ 为轻量 MLP（输入 `[h_feats, side_emb]`，输出标量，形状 `[B, max_H, 6]`）；
- $\alpha_{\text{face}}$ 为可学习标量参数（初始值为 `1.0`）。

### 2.3 重掷期望与锁定/停骰公式
1. **单次重掷期望**：
   $$V_1(h) = \frac{1}{6} \sum_{s=0}^{5} Q(h, s)$$
2. **多步重掷动态规划（当 `rerolls >= 2` 时可选）**：
   $$V_2(h) = \frac{1}{6} \sum_{s=0}^{5} \max\bigl(Q(h, s), V_1(h)\bigr)$$
   取当前可用重掷次数对应的期望 $V_{\text{reroll}}(h)$，以及当前朝上面 `hero_up_idx` 的价值 $Q_{\text{cur}}(h)$。
3. **锁骰与停骰 logits（主干 + 零初始化残差）**：
   $$\text{lock\_logit}(h) = \tau \cdot \bigl(Q_{\text{cur}}(h) - V_{\text{reroll}}(h)\bigr) + \text{lock\_res}(h_{\text{feats}})$$
   $$\text{reroll\_gain} = \sum_{h \in \text{alive}} \max\bigl(0,\; V_{\text{reroll}}(h) - Q_{\text{cur}}(h)\bigr)$$
   $$\text{stop\_logit} = \text{stop\_res}(g_{\text{out}}) - \beta \cdot \text{reroll\_gain}$$
   其中 $\tau > 0$、$\beta > 0$ 为可学习（或正约束）温度/尺度参数，`lock_res` 与 `stop_res` 零初始化。

---

## 3. 梯度特性与 $\alpha_{\text{face}}$ 的修正机制

1. **常数平移自动抵消**
   - `lock_logit` 与 `reroll_gain` 只依赖于差值 $Q_{\text{cur}}(h) - V_{\text{reroll}}(h)$。
   - 若对某英雄的 6 个面整体加上任意常数 $c$，差值保持不变，因此梯度**只作用于 6 个面之间的相对排序**，不会发生整体漂移。
2. **$\alpha_{\text{face}}$ 的保护约束**
   - **非负约束**：使用 `torch.clamp(self.face_prior_alpha, 0.0, 2.0)` 或 `F.softplus`（对应 `item_prior_alpha` 的做法），防止训练初期极端批次噪声把 $\alpha_{\text{face}}$ 训成负数（变负会导致“故意锁空面、洗强面”）。
   - **平滑退火**：可为 $\alpha_{\text{face}}$ 设置较小学习率（例如主学习率的 `0.1x`）或轻微 L2 衰减，使前期依靠游戏统计冷启动、后期平稳过渡到由上下文残差 $Q_{\text{net}}$ 主导。
3. **打通梯度通路**
   - 即使某一步选择了停骰（`stop == 1`），`stop_logit` 本身也直接依赖于 $Q(h, s)$，因此整场战斗胜负与回合内反馈依然会反向更新 `face_scorer`，不再像原来那样彻底断流。

---

## 4. 边界与协同问题说明

- **队友已锁/当前朝上面的协同**：`h_feats` 已通过 Self-Attention 看到所有队友当前朝上面（例如队友已锁“钢铁”伤害面或“+魔力”面），因此 $Q_{\text{net}}$ 可以动态抬高己方“盾面”或“补魔面”的得分。
- **多个英雄同时未锁的联合协同**：独立计算 $\frac{1}{6}\sum_s Q(h, s)$ 本质上是均值场近似，无法直接枚举 $6^5$ 种联合分布；这部分的协同修正由零初始化的 `lock_res` 和 `stop_res` 承担，且一旦先锁下核心面，下一轮重掷时 $Q(h, s)$ 会在新条件下自动重算。
- **需配套使用近期已落地的战斗奖励修复**：[HeadlessGymServer.java](file:///c:/Users/pc/SND-Net/envs/HeadlessGymServer.java) 中的 `DENSE_BATTLE_CAP = 0.05f`、阵亡惩罚 `-0.06f / -0.18f` 与当步救命奖励 `effSave (+0.015f)`，确保下游出牌目标选择正确，否则回传给 $Q(h, s)$ 的胜负信号仍会失真。

---

## 5. 已落地实现状态（重构后）

上述 $Q(h, s)$ 期望对比方案已在当前代码库中完整落地并进一步升级：

1. **无偏固有骰面表征 `h_sides_proj [B, max_H, 6, d]`**：
   - 移除了旧版拼在 `side_proj` 内部的 `up_flag_emb`（避免将重掷前偶然朝上的标记泄露进重掷后各落面的固有价值 $Q(h, s)$ 中，保证 6 面严格对称）；当前朝上面仅通过 `hero_up_proj` 单独注入英雄主特征。
2. **1~4 步动态规划重掷期望（$V_1 \dots V_4$）**：
   - 在 [model.py](file:///home/thecatist/catist_treasures/SND-Net/snd_net/model.py) 中递推计算 $V_1, V_2, V_3, V_4$，兼容祝福/物品带来的额外重掷次数（`rerolls > 2`）。
3. **精确可重掷掩码 `hero_reroll_mask`**：
   - [HeadlessGymServer.java](file:///home/thecatist/catist_treasures/SND-Net/envs/HeadlessGymServer.java) 导出 `can_reroll = (!dead && !hs.isAutoLock())`，[tokenizer.py](file:///home/thecatist/catist_treasures/SND-Net/snd_net/tokenizer.py) 生成 `hero_reroll_mask`，在 `reroll_gain` 求和以及 [train_ppo.py](file:///home/thecatist/catist_treasures/SND-Net/snd_net/train_ppo.py) 锁骰采样、对数概率与熵计算中自动排除 `AutoLock`/`黏着` 不可重掷英雄。
