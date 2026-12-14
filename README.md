# SND-Net

基于 Entity Transformer + PPO 的 *Slice & Dice* 无头强化学习 AI。

## 环境要求
- JDK 17+（已在 OpenJDK 21 验证）
- Python 3.10+、`torch`、`numpy`
- 本地或目标机器上的 *Slice & Dice* 游戏资源目录（默认 `/home/thecatist/thecatist/snd`，可通过环境变量 `SND_GAME_DIR` 指定）

## 快速开始（在 4060 电脑上运行）

### 1. 编译 Java 无头引擎与 Gym 服务端
```bash
export SND_GAME_DIR=/path/to/snd
javac -cp "$SND_GAME_DIR" -d build envs/HeadlessBattleController.java envs/HeadlessGymServer.java
```

### 2. 启动训练（RTX 4050/4060 推荐预设，开启多环境并行采样）
```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 \
  --num-envs 6 \
  --rollout-steps 2048 \
  --minibatch 256 \
  --updates 10000 \
  --save-dir checkpoints \
  --save-every 500
```
中断后断点续训：
```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 --num-envs 6 --rollout-steps 2048 --minibatch 256 --resume checkpoints/snd_net_u2000.pt --updates 10000
```

每个无头 JVM 默认限制为 `-Xmx1g`（可用 `SND_JAVA_MAX_HEAP=768m` 调整）；若仍内存紧张，请减少 `--num-envs`。

普通模式中的可选调整项（tweak）默认自动跳过（100% 不选）；设置 `SND_SKIP_OPTIONAL_TWEAKS=0` 可恢复为交给模型选择，供后续一并训练。

#### 关卡课程训练（4n-1 → 4n）

`--curriculum-levels` 让每局从指定关开始：脚本自动赢下更早的关卡并选完奖励，到达目标关后把该关的选人/选装/配装交给模型，打完下一关（Boss）即结束该局。传入的关号必须形如 `4n-1`，各关按局轮换采样：

```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -u -m snd_net.train_ppo \
  --preset rtx4060 --num-envs 6 --curriculum-levels "3,7,11,15,19" \
  --updates 300 --save-dir checkpoints_curriculum
```

训练日志的 `curriculum_stats` 字段按起始关记录胜/负。评估同一批关卡：

```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.train_ppo \
  --preset rtx4060 --eval-episodes 16 --eval-seed 30000 --eval-level 19 \
  --resume checkpoints_curriculum/snd_net_u300.pt
```

课程只覆盖“目标关战前配装 + 本关战斗 + 下一关 Boss”，衡量的是局外决策与战斗能力，不等价于整局胜率。

#### 导出游戏规则

`HeadlessGymServer` 的 `game_rules` 命令直接读取游戏自身的关卡/地区/敌人/英雄/物品/词表数据：

```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -m scripts.export_game_rules --difficulty 2
```

输出 `docs/game_rules/CAMPAIGN.md`、`HEROES_AND_ITEMS.md`、`EFFECTS_AND_KEYWORDS.md`、`PROVENANCE.md` 以及 `--json` 指定的原始 JSON。

### 3. 生成人类可读文本战报与单关 Paste 导入码
```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.eval_replay \
  --preset rtx4060 --ckpt checkpoints/snd_net_u2000.pt --seed 1001
```
生成的战报保存在 `replays/replay_latest.md`，训练时每次刷新最高关卡或保存断点也会自动生成 `.md` 战报。

#### 4. 实机实时建议（AI 仅显示建议，不接管操作）

启动器依赖 libGDX 1.11.0 FreeType Windows x64 native 包；启动脚本把 native JAR 传给 Java 子进程，由 libGDX 自动提取 DLL。

启动脚本会把 FreeType native JAR 加入 Java 子进程 classpath，并从 Fusion Pixel TTF 增量渲染 10px HUD 字形；不会生成磁盘图集。

```powershell
$env:JAVA_HOME = "D:\dragonwell-21.0.10.0.10+7-GA"
$env:SND_GAME_DIR = "C:\Users\pc\SND-Net\snd"
$env:SND_HUD_TTF = "D:\TheCatistProjects\GodotGames\Radish_Pixel_Dungeon\build\gate-verification\modules\_desktop\resources\main\fonts\fusion_pixel_10px_zh_hans.ttf"
$env:GDX_FREETYPE_NATIVE_JAR = (Get-ChildItem "$env:USERPROFILE\.gradle\caches\modules-2\files-2.1\com.badlogicgames.gdx\gdx-freetype-platform\1.11.0\*\gdx-freetype-platform-1.11.0-natives-desktop.jar" | Select-Object -First 1).FullName
& "$env:JAVA_HOME\bin\javac.exe" -encoding UTF-8 -cp "$env:SND_GAME_DIR" -d build envs\HeadlessBattleController.java envs\HeadlessGymServer.java envs\LiveAdvisorLauncher.java
python -m snd_net.live_advisor --preset rtx4060 --curriculum-update 550 --curriculum-dir "checkpoints_curriculum" --snd-dir "$env:SND_GAME_DIR"
```

运行时 HUD 默认显示，`F8` 隐藏或恢复。`--curriculum-update 550` 选择项目根目录 `checkpoints_curriculum` 中的 u550；可指定 u100、u200、u300、u400、u450、u500 或 u550。课程 checkpoint 不包含模型配置，LiveAdvisor 根据权重形状恢复架构。启动 BAT 默认使用 u550，可修改 `CURRICULUM_UPDATE` 切换。

### 4. 在真实游戏窗口中让 AI 实时游玩（用于录屏展示进步，不修改 `snd` 目录）

Linux / macOS：
```bash
export SND_GAME_DIR=/path/to/snd
javac -cp "$SND_GAME_DIR" -d build envs/HeadlessBattleController.java envs/HeadlessGymServer.java envs/LivePlayLauncher.java
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.play_live \
  --preset rtx4060 --ckpt checkpoints/snd_net_u2000.pt --delay 700
```

Windows PowerShell：
```powershell
chcp 65001 > $null
$env:SND_GAME_DIR = "C:\Users\pc\SND-Net\snd"
javac -cp "$env:SND_GAME_DIR" -d build envs/HeadlessBattleController.java envs/HeadlessGymServer.java envs/LivePlayLauncher.java
python -m snd_net.play_live --preset rtx4060 --ckpt checkpoints\snd_net_u2000.pt --delay 700
```

- `--delay 700` 是每步基础间隔毫秒数；快捷键：`Space` 暂停/继续、`N` 单步、`1`/`2`/`3` 切换 `0.5x/1x/2x` 倍速。
- HUD 使用 10px Fusion Pixel 点阵字体；顶部显示 `V(s)`、`P_win` 和当前阶段建议。
