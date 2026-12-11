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

普通模式中的可选调整项（tweak）默认在开局前从事件池移除（等价 100% 跳过，不会再弹选择窗）；设置 `SND_SKIP_OPTIONAL_TWEAKS=0` 可恢复事件生成并交给模型选择，供后续一并训练。

### 3. 生成人类可读文本战报与单关 Paste 导入码
```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.eval_replay \
  --preset rtx4060 --ckpt checkpoints/snd_net_u2000.pt --seed 1001
```
生成的战报保存在 `replays/replay_latest.md`，训练时每次刷新最高关卡或保存断点也会自动生成 `.md` 战报。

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
- 顶部 HUD 与窗口标题栏实时显示 `V(s)`、`P_win` 和当前 AI 动作，已强制使用支持中文的 `DinkieBitmap-9px` 字体。
