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

### 3. 生成人类可读复盘与原版游戏 Paste 导入码
```bash
SND_GAME_DIR="$SND_GAME_DIR" python3 -m snd_net.eval_replay \
  --preset rtx4060 --ckpt checkpoints/snd_net_u2000.pt --seed 1001
```
生成的战报保存在 `replays/replay_latest.md`，训练时每次刷新最高关卡或保存断点还会自动生成 `.md` 战报与 `.replay.json` 录像文件。

### 4. 在真实游戏窗口中播放录像（用于录屏制作对比视频，不修改 `snd` 目录）

Linux / macOS：
```bash
export SND_GAME_DIR=/path/to/snd
javac -cp "$SND_GAME_DIR" -d build envs/VisualReplayLauncher.java
java -cp "build:$SND_GAME_DIR" VisualReplayLauncher replays/best_lvl18_u500.replay.json 700
```

Windows PowerShell（本机默认用法）：
```powershell
chcp 65001 > $null
$env:SND_GAME_DIR = "C:\Users\pc\SND-Net\snd"
javac -cp "$env:SND_GAME_DIR" -d build envs/VisualReplayLauncher.java
& "$env:JAVA_HOME\bin\java.exe" "-Dfile.encoding=UTF-8" "-Dstdout.encoding=UTF-8" "-Dstderr.encoding=UTF-8" -cp "build;$env:SND_GAME_DIR" VisualReplayLauncher "replays\best_lvl10_u5.replay.json" 700
```

- 最后一个参数 `700` 是每步基础间隔毫秒数，播放时可用 `1`/`2`/`3` 切换 0.5x/1x/2x 倍速。
- 快捷键：`Space` 暂停/继续，`N` 单步，`1`/`2`/`3` 切换倍速。
- 窗口标题栏实时显示 `V(s)`、`P_win` 和当前 AI 动作。
- Windows 需使用 JDK 17+（`JAVA_HOME` 指向它），classpath 分隔符为 `;`；启动器已强制使用支持中文的 `DinkieBitmap-9px` 字体。
- Windows PowerShell 5.1 中每个 `-D...` 参数必须加引号，否则会被拆分导致 `ClassNotFoundException`。
