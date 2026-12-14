# SND-Net Agent 协作规范

## 1. 训练产物与数据统一存放规范（强制）

**禁止在代码仓库目录 `c:\Users\pc\SND-Net\` 内新建或堆积任何 `checkpoints*`、`replays*`、`eval*`、`logs`、`*.pt`、`*.jsonl` 等训练与评估产物。**

所有训练、评估与实机日志统一存放在 **`H:\SND-Net-Data\`**（可通过环境变量 `SND_DATA_DIR` 覆盖）：

```text
H:\SND-Net-Data\
├── checkpoints\
│   ├── base\                # 历史基线权重
│   ├── curriculum\          # 历史课程权重
│   ├── curriculum_rot\      # 历史轮转课程权重
│   ├── fresh\               # 历史 fresh 权重
│   ├── legacy\              # 早期权重归档
│   └── <run_name>\          # 每次新批次训练的独立子目录
├── replays\
│   ├── base\
│   ├── curriculum\
│   ├── curriculum_rot\
│   └── <run_name>\          # 与 checkpoints\<run_name> 对应的复盘战报
├── evals\
│   ├── curriculum\
│   ├── curriculum2\
│   ├── curriculum_fixed\
│   └── <eval_name>\         # 每次固定 seed 评估结果的独立子目录
└── logs\
    └── [<run_name>\]        # 结构化训练 JSONL 与实机 live_advisor 日志
```

### 多批次训练规则
- **必须为每批训练创建独立子目录**：使用 [train_ppo.py](file:///c:/Users/pc/SND-Net/snd_net/train_ppo.py) 时，通过 `--run-name <batch_name>` 自动在 `H:\SND-Net-Data\checkpoints\<batch_name>`、`H:\SND-Net-Data\replays\<batch_name>`、`H:\SND-Net-Data\logs\<batch_name>` 下创建子文件夹；不要直接往根目录或旧批次目录混写。
- **评估结果**：`--eval-episodes` 输出的 JSON 统一保存到 `H:\SND-Net-Data\evals\<eval_name>\`。
- **实机助手**：[live_advisor.py](file:///c:/Users/pc/SND-Net/snd_net/live_advisor.py) 默认从 `H:\SND-Net-Data\checkpoints\` 递归查找最新 checkpoint，日志写入 `H:\SND-Net-Data\logs\`。

---

## 2. 环境与编译约定

- **Java**：JDK 21（`JAVA_HOME=D:\dragonwell-21.0.10.0.10+7-GA`）
- **游戏资源目录**：`SND_GAME_DIR=c:\Users\pc\SND-Net\snd`
- **编译无头服务端**：
  ```powershell
  D:\dragonwell-21.0.10.0.10+7-GA\bin\javac.exe -encoding UTF-8 -cp "snd" -d build envs\HeadlessBattleController.java envs\HeadlessGymServer.java
  ```
- **启动新批次训练示例**：
  ```powershell
  python -m snd_net.train_ppo --preset cpu_test --run-name curr_v2 --curriculum-levels 3,7 --resume H:\SND-Net-Data\checkpoints\curriculum\snd_net_u550.pt
  ```
- **固定 seed 评估示例**：
  ```powershell
  python -m snd_net.train_ppo --preset cpu_test --eval-episodes 24 --eval-seed 20000 --eval-level 0 --resume H:\SND-Net-Data\checkpoints\curr_v2\snd_net_u500.pt | Out-File -Encoding UTF8 H:\SND-Net-Data\evals\curr_v2\lvl0.json
  ```
