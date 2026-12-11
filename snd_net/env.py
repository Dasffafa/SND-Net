"""Python IPC client for HeadlessGymServer (NDJSON over stdin/stdout)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SND_DIR = Path(os.environ.get("SND_GAME_DIR", "/home/thecatist/thecatist/snd"))
# 每个无头 JVM 的堆上限；默认堆为物理内存 1/4，6~8 个进程会耗尽 Windows 提交内存
JAVA_MAX_HEAP = os.environ.get("SND_JAVA_MAX_HEAP", "1g")


# 选择可用的 java 可执行文件：优先 JAVA_HOME（避免 PATH 中旧版 JDK）
def _default_java_bin() -> str:
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java")
        if candidate.exists():
            return str(candidate)
    return "java"


class SNDGymEnv:
    """Single headless Slice & Dice environment backed by a Java subprocess."""

    def __init__(
        self,
        snd_net_dir: Path | str = DEFAULT_ROOT,
        snd_game_dir: Path | str = DEFAULT_SND_DIR,
        difficulty: int = 2,
        java_bin: str = _default_java_bin(),
    ) -> None:
        self.snd_net_dir = Path(snd_net_dir)
        self.snd_game_dir = Path(snd_game_dir)
        self.difficulty = difficulty
        self.build_dir = self.snd_net_dir / "build"

        # 启动 Java 无头服务端进程并完成枚举维度握手
        classpath = f"{self.build_dir}{os.pathsep}{self.snd_game_dir}"
        self.proc = subprocess.Popen(
            [
                java_bin,
                "-Xms128m",
                f"-Xmx{JAVA_MAX_HEAP}",
                "-XX:MaxMetaspaceSize=192m",
                "-XX:ReservedCodeCacheSize=96m",
                "-cp",
                classpath,
                "HeadlessGymServer",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(self.snd_net_dir),
        )
        hello = self._rpc({"cmd": "hello"})
        if not hello.get("ok"):
            raise RuntimeError(f"HeadlessGymServer handshake failed: {hello}")
        self.meta: dict[str, int] = {
            "num_eff_types": int(hello["num_eff_types"]),
            "num_keywords": int(hello["num_keywords"]),
            "num_hero_cols": int(hello["num_hero_cols"]),
            "num_ent_sizes": int(hello["num_ent_sizes"]),
        }
        self.eff_names: list[str] = list(hello.get("eff_names", []))

    # 发送一条 JSON 指令并读取服务端返回的一行结果
    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise EOFError(
                    f"HeadlessGymServer closed stdout unexpectedly (exit={self.proc.poll()})"
                )
            if line.strip():
                break
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid IPC response from HeadlessGymServer "
                f"(exit={self.proc.poll()}): {line!r}"
            ) from exc

    # 重置到一局新的经典模式运行，返回初始局面观测
    def reset(self, seed: int | None = None, difficulty: int | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {
            "cmd": "reset",
            "difficulty": self.difficulty if difficulty is None else int(difficulty),
        }
        if seed is not None:
            req["seed"] = int(seed)
        return self._rpc(req)

    # 执行掷骰阶段的锁骰/停骰决策
    def step_rolling(self, lock_mask: list[int], stop: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        resp = self._rpc({"cmd": "step", "kind": "ROLLING", "lock": lock_mask, "stop": int(stop)})
        return resp["obs"], float(resp["reward"]), bool(resp["done"]), resp.get("info", {})

    # 执行战斗出骰/施法或战后选人/选装/穿装动作
    def step_action(self, act_idx: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        resp = self._rpc({"cmd": "step", "kind": "ACTION", "act_idx": int(act_idx)})
        return resp["obs"], float(resp["reward"]), bool(resp["done"]), resp.get("info", {})

    # 方案2：获取候选配装对应的开局观测列表，并应用价值头选出的最优配装
    def get_loadout_obs(self) -> list[dict[str, Any]]:
        return self._rpc({"cmd": "get_loadout_obs"}).get("obs_list", [])

    def select_loadout(self, idx: int) -> dict[str, Any]:
        return self._rpc({"cmd": "select_loadout", "idx": int(idx)})

    # 人类可读战报专用：获取当前局面的中文名称、动作描述及原版游戏 SaveState 粘贴码
    def get_trace_labels(self) -> dict[str, Any]:
        return self._rpc({"cmd": "trace_labels"})

    def get_loadout_summary(self) -> str:
        return str(self._rpc({"cmd": "loadout_summary"}).get("summary", ""))

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._rpc({"cmd": "quit"})
            except Exception:
                pass
            self.proc.terminate()
            self.proc.wait(timeout=3)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
