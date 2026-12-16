"""Python IPC client for HeadlessGymServer (NDJSON over stdin/stdout)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SND_DIR = Path(os.environ.get("SND_GAME_DIR", "/home/thecatist/thecatist/snd"))


def default_data_dir() -> Path:
    """Return portable data root for checkpoints, replays, logs, and evals."""
    env_dir = os.environ.get("SND_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        return Path(r"H:\SND-Net-Data")
    return Path.home() / "SND-Net-Data"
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
        recycle_every_resets: int = 60,
        recycle_every_steps: int = 20000,
    ) -> None:
        self.snd_net_dir = Path(snd_net_dir)
        self.snd_game_dir = Path(snd_game_dir)
        self.difficulty = difficulty
        self.java_bin = java_bin
        self.build_dir = self.snd_net_dir / "build"
        self.recycle_every_resets = int(recycle_every_resets)
        self.recycle_every_steps = int(recycle_every_steps)
        self._reset_count = 0
        self._step_count = 0
        self.proc: subprocess.Popen[str] | None = None
        hello = self._start_proc()
        self.meta: dict[str, Any] = {
            "num_eff_types": int(hello["num_eff_types"]),
            "num_keywords": int(hello["num_keywords"]),
            "num_hero_cols": int(hello["num_hero_cols"]),
            "num_ent_sizes": int(hello["num_ent_sizes"]),
            "num_cond_reqs": int(hello.get("num_cond_reqs", 64)),
            "num_bonus_types": int(hello.get("num_bonus_types", 32)),
            "num_allow_types": int(hello.get("num_allow_types", 32)),
            "kw_specs": hello.get("kw_specs", []),
        }
        self.eff_names: list[str] = list(hello.get("eff_names", []))

    def _start_proc(self) -> dict[str, Any]:
        # 启动 Java 无头服务端进程并完成枚举维度握手
        classpath = f"{self.build_dir}{os.pathsep}{self.snd_game_dir}"
        jvm_cmd = [
            self.java_bin,
            "-Xms128m",
            f"-Xmx{JAVA_MAX_HEAP}",
            "-XX:+ExitOnOutOfMemoryError",
            "-XX:MaxMetaspaceSize=192m",
            "-XX:ReservedCodeCacheSize=96m",
        ]
        if not os.access(Path.home(), os.W_OK):
            jvm_cmd.append("-Duser.home=/tmp")
        jvm_cmd.extend(["-cp", classpath, "HeadlessGymServer"])
        self.proc = subprocess.Popen(
            jvm_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if os.environ.get("SND_GYM_STDERR") == "1" else subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(self.snd_net_dir),
        )
        hello = self._rpc({"cmd": "hello"})
        if not hello.get("ok"):
            raise RuntimeError(f"HeadlessGymServer handshake failed: {hello}")
        self._reset_count = 0
        self._step_count = 0
        return hello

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

    # 重置到一局新的经典模式运行，返回初始局面观测（周期性重启 JVM 防止长跑堆内存累积触发 OOM）
    def reset(
        self,
        seed: int | None = None,
        difficulty: int | None = None,
        curriculum_start_level: int = 0,
    ) -> dict[str, Any]:
        self._reset_count += 1
        need_recycle = (
            (self.recycle_every_resets > 0 and self._reset_count >= self.recycle_every_resets)
            or (self.recycle_every_steps > 0 and self._step_count >= self.recycle_every_steps)
        )
        if need_recycle:
            self.close()
            self._start_proc()
        req: dict[str, Any] = {
            "cmd": "reset",
            "difficulty": self.difficulty if difficulty is None else int(difficulty),
        }
        if curriculum_start_level > 0:
            req["curriculum_start_level"] = int(curriculum_start_level)
        if seed is not None:
            req["seed"] = int(seed)
        try:
            return self._rpc(req)
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            self._start_proc()
            return self._rpc(req)

    # 从战前 SaveState 快照恢复，用于死局单次重试与中后期高危关卡混合训练
    def reset_from_snapshot(self, snapshot: str, seed: int | None = None) -> dict[str, Any]:
        self._reset_count += 1
        need_recycle = (
            (self.recycle_every_resets > 0 and self._reset_count >= self.recycle_every_resets)
            or (self.recycle_every_steps > 0 and self._step_count >= self.recycle_every_steps)
        )
        if need_recycle:
            self.close()
            self._start_proc()
        req: dict[str, Any] = {"cmd": "reset_snapshot", "snapshot": snapshot}
        if seed is not None:
            req["seed"] = int(seed)
        try:
            return self._rpc(req)
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            self._start_proc()
            return self._rpc(req)

    # 执行掷骰阶段的锁骰/停骰决策
    def step_rolling(self, lock_mask: list[int], stop: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._step_count += 1
        try:
            resp = self._rpc({"cmd": "step", "kind": "ROLLING", "lock": lock_mask, "stop": int(stop)})
            return resp["obs"], float(resp["reward"]), bool(resp["done"]), resp.get("info", {})
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            self._start_proc()
            obs = self._rpc({"cmd": "reset", "difficulty": self.difficulty})
            return obs, 0.0, True, {"crashed": True}

    # 执行战斗出骰/施法或战后选人/选装/穿装动作
    def step_action(self, act_idx: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._step_count += 1
        try:
            resp = self._rpc({"cmd": "step", "kind": "ACTION", "act_idx": int(act_idx)})
            return resp["obs"], float(resp["reward"]), bool(resp["done"]), resp.get("info", {})
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            self._start_proc()
            obs = self._rpc({"cmd": "reset", "difficulty": self.difficulty})
            return obs, 0.0, True, {"crashed": True}

    # 方案2：获取候选配装对应的开局观测列表，并应用价值头选出的最优配装
    def get_loadout_obs(self) -> list[dict[str, Any]]:
        return self._rpc({"cmd": "get_loadout_obs"}).get("obs_list", [])

    def get_last_turn_end_obs(self) -> dict[str, Any] | None:
        """Post-enemy-turn, pre-next-roll leaf observation captured on the last END_TURN."""
        resp = self._rpc({"cmd": "turn_end_obs"})
        obs = resp.get("obs")
        return obs if isinstance(obs, dict) else None

    def search_begin(self) -> int | None:
        resp = self._rpc({"cmd": "search_begin"})
        if not resp.get("ok"):
            return None
        return int(resp.get("state_id", -1))

    def search_expand(self, state_id: int, candidate_indices: list[int]) -> list[dict[str, Any]]:
        resp = self._rpc({
            "cmd": "search_expand",
            "state_id": int(state_id),
            "candidate_indices": [int(i) for i in candidate_indices],
        })
        return list(resp.get("results", []))

    def search_clear(self) -> None:
        try:
            self._rpc({"cmd": "search_clear"})
        except Exception:
            pass

    def simulate_turn_candidates(
        self, candidate_indices: list[int] | None = None
    ) -> list[dict[str, Any]]:
        """Deterministically simulate each TARGETING candidate to turn end (incl. enemy turn).

        Returns leaf dicts with keys: act_idx, terminal (1/-1/0), steps, obs. The real
        env state is not modified.
        """
        payload: dict[str, Any] = {"cmd": "simulate_turn"}
        if candidate_indices is not None:
            payload["candidate_indices"] = [int(i) for i in candidate_indices]
        try:
            resp = self._rpc(payload)
            return list(resp.get("leaves", []))
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            self._start_proc()
            return []

    def select_loadout(self, idx: int) -> dict[str, Any]:
        return self._rpc({"cmd": "select_loadout", "idx": int(idx)})

    # 人类可读战报专用：获取当前局面的中文名称、动作描述及原版游戏 SaveState 粘贴码
    def get_trace_labels(self) -> dict[str, Any]:
        return self._rpc({"cmd": "trace_labels"})

    def get_game_rules(self) -> dict[str, Any]:
        """Runtime export of campaign levels, zones, monsters, heroes, items and vocabulary."""
        return self._rpc({"cmd": "game_rules"})

    def get_loadout_summary(self) -> str:
        return str(self._rpc({"cmd": "loadout_summary"}).get("summary", ""))

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._rpc({"cmd": "quit"})
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
