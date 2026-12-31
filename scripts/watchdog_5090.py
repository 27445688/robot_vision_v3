"""RTX 5090 production watchdog supervisor for Qwen4-35B-A3B (8888) + Vision V3 Gateway (8780).

Features:
  - Manages ordered startup: Qwen4 slow-layer -> Vision V3 full-GPU gateway
  - External-instance adoption: if Qwen4 (or Vision V3) is already healthy on its port,
    monitors it passively without spawning a duplicate 23 GB GPU process; automatically
    takes over and spawns a managed instance if the external process later dies
  - Crash & wedged-process detection via loopback proxy-bypass HTTP ``/health`` probes
  - Exponential restart backoff (resets after sustained healthy uptime)
  - Full Windows process-tree termination (``taskkill /F /T /PID``) so ``cmd /c`` ->
    ``llama-server.exe`` never orphans GPU VRAM on restart or shutdown
  - Thread-safe size-based log rotation (``<service>.log``, ``.1``..``.N``) for both
    child stdout/stderr streams and supervisor lifecycle logs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Callable, TextIO
from urllib.parse import urlparse
import urllib.request


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class RotatingLogWriter:
    """Thread-safe size-based rotating UTF-8 log writer (stdlib only, Windows-safe)."""

    def __init__(
        self,
        path: Path | str,
        *,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(256, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()
        self._fp: TextIO | None = None
        self._size: int = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._open_locked()

    def _open_locked(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
        self._fp = self.path.open("a", encoding="utf-8", errors="replace")
        try:
            self._size = self.path.stat().st_size
        except OSError:
            self._size = 0

    def _rotate_locked(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except Exception:
                pass
            self._fp = None

        oldest = self.path.with_name(f"{self.path.name}.{self.backup_count}")
        if oldest.exists():
            try:
                oldest.unlink()
            except OSError:
                pass

        for idx in range(self.backup_count - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{idx}")
            dst = self.path.with_name(f"{self.path.name}.{idx + 1}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass

        if self.path.exists():
            dst_first = self.path.with_name(f"{self.path.name}.1")
            try:
                os.replace(self.path, dst_first)
            except OSError:
                pass

        self._open_locked()

    def write_line(self, line: str, *, timestamp: bool = True) -> None:
        clean = line.rstrip("\r\n")
        formatted = f"[{_now_iso()}] {clean}\n" if timestamp else f"{clean}\n"
        encoded_len = len(formatted.encode("utf-8", errors="replace"))
        with self._lock:
            if self._fp is None:
                self._open_locked()
            if self._size > 0 and (self._size + encoded_len) > self.max_bytes:
                self._rotate_locked()
            assert self._fp is not None
            self._fp.write(formatted)
            self._fp.flush()
            self._size += encoded_len

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                try:
                    self._fp.flush()
                    self._fp.close()
                except Exception:
                    pass
                self._fp = None


def probe_http_health(url: str, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Probe an HTTP health endpoint bypassing any system HTTP proxy.

    Only asks whether somebody answers, so it takes V3's own certificate as it is."""
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ssl._create_unverified_context())
    )
    try:
        with opener.open(url, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 0)
            return (status == 200), f"HTTP {status}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def resolve_health_urls(server_config_path: Path) -> tuple[str, str]:
    """Derive ``(qwen4_health_url, vision_v3_health_url)`` from a server JSON config."""
    raw = json.loads(server_config_path.read_text(encoding="utf-8"))
    svc = raw.get("service") or {}
    vlm = raw.get("semantic_vlm") or {}

    v_host = str(svc.get("host") or "127.0.0.1")
    if v_host in {"0.0.0.0", "::", ""}:
        v_host = "127.0.0.1"
    v_port = int(svc.get("port") or 8780)
    v_scheme = "https" if os.environ.get("VISION_V3_TLS_DIR", "").strip() else "http"  # vision_v3.gateway.tls
    vision_health = f"{v_scheme}://{v_host}:{v_port}/health"

    base_url = str(vlm.get("base_url") or "http://127.0.0.1:8888/v1")
    parsed = urlparse(base_url)
    q_scheme = parsed.scheme or "http"
    q_host = parsed.hostname or "127.0.0.1"
    if q_host in {"0.0.0.0", "::"}:
        q_host = "127.0.0.1"
    q_port = parsed.port or (443 if q_scheme == "https" else 8888)
    qwen4_health = f"{q_scheme}://{q_host}:{q_port}/health"
    return qwen4_health, vision_health


def terminate_process_tree(proc: Any, *, grace_s: float = 5.0) -> None:
    """Terminate an owned subprocess and its entire child tree cleanly."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return

    pid = getattr(proc, "pid", None)
    if os.name == "nt" and isinstance(pid, int) and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(2.0, grace_s),
                check=False,
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg"):
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            else:
                proc.terminate()
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=grace_s)
            return
        except Exception:
            pass
        try:
            if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg"):
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass

    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


@dataclass
class ServiceSpec:
    name: str
    cmd: list[str]
    cwd: Path
    health_url: str
    env: dict[str, str] | None = None
    depends_on: str | None = None
    startup_grace_s: float = 45.0
    failure_threshold: int = 3
    backoff_min_s: float = 2.0
    backoff_max_s: float = 60.0
    healthy_reset_s: float = 60.0


@dataclass
class ServiceState:
    spec: ServiceSpec
    proc: Any = None
    external: bool = False
    healthy: bool = False
    ever_healthy: bool = False
    started_at: float = 0.0
    healthy_since: float = 0.0
    next_start_at: float = 0.0
    backoff_s: float = 2.0
    consecutive_failures: int = 0
    spawn_count: int = 0
    restart_count: int = 0
    adopted_count: int = 0
    _log_thread: threading.Thread | None = field(default=None, repr=False)


ProbeFn = Callable[[str], tuple[bool, str]]
SpawnFn = Callable[[ServiceSpec], Any]
TerminateFn = Callable[[Any], None]
ClockFn = Callable[[], float]


class WatchdogSupervisor:
    """Deterministic, cross-platform testable supervisor for Qwen4 + Vision V3."""

    def __init__(
        self,
        specs: list[ServiceSpec],
        *,
        log_dir: Path | str,
        max_log_bytes: int = 10 * 1024 * 1024,
        log_backups: int = 5,
        probe_fn: ProbeFn | None = None,
        spawn_fn: SpawnFn | None = None,
        terminate_fn: TerminateFn | None = None,
        clock_fn: ClockFn | None = None,
        echo_stdout: bool = True,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_log_bytes = max_log_bytes
        self.log_backups = log_backups
        self._probe_fn: ProbeFn = probe_fn or (lambda url: probe_http_health(url, timeout_s=3.0))
        self._spawn_fn: SpawnFn = spawn_fn or self._default_spawn
        self._terminate_fn: TerminateFn = terminate_fn or terminate_process_tree
        self._clock: ClockFn = clock_fn or time.monotonic
        self._echo_stdout = echo_stdout

        self.supervisor_log = RotatingLogWriter(
            self.log_dir / "watchdog.log",
            max_bytes=max_log_bytes,
            backup_count=log_backups,
        )
        self.service_logs: dict[str, RotatingLogWriter] = {}
        self.states: dict[str, ServiceState] = {}
        self.order: list[str] = []
        for spec in specs:
            self.order.append(spec.name)
            self.states[spec.name] = ServiceState(spec=spec, backoff_s=spec.backoff_min_s)
            self.service_logs[spec.name] = RotatingLogWriter(
                self.log_dir / f"{spec.name}.log",
                max_bytes=max_log_bytes,
                backup_count=log_backups,
            )
        self._stop_event = threading.Event()

    def _log(self, msg: str) -> None:
        self.supervisor_log.write_line(msg, timestamp=True)
        if self._echo_stdout:
            print(f"[{_now_iso()}] [watchdog] {msg}", flush=True)

    def _default_spawn(self, spec: ServiceSpec) -> subprocess.Popen[str]:
        env = os.environ.copy()
        if spec.env:
            env.update(spec.env)
        kwargs: dict[str, Any] = {
            "cwd": str(spec.cwd),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(spec.cmd, **kwargs)

    def _start_log_pump(self, st: ServiceState) -> None:
        proc = st.proc
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return
        writer = self.service_logs[st.spec.name]

        def _pump() -> None:
            try:
                for line in stream:
                    writer.write_line(line, timestamp=True)
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        th = threading.Thread(target=_pump, name=f"log-{st.spec.name}", daemon=True)
        th.start()
        st._log_thread = th

    def _schedule_restart(self, st: ServiceState, now: float, reason: str) -> None:
        delay = st.backoff_s
        st.next_start_at = now + delay
        st.backoff_s = min(st.spec.backoff_max_s, st.backoff_s * 2.0)
        st.restart_count += 1
        st.healthy = False
        st.healthy_since = 0.0
        st.consecutive_failures = 0
        self._log(f"[{st.spec.name}] {reason}; scheduling restart in {delay:.1f}s (restart #{st.restart_count})")

    def _dependency_ready(self, spec: ServiceSpec) -> bool:
        if not spec.depends_on:
            return True
        dep = self.states.get(spec.depends_on)
        return dep is None or dep.healthy

    def step(self) -> None:
        """Execute one deterministic supervision tick across all managed services."""
        now = self._clock()
        for name in self.order:
            st = self.states[name]
            spec = st.spec

            # Case 1: Monitoring an externally launched healthy instance
            if st.external:
                ok, detail = self._probe_fn(spec.health_url)
                if ok:
                    st.healthy = True
                    st.consecutive_failures = 0
                    if st.healthy_since == 0.0:
                        st.healthy_since = now
                else:
                    st.consecutive_failures += 1
                    st.healthy = False
                    self._log(
                        f"[{name}] external instance probe failed ({st.consecutive_failures}/{spec.failure_threshold}): {detail}"
                    )
                    if st.consecutive_failures >= spec.failure_threshold:
                        st.external = False
                        st.consecutive_failures = 0
                        st.next_start_at = now
                        self._log(f"[{name}] external instance down; taking over management")
                continue

            # Case 2: No active owned process -> check dependency, backoff, or adopt external
            if st.proc is None:
                if not self._dependency_ready(spec):
                    continue
                if now < st.next_start_at:
                    continue
                ok, _detail = self._probe_fn(spec.health_url)
                if ok:
                    st.external = True
                    st.healthy = True
                    st.ever_healthy = True
                    st.healthy_since = now
                    st.consecutive_failures = 0
                    st.adopted_count += 1
                    self._log(f"[{name}] adopted already-healthy external instance at {spec.health_url}")
                    continue
                try:
                    st.proc = self._spawn_fn(spec)
                    st.started_at = now
                    st.healthy = False
                    st.ever_healthy = False
                    st.healthy_since = 0.0
                    st.consecutive_failures = 0
                    st.spawn_count += 1
                    self._start_log_pump(st)
                    pid = getattr(st.proc, "pid", "?")
                    self._log(f"[{name}] spawned pid={pid} cmd={' '.join(spec.cmd)}")
                except Exception as exc:
                    st.proc = None
                    self._schedule_restart(st, now, f"spawn failed ({exc})")
                continue

            # Case 3: Owned process exists -> check crash first
            rc = st.proc.poll()
            if rc is not None:
                st.proc = None
                self._schedule_restart(st, now, f"process exited unexpectedly with rc={rc}")
                continue

            # Case 4: Owned process alive -> health check
            ok, detail = self._probe_fn(spec.health_url)
            if ok:
                if not st.healthy:
                    self._log(f"[{name}] health READY at {spec.health_url} ({now - st.started_at:.1f}s since start)")
                st.healthy = True
                st.ever_healthy = True
                st.consecutive_failures = 0
                if st.healthy_since == 0.0:
                    st.healthy_since = now
                elif (now - st.healthy_since) >= spec.healthy_reset_s:
                    st.backoff_s = spec.backoff_min_s
                continue

            # Not healthy yet: honor startup grace before counting failures
            uptime = now - st.started_at
            if not st.ever_healthy and uptime < spec.startup_grace_s:
                continue

            st.healthy = False
            st.healthy_since = 0.0
            if not st.ever_healthy:
                self._log(f"[{name}] failed to become ready within {spec.startup_grace_s:.0f}s ({detail}); terminating")
                self._terminate_fn(st.proc)
                st.proc = None
                self._schedule_restart(st, now, "startup grace timeout")
                continue

            st.consecutive_failures += 1
            self._log(
                f"[{name}] health probe failed ({st.consecutive_failures}/{spec.failure_threshold}): {detail}"
            )
            if st.consecutive_failures >= spec.failure_threshold:
                self._log(f"[{name}] health threshold exceeded; terminating wedged process")
                self._terminate_fn(st.proc)
                st.proc = None
                self._schedule_restart(st, now, "consecutive health probe failures")

    def request_stop(self) -> None:
        self._stop_event.set()

    def shutdown(self) -> None:
        self._log("shutting down watchdog supervisor...")
        # Stop dependents first (reverse order: vision_v3 -> qwen4)
        for name in reversed(self.order):
            st = self.states[name]
            if st.proc is not None:
                pid = getattr(st.proc, "pid", "?")
                self._log(f"[{name}] terminating managed pid={pid}")
                self._terminate_fn(st.proc)
                st.proc = None
            elif st.external:
                self._log(f"[{name}] leaving externally-started instance untouched")
        for writer in self.service_logs.values():
            writer.close()
        self.supervisor_log.close()

    def run_forever(self, *, poll_interval_s: float = 3.0, max_runtime_s: float | None = None) -> None:
        t0 = self._clock()
        self._log(f"started supervising {self.order}; poll={poll_interval_s}s log_dir={self.log_dir}")
        if os.name == "nt":
            sess = os.environ.get("SESSIONNAME", "")
            user = os.environ.get("USERNAME", "")
            if sess.lower() == "services" or user.upper() == "SYSTEM" or user.endswith("$"):
                self._log(
                    "[WARN] Running in Windows Session 0 (SYSTEM/Services). "
                    "WDDM GeForce GPUs (such as RTX 5090) are hidden from CUDA/TensorRT in Session 0; "
                    "use install_autostart_5090.bat (default ONLOGON interactive session) for WDDM GPUs."
                )
        try:
            while not self._stop_event.is_set():
                self.step()
                if max_runtime_s is not None and (self._clock() - t0) >= max_runtime_s:
                    self._log(f"reached max_runtime_s={max_runtime_s:.1f}s; exiting cleanly")
                    break
                self._stop_event.wait(timeout=max(0.2, float(poll_interval_s)))
        finally:
            self.shutdown()


def build_5090_specs(
    *,
    repo_dir: Path,
    server_config: Path,
    calibration_config: Path,
    robots_config: Path,
    qwen4_mode: str = "mode_a",
    enable_qwen4: bool = True,
    enable_vision: bool = True,
    python_exe: Path | None = None,
) -> list[ServiceSpec]:
    qwen4_health, vision_health = resolve_health_urls(server_config)
    py = str(python_exe or Path(sys.executable))
    specs: list[ServiceSpec] = []

    if enable_qwen4:
        qwen_bat = repo_dir / "scripts" / "start_qwen4_5090.bat"
        qwen_cmd = ["cmd.exe", "/c", str(qwen_bat), qwen4_mode] if os.name == "nt" else [str(qwen_bat), qwen4_mode]
        specs.append(
            ServiceSpec(
                name="qwen4",
                cmd=qwen_cmd,
                cwd=repo_dir,
                health_url=qwen4_health,
                startup_grace_s=240.0,
                failure_threshold=3,
                backoff_min_s=3.0,
                backoff_max_s=60.0,
            )
        )

    if enable_vision:
        specs.append(
            ServiceSpec(
                name="vision_v3",
                cmd=[
                    py,
                    "-m",
                    "vision_v3",
                    "serve",
                    "--server",
                    str(server_config),
                    "--calibration",
                    str(calibration_config),
                    "--robots",
                    str(robots_config),
                ],
                cwd=repo_dir,
                health_url=vision_health,
                depends_on="qwen4" if enable_qwen4 else None,
                startup_grace_s=45.0,
                failure_threshold=3,
                backoff_min_s=2.0,
                backoff_max_s=60.0,
            )
        )
    return specs


def main(argv: list[str] | None = None) -> int:
    repo_default = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="RTX 5090 Watchdog Supervisor (Qwen4 8888 + Vision V3 8780)")
    p.add_argument("--repo-dir", type=Path, default=repo_default)
    p.add_argument("--server-config", default="config/server.5090_mono_rgb.json")
    p.add_argument("--calibration", default="config/calibration.json")
    p.add_argument("--robots", default="config/robots.example.json")
    p.add_argument("--qwen4-mode", choices=("mode_a", "mode_b"), default="mode_a")
    p.add_argument("--log-dir", default="runtime_state/logs")
    p.add_argument("--max-log-mb", type=float, default=10.0)
    p.add_argument("--log-backups", type=int, default=5)
    p.add_argument("--poll-interval", type=float, default=3.0)
    p.add_argument("--no-qwen4", action="store_true")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--max-runtime-s", type=float, default=0.0, help="0 = run indefinitely")
    args = p.parse_args(argv)

    repo_dir = args.repo_dir.resolve()
    server_cfg = Path(args.server_config)
    if not server_cfg.is_absolute():
        server_cfg = (repo_dir / server_cfg).resolve()
    cal_cfg = Path(args.calibration)
    if not cal_cfg.is_absolute():
        cal_cfg = (repo_dir / cal_cfg).resolve()
    robots_cfg = Path(args.robots)
    if not robots_cfg.is_absolute():
        robots_cfg = (repo_dir / robots_cfg).resolve()
    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = (repo_dir / log_dir).resolve()

    venv_py = repo_dir / ".venv" / "Scripts" / "python.exe"
    py_exe = venv_py if venv_py.exists() else Path(sys.executable)

    specs = build_5090_specs(
        repo_dir=repo_dir,
        server_config=server_cfg,
        calibration_config=cal_cfg,
        robots_config=robots_cfg,
        qwen4_mode=args.qwen4_mode,
        enable_qwen4=not args.no_qwen4,
        enable_vision=not args.no_vision,
        python_exe=py_exe,
    )
    if not specs:
        print("[watchdog] No services enabled (--no-qwen4 and --no-vision both set).", file=sys.stderr)
        return 1

    sup = WatchdogSupervisor(
        specs,
        log_dir=log_dir,
        max_log_bytes=max(1024, int(args.max_log_mb * 1024 * 1024)),
        log_backups=args.log_backups,
    )

    def _on_signal(signum: int, _frame: Any) -> None:
        # Keep signal handler strictly lock-free (avoid acquiring RotatingLogWriter._lock inside signal frame)
        sup.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_signal)

    sup.run_forever(
        poll_interval_s=args.poll_interval,
        max_runtime_s=args.max_runtime_s if args.max_runtime_s > 0 else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
