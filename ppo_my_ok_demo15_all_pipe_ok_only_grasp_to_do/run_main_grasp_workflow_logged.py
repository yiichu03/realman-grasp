#!/usr/bin/env python3
"""Run main_grasp_workflow.py and tee all terminal output into a timestamped log file."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import os
import signal
import subprocess
import sys


def _write_header(log_file, log_path: Path, cmd: list[str], script_dir: Path) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    log_file.write(f"[runner] started_at: {timestamp}\n")
    log_file.write(f"[runner] log_path: {log_path}\n")
    log_file.write(f"[runner] cwd: {script_dir}\n")
    log_file.write(f"[runner] command: {' '.join(cmd)}\n")
    log_file.write("[runner] ------------------------------------------------------------\n")
    log_file.flush()


def _wait_or_kill_on_interrupt(process: subprocess.Popen, log_file, timeout: float | None):
    while True:
        try:
            return process.wait(timeout=timeout)
        except KeyboardInterrupt:
            print("\n[runner] received another Ctrl+C while waiting; killing child process...")
            log_file.write("\n[runner] received another Ctrl+C while waiting; killing child process...\n")
            log_file.flush()
            if process.poll() is None:
                process.kill()
            return process.wait()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    local_ms_asset_root = project_root / ".maniskill"
    local_ycb_asset_dir = local_ms_asset_root / "data" / "assets" / "mani_skill2_ycb"
    logs_dir = script_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"main_grasp_workflow_{timestamp}.log"
    latest_path = logs_dir / "latest_main_grasp_workflow.log"

    cmd = [sys.executable, "-u", str(script_dir / "main_grasp_workflow.py"), *sys.argv[1:]]

    print(f"[runner] log file: {log_path}")
    print(f"[runner] command: {' '.join(cmd)}")

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        _write_header(log_file, log_path, cmd, script_dir)

        child_env = os.environ.copy()
        child_env["PYTHONUNBUFFERED"] = "1"
        if "MS_ASSET_DIR" not in child_env and local_ycb_asset_dir.exists():
            child_env["MS_ASSET_DIR"] = str(local_ms_asset_root)
            print(f"[runner] MS_ASSET_DIR: {local_ms_asset_root}")
            log_file.write(f"[runner] MS_ASSET_DIR: {local_ms_asset_root}\n")
            log_file.flush()

        process = subprocess.Popen(
            cmd,
            cwd=script_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=child_env,
        )

        try:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
        except KeyboardInterrupt:
            print("\n[runner] received Ctrl+C, forwarding to child process...")
            log_file.write("\n[runner] received Ctrl+C, forwarding to child process...\n")
            log_file.flush()
            process.send_signal(signal.SIGINT)
        finally:
            try:
                return_code = _wait_or_kill_on_interrupt(process, log_file, timeout=10)
            except subprocess.TimeoutExpired:
                print("[runner] child did not exit after SIGINT, terminating...")
                log_file.write("[runner] child did not exit after SIGINT, terminating...\n")
                log_file.flush()
                process.terminate()
                try:
                    return_code = _wait_or_kill_on_interrupt(process, log_file, timeout=5)
                except subprocess.TimeoutExpired:
                    print("[runner] child still alive, killing...")
                    log_file.write("[runner] child still alive, killing...\n")
                    log_file.flush()
                    process.kill()
                    return_code = _wait_or_kill_on_interrupt(process, log_file, timeout=None)
            finished_at = datetime.now().isoformat(timespec="seconds")
            footer = (
                "[runner] ------------------------------------------------------------\n"
                f"[runner] finished_at: {finished_at}\n"
                f"[runner] exit_code: {return_code}\n"
            )
            sys.stdout.write(footer)
            log_file.write(footer)

    try:
        if latest_path.exists() or latest_path.is_symlink():
            latest_path.unlink()
        latest_path.symlink_to(log_path.name)
    except OSError:
        # Symlink creation is best-effort and should not affect the actual run.
        pass

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
