"""Lifecycle management for the nvblox dynamic-mask publisher."""
from __future__ import annotations

import signal
import subprocess
from pathlib import Path


class NvbloxProcess:
    def __init__(self, cfg: dict, input_cfg: dict):
        self.cfg = cfg
        self.input_cfg = input_cfg
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if not bool(self.cfg.get("launch", True)):
            return
        executable = Path(self.cfg["executable"]).expanduser()
        if not executable.is_absolute():
            executable = Path(__file__).resolve().parents[1] / executable
        executable = executable.resolve()
        if not executable.is_file():
            raise FileNotFoundError(executable)
        args = [
            str(executable),
            "--input-endpoint", str(self.input_cfg["rgbd_endpoint"]),
            "--input-topic", str(self.input_cfg["rgbd_topic"]),
            "--output-endpoint", str(self.input_cfg["mask_endpoint"]),
            "--output-topic", str(self.input_cfg["mask_topic"]),
            "--voxel-size-m", str(self.cfg.get("voxel_size_m", 0.05)),
            "--max-depth-m", str(self.cfg.get("max_depth_m", 7.0)),
            "--component-size", str(self.cfg.get("component_size", 2000)),
            "--print-every", str(self.cfg.get("print_every", 30)),
        ]
        stdout = (
            None
            if bool(self.cfg.get("show_terminal_output", True))
            else subprocess.DEVNULL
        )
        # Keep stderr visible even when routine [mask] status lines are hidden,
        # so nvblox failures and malformed-frame warnings are still diagnosable.
        self.process = subprocess.Popen(args, stdout=stdout)

    def check(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"nvblox exited with code {self.process.returncode}")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
