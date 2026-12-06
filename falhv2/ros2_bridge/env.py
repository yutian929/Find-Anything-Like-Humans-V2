"""ROS2 environment helper for RealMan L2 (/opt/ros/humble + /rm_app/sensors + /rm_app/rm_slam_nav)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence


DEFAULT_SETUP_SCRIPTS = (
    "/opt/ros/humble/setup.bash",
    "/rm_app/sensors/install/setup.bash",
    "/rm_app/rm_slam_nav/install/setup.bash",
)
DEFAULT_FASTDDS_PROFILE = "/rm_app/sensors/config/dds/fastdds-camera-localhost.xml"

_SOURCE_AND_EXEC = """
count=$1
shift
for ((i = 0; i < count; i++)); do
    if [ -f "$1" ]; then
        source "$1"
    fi
    shift
done
exec "$@"
"""


def build_ros2_bash_cmd(
    python_args: Sequence[str],
    *,
    setup_scripts: Sequence[str] = DEFAULT_SETUP_SCRIPTS,
    domain_id: int = 0,
    localhost_only: bool = True,
    rmw_implementation: str = "rmw_fastrtps_cpp",
    fastdds_profile: str | None = DEFAULT_FASTDDS_PROFILE,
    python_executable: str | None = None,
) -> list[str]:
    primary = Path(setup_scripts[0]).expanduser()
    if not primary.is_file():
        raise FileNotFoundError(f"Primary ROS2 setup script not found: {primary}")

    scripts = [str(Path(p).expanduser()) for p in setup_scripts if Path(p).expanduser().is_file()]
    env_cmd = [
        "env",
        "-u",
        "ROS_DISCOVERY_SERVER",
        "-u",
        "ROS_SUPER_CLIENT",
        f"ROS_DOMAIN_ID={int(domain_id)}",
        f"ROS_LOCALHOST_ONLY={int(bool(localhost_only))}",
        f"RMW_IMPLEMENTATION={rmw_implementation}",
        "ROS_LOG_DIR=/tmp/ros",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    if fastdds_profile and Path(fastdds_profile).is_file():
        env_cmd.extend(
            [
                f"FASTRTPS_DEFAULT_PROFILES_FILE={fastdds_profile}",
                f"FASTDDS_DEFAULT_PROFILES_FILE={fastdds_profile}",
            ]
        )
    py_exec = python_executable or sys.executable
    return [
        "/bin/bash",
        "-ec",
        _SOURCE_AND_EXEC,
        "falhv2-ros2-exec",
        str(len(scripts)),
        *scripts,
        *env_cmd,
        py_exec,
        *map(str, python_args),
    ]
