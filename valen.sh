#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == record ]]; then
    shift
    exec bash "$HOME/ssd/l2_ros2_recording/record.sh" "$@"
fi
python_bin="${VALEN_PYTHON:-python}"
if [[ ${1:-} != train && ${1:-} != merge && -z ${VALEN_PYTHON:-} && -x "$HOME/miniconda3/envs/falhv2/bin/python" ]]; then
    python_bin="$HOME/miniconda3/envs/falhv2/bin/python"
fi
exec "$python_bin" -B -m falhv2.valen_scene --work "${VALEN_WORK:-outputs/valen-scene}" "$@"
