#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p .run
pidfile=.run/robot-adapter.pid
namefile=.run/robot-adapter.name
logfile=.run/robot-adapter.log

find_python() {
  if [[ -n "${FALHV2_PYTHON:-}" && -x "$FALHV2_PYTHON" ]]; then echo "$FALHV2_PYTHON"; return; fi
  for cand in     "$HOME/miniconda3/envs/falhv2/bin/python"     "$HOME/user_apps/miniconda3/envs/falhv2/bin/python"     "$HOME/anaconda3/envs/falhv2/bin/python"     "$(command -v python 2>/dev/null || true)"     "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import falhv2" 2>/dev/null; then
      echo "$cand"; return
    fi
  done
  echo "error: could not find a Python environment with falhv2 installed (try: conda activate falhv2)" >&2
  exit 1
}

PYTHON_BIN=$(find_python)
CONFIG_PATH=${FALHV2_CONFIG:-configs/falhv2.yaml}
active() {
  [[ -f "$pidfile" ]] || return 1
  local pid
  pid=$(cat "$pidfile")
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'falhv2.robot_adapter.service'
}

robot=${1:-}
action=${2:-up}
if [[ "$robot" == up ]]; then
  action=up
  robot=
elif [[ "$robot" == down || "$robot" == status || "$robot" == logs ]]; then
  action=$robot
  robot=$(cat "$namefile" 2>/dev/null || true)
fi
case "$action" in
  up)
    if [[ -z "$robot" ]]; then
      robot=$("$PYTHON_BIN" -c 'import sys; from falhv2.config import load_config; print(load_config(sys.argv[1]).robot)' "$CONFIG_PATH")
    fi
    "$PYTHON_BIN" -c 'import sys; from falhv2.config import load_config; load_config(sys.argv[1], robot_override=sys.argv[2])' "$CONFIG_PATH" "$robot"
    if active; then
      current=$(cat "$namefile" 2>/dev/null || echo unknown)
      if [[ "$current" != "$robot" ]]; then
        echo "robot adapter $current is running. Stop it before switching to $robot." >&2
        exit 1
      fi
      echo "robot adapter $current already running (pid $(cat "$pidfile"))"
      exit 0
    fi
    nohup "$PYTHON_BIN" -m falhv2.robot_adapter.service "$robot" --config "$CONFIG_PATH" > "$logfile" 2>&1 < /dev/null &
    echo $! > "$pidfile"
    echo "$robot" > "$namefile"
    ready=0
    for _ in $(seq 1 30); do
      if ! active; then cat "$logfile"; exit 1; fi
      if "$PYTHON_BIN" -c 'import sys; from falhv2.config import load_config; from falhv2.robot_adapter.client import RobotAdapterClient; c=load_config(sys.argv[1], robot_override=sys.argv[2]); h=RobotAdapterClient(c.l2["rpc_endpoint"], timeout_s=0.8).health(); assert h.get("grid_ready") and h.get("rgbd_ready")' "$CONFIG_PATH" "$robot" 2>/dev/null; then
        ready=1; break
      fi
      sleep 1
    done
    if [[ "$ready" != 1 ]]; then
      echo 'robot grid/RGB-D did not become ready' >&2
      tail -n 25 "$logfile"
      kill "$(cat "$pidfile")" 2>/dev/null || true
      rm -f "$pidfile" "$namefile"
      exit 1
    fi
    echo "robot adapter $robot running (pid $(cat "$pidfile"))"
    ;;
  down)
    if active; then
      kill "$(cat "$pidfile")"
      for _ in $(seq 1 10); do active || break; sleep 1; done
    fi
    rm -f "$pidfile" "$namefile"
    echo 'robot adapter stopped'
    ;;
  status)
    if active; then echo "robot adapter $robot running (pid $(cat "$pidfile"))"; else echo 'robot adapter stopped'; exit 1; fi
    ;;
  logs) tail -n 100 -f "$logfile" ;;
  *) echo 'usage: bash robot.sh [robot] [up|down|status|logs]' >&2; exit 2 ;;
esac
