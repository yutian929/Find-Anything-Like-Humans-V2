#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p .run
action=${1:-status}
shift || true

find_falhv2() {
  if [[ -n "${FALHV2_BIN:-}" && -x "$FALHV2_BIN" ]]; then echo "$FALHV2_BIN"; return; fi
  for cand in     "$HOME/miniconda3/envs/falhv2/bin/falhv2"     "$HOME/anaconda3/envs/falhv2/bin/falhv2"     "$(command -v falhv2 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"; return
    fi
  done
  echo "error: could not find falhv2 CLI (try: conda activate falhv2 && pip install -e .)" >&2
  exit 1
}

FALHV2_CMD=$(find_falhv2)
PYTHON_BIN="$(dirname "$FALHV2_CMD")/python"
CONFIG_PATH=${FALHV2_CONFIG:-configs/falhv2.yaml}
SESSION_FILE="$PWD/.run/map-session.json"

case "$action" in
  up|down|clear)
    exec 9>".run/launcher.lock"
    flock -n 9 || { echo 'Another FALHv2 startup or shutdown is active' >&2; exit 1; }
    ;;
esac

read_ports() {
  "$PYTHON_BIN" -c '
import sys
from urllib.parse import urlparse
from falhv2.config import load_config
cfg = load_config(sys.argv[1])
vp = urlparse(cfg.l4["vector-search"]["endpoint"]).port
lp = urlparse(cfg.l4["visual-search"]["endpoint"]).port
if vp is None or lp is None:
    raise ValueError("L4 service endpoints must include ports")
api = cfg.l5["http"]
print(vp, lp, int(cfg.dashboard["enabled"]), (cfg.session or {}).get("source", "live"),
      int(api["enabled"]), api["host"], api["port"])
' "$CONFIG_PATH"
}

active() {
  local service=$1 pidfile=".run/$1.pid" pid command_name=$1
  if [[ $service == dashboard ]]; then command_name=dashboard-serve; fi
  [[ -f "$pidfile" ]] || return 1
  pid=$(cat "$pidfile")
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  # The process may have exited between kill -0 and reading its command line.
  tr '\0' ' ' 2>/dev/null < "/proc/$pid/cmdline" | grep -q "falhv2.*$command_name"
}

start() {
  local service=$1; shift
  if active "$service"; then echo "$service already running"; return; fi
  nohup "$@" > ".run/$service.log" 2>&1 < /dev/null 9>&- &
  echo $! > ".run/$service.pid"
  sleep 2
  active "$service" || { cat ".run/$service.log"; exit 1; }
  echo "$service running (pid $(cat ".run/$service.pid"))"
}

healthy() { curl -fsS "http://127.0.0.1:$1/health" > /dev/null 2>&1; }
# On the Orin a live process may still be importing Python modules after start().
wait_http_ready() {
  local service=$1 url=$2 deadline=$((SECONDS + 30))
  echo "Waiting for $service at $url (up to 30s)"
  while active "$service"; do
    if curl --noproxy '*' -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    if (( SECONDS >= deadline )); then break; fi
    sleep 1
  done
  echo "Check .run/$service.log for startup errors" >&2
  return 1
}

stop() {
  local service=$1 attempts=15
  if active "$service"; then
    kill "$(cat ".run/$service.pid")"
    if [[ $service == map-daemon ]]; then attempts=60; fi
    for _ in $(seq 1 "$attempts"); do active "$service" || break; sleep 1; done
    if active "$service"; then
      echo "$service is still stopping (see .run/$service.log)" >&2
      return 1
    fi
  fi
  rm -f ".run/$service.pid"
}

case "$action" in
  up)
    dashboard_override=
    api_override=
    map_args=()
    session_args=()
    while (( $# )); do
      arg=$1
      shift
      case "$arg" in
        --help|-h) exec "$FALHV2_CMD" --config "$CONFIG_PATH" map-daemon --help ;;
        --source|--map|--new-map|--replay-endpoint|--replay-delivery)
          if [[ $# -eq 0 || $1 == -* ]]; then echo "Missing value for $arg" >&2; exit 2; fi
          session_args+=("$arg" "$1")
          shift
          ;;
        --source=*|--map=*|--new-map=*|--replay-endpoint=*|--replay-delivery=*)
          session_args+=("$arg")
          ;;
        --dashboard|--dashboard=true) dashboard_override=1 ;;
        --no-dashboard|--dashboard=false) dashboard_override=0 ;;
        --dashboard=*) echo "invalid dashboard switch: $arg (use true or false)" >&2; exit 2 ;;
        --api|--api=true) api_override=1 ;;
        --no-api|--api=false) api_override=0 ;;
        --api=*) echo "invalid API switch: $arg (use true or false)" >&2; exit 2 ;;
        *) map_args+=("$arg") ;;
      esac
    done
    if (( ${#session_args[@]} )); then
      if active map-daemon || active dashboard || active valen-serve || active api-serve; then
        echo 'Run bash falhv2.sh down before changing the source or map' >&2
        exit 1
      fi
      for arg in "${map_args[@]}"; do
        case "$arg" in
          --reset-dual-map|--reset-dual-map=true)
            echo 'Use --map empty or --new-map instead of --reset-dual-map for a selected session' >&2
            exit 2
            ;;
        esac
      done
      "$PYTHON_BIN" -m falhv2.map_maintainer.session --config "$CONFIG_PATH" prepare         --output "$SESSION_FILE" "${session_args[@]}"
      export FALHV2_SESSION="$SESSION_FILE"
    elif active map-daemon && [[ -f $SESSION_FILE ]]; then
      export FALHV2_SESSION="$SESSION_FILE"
    else
      unset FALHV2_SESSION
      rm -f -- "$SESSION_FILE"
    fi
    PORTS=$(read_ports)
    read -r VEC_PORT VALEN_PORT START_DASHBOARD MAP_SOURCE START_API API_HOST API_PORT <<< "$PORTS"
    if [[ -n $dashboard_override ]]; then START_DASHBOARD=$dashboard_override; fi
    if [[ -n $api_override ]]; then START_API=$api_override; fi
    if [[ $START_API == 1 && $API_HOST != 127.* && -z ${FALHV2_API_TOKEN:-} ]]; then
      echo 'Set FALHV2_API_TOKEN before listening outside loopback' >&2
      exit 2
    fi
    start map-daemon "$FALHV2_CMD" --config "$CONFIG_PATH" map-daemon "${map_args[@]}"
    if [[ ${FALHV2_START_VALEN:-1} == 1 ]]; then start valen-serve "$FALHV2_CMD" --config "$CONFIG_PATH" valen-serve; fi
    ready_pattern='^Live mapping ready'
    if [[ "$MAP_SOURCE" == replay ]]; then ready_pattern='^Replay ready:'; fi
    ready=0
    for _ in $(seq 1 120); do
      if ! active map-daemon || { [[ ${FALHV2_START_VALEN:-1} == 1 ]] && ! active valen-serve; }; then
        tail -n 30 .run/map-daemon.log .run/valen-serve.log 2>/dev/null || true
        stop valen-serve; stop map-daemon
        exit 1
      fi
      if grep -q "$ready_pattern" .run/map-daemon.log && \
         { [[ ${FALHV2_REQUIRE_VECTOR:-0} != 1 ]] || healthy "$VEC_PORT"; } && \
         { [[ ${FALHV2_START_VALEN:-1} != 1 ]] || healthy "$VALEN_PORT"; }; then
        ready=1; break
      fi
      sleep 1
    done
    if [[ "$ready" != 1 ]]; then
      echo 'FALHv2 services did not become ready' >&2
      stop valen-serve; stop map-daemon
      exit 1
    fi
    if [[ $START_DASHBOARD == 1 ]]; then
      start dashboard "$FALHV2_CMD" --config "$CONFIG_PATH" dashboard-serve
      if ! wait_http_ready dashboard "http://127.0.0.1:18766/api/health"; then
        echo 'FALHv2 dashboard did not become ready' >&2
        stop dashboard
        exit 1
      fi
      echo 'Dashboard: http://127.0.0.1:18766/'
    else
      stop dashboard
      echo 'dashboard disabled'
    fi
    if [[ $START_API == 1 ]]; then
      start api-serve "$FALHV2_CMD" --config "$CONFIG_PATH" api-serve
      probe_host=$API_HOST
      if [[ $probe_host == 0.0.0.0 ]]; then probe_host=127.0.0.1; fi
      if ! wait_http_ready api-serve "http://$probe_host:$API_PORT/health"; then
        echo 'FALHv2 search API did not become ready' >&2
        stop api-serve
        exit 1
      fi
      echo "Search API: http://$API_HOST:$API_PORT/v1/"
    else
      stop api-serve
    fi
    echo "FALHv2 L3 workers ready (vector-search:$VEC_PORT optional, visual-search:$VALEN_PORT)"
    ;;
  down) stop api-serve; stop dashboard; stop valen-serve; stop map-daemon; rm -f -- "$SESSION_FILE"; echo 'FALHv2 services stopped' ;;
  clear)
    include_backups=0
    assume_yes=0
    for arg in "$@"; do
      case "$arg" in
        --yes) assume_yes=1 ;;
        --include-backups) include_backups=1 ;;
        *) echo "unknown clear option: $arg" >&2; exit 2 ;;
      esac
    done
    unset FALHV2_SESSION
    clear_args=(--config "$CONFIG_PATH")
    if [[ $include_backups == 1 ]]; then clear_args+=(--include-backups); fi
    "$PYTHON_BIN" -m falhv2.clear "${clear_args[@]}" --dry-run
    if [[ $assume_yes != 1 ]]; then
      if [[ ! -t 0 ]]; then
        echo 'clear requires a terminal confirmation (or --yes)' >&2
        exit 2
      fi
      read -r -p '确认删除以上 FALHv2 数据？[y/N]: ' answer
      [[ $answer == y || $answer == Y ]] || { echo '已取消清理'; exit 1; }
    fi
    stop api-serve
    stop dashboard
    stop valen-serve
    stop map-daemon
    "$PYTHON_BIN" -m falhv2.clear "${clear_args[@]}" --execute
    ;;
  status)
    for service in map-daemon valen-serve dashboard api-serve; do
      if active "$service"; then echo "$service running"; else echo "$service stopped"; fi
    done
    if active map-daemon && [[ -f $SESSION_FILE ]]; then export FALHV2_SESSION="$SESSION_FILE"; fi
    "$FALHV2_CMD" --config "$CONFIG_PATH" status
    ;;
  logs) tail -n 100 -f .run/map-daemon.log .run/valen-serve.log .run/dashboard.log .run/api-serve.log ;;
  *) echo 'usage: bash falhv2.sh [up|down|status|logs|clear] [--yes] [--include-backups] [--dashboard[=true|false]|--no-dashboard] [--api|--no-api] [--reset-dual-map[=true|false]|--keep-dual-map]' >&2; exit 2 ;;
esac
