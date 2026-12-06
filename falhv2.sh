#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p .run
action=${1:-status}
shift || true

active() {
  local service=$1 pidfile=".run/$1.pid" pid
  [[ -f "$pidfile" ]] || return 1
  pid=$(cat "$pidfile")
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "falhv2.*$service"
}

start() {
  local service=$1; shift
  if active "$service"; then echo "$service already running"; return; fi
  nohup "$@" > ".run/$service.log" 2>&1 < /dev/null &
  echo $! > ".run/$service.pid"
  sleep 2
  active "$service" || { cat ".run/$service.log"; exit 1; }
  echo "$service running (pid $(cat ".run/$service.pid"))"
}

healthy() { curl -fsS "http://127.0.0.1:$1/health" > /dev/null 2>&1; }

stop() {
  local service=$1
  if active "$service"; then
    kill "$(cat ".run/$service.pid")"
    for _ in $(seq 1 15); do active "$service" || break; sleep 1; done
  fi
  rm -f ".run/$service.pid"
}

case "$action" in
  up)
    start map-daemon falhv2 map-daemon "$@"
    if [[ ${FALHV2_START_VALEN:-1} == 1 ]]; then start valen-serve falhv2 valen-serve; fi
    ready=0
    for _ in $(seq 1 120); do
      if ! active map-daemon || { [[ ${FALHV2_START_VALEN:-1} == 1 ]] && ! active valen-serve; }; then
        tail -n 30 .run/map-daemon.log .run/valen-serve.log 2>/dev/null || true
        stop valen-serve; stop map-daemon
        exit 1
      fi
      if healthy 18761 && { [[ ${FALHV2_START_VALEN:-1} != 1 ]] || healthy 18765; }; then
        ready=1; break
      fi
      sleep 1
    done
    if [[ "$ready" != 1 ]]; then
      echo 'FALHv2 services did not become ready' >&2
      stop valen-serve; stop map-daemon
      exit 1
    fi
    echo 'FALHv2 services ready'
    ;;
  down) stop valen-serve; stop map-daemon; echo 'FALHv2 services stopped' ;;
  status)
    for service in map-daemon valen-serve; do
      if active "$service"; then echo "$service running"; else echo "$service stopped"; fi
    done
    falhv2 status
    ;;
  logs) tail -n 100 -f .run/map-daemon.log .run/valen-serve.log ;;
  *) echo 'usage: bash falhv2.sh [up|down|status|logs] [--reset-objects]' >&2; exit 2 ;;
esac
