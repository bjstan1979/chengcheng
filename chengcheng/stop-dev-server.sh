#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${CHENGCHENG_PID_FILE:-$ROOT/.dev/server.pid}"
if [[ ! -f "$PID_FILE" ]]; then
  echo "橙橙开发服务未运行"
  exit 0
fi
pid="$(cat "$PID_FILE")"
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  for _ in {1..20}; do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.1
  done
fi
rm -f "$PID_FILE"
echo "已停止橙橙开发服务"
