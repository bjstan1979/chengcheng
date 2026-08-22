#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${CHENGCHENG_PORT:-8899}"
HOST="${CHENGCHENG_HOST:-127.0.0.1}"
PID_FILE="${CHENGCHENG_PID_FILE:-$ROOT/.dev/server.pid}"
mkdir -p "$(dirname "$PID_FILE")"

if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE")"
  if kill -0 "$old_pid" 2>/dev/null; then
    echo "橙橙开发服务已运行: pid=$old_pid http://$HOST:$PORT" >&2
    exit 1
  fi
  rm -f "$PID_FILE"
fi

if command -v ss >/dev/null 2>&1 && ss -ltn "sport = :$PORT" | tail -n +2 | grep -q .; then
  echo "端口 $PORT 已被占用。请设置 CHENGCHENG_PORT 或先停止占用该端口的服务。" >&2
  exit 1
fi

cd "$ROOT"
echo "$$" > "$PID_FILE"
cleanup() {
  rm -f "$PID_FILE"
}
trap cleanup EXIT INT TERM

echo "橙橙开发服务: http://$HOST:$PORT"
echo "开发模式: 前端资源每次请求重新读取"
python3 server.py --dev --host "$HOST" --port "$PORT" &
server_pid=$!
echo "$server_pid" > "$PID_FILE"
forward_signal() {
  kill -TERM "$server_pid" 2>/dev/null || true
}
trap forward_signal INT TERM
wait "$server_pid"
