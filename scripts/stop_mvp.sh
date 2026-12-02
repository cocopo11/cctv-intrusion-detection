#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${RUNTIME_DIR:-runs/mvp_runtime}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Safely stop web.review_server and web.job_worker started by run_mvp.sh.

Options:
  --runtime-dir PATH   Runtime PID/log directory (default: $RUNTIME_DIR)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$RUNTIME_DIR" == /* ]]; then
  RUNTIME_DIR_ABS="$RUNTIME_DIR"
else
  RUNTIME_DIR_ABS="$PROJECT_ROOT/$RUNTIME_DIR"
fi

stop_by_pid_file() {
  local pid_file="$1"
  local expected_token="$2"
  local label="$3"

  if [[ ! -f "$pid_file" ]]; then
    echo "[stop] $label PID 파일 없음 (건너뜀): $pid_file"
    return 0
  fi

  local pid
  pid="$(tr -d ' \t\r\n' < "$pid_file" 2>/dev/null || true)"
  if [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]]; then
    echo "[WARN] 잘못된 $label PID 파일 내용; 파일만 삭제합니다: $pid_file" >&2
    rm -f "$pid_file"
    return 0
  fi

  if [[ ! -r "/proc/$pid/cmdline" ]]; then
    echo "[stop] $label (PID=$pid) 이미 종료됨; PID 파일 정리"
    rm -f "$pid_file"
    return 0
  fi

  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  if [[ "$cmdline" != *"$expected_token"* ]]; then
    echo "[WARN] PID=$pid 의 cmdline이 $expected_token 와 일치하지 않아 종료하지 않습니다: $cmdline" >&2
    rm -f "$pid_file"
    return 0
  fi

  echo "[stop] $label (PID=$pid) SIGTERM 전송..."
  kill -TERM "$pid" 2>/dev/null || true
  local i=0
  while [[ $i -lt 40 ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[stop] $label (PID=$pid) 정상 종료 완료"
      rm -f "$pid_file"
      return 0
    fi
    sleep 0.2
    i=$((i + 1))
  done

  echo "[stop] $label (PID=$pid) 8초 내 미종료로 SIGKILL 전송..."
  kill -KILL "$pid" 2>/dev/null || true
  sleep 0.2
  rm -f "$pid_file"
  echo "[stop] $label (PID=$pid) 종료 처리 완료"
}

stop_by_pid_file "$RUNTIME_DIR_ABS/server.pid" "web.review_server" "review_server"
stop_by_pid_file "$RUNTIME_DIR_ABS/worker.pid" "web.job_worker" "job_worker"
