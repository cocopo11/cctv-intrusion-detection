#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
RUNS_ROOT="${RUNS_ROOT:-runs/drive_review}"
REVIEWS_ROOT="${REVIEWS_ROOT:-runs/user_reviews}"
UPLOADS_ROOT="${UPLOADS_ROOT:-runs/uploads}"
JOBS_DB="${JOBS_DB:-runs/jobs/jobs.sqlite3}"
RUNTIME_DIR="${RUNTIME_DIR:-runs/mvp_runtime}"
WEB_PYTHON="${WEB_PYTHON:-$HOME/.venvs/cctv-web/bin/python}"
YOLO_PYTHON="${YOLO_PYTHON:-$HOME/.venvs/cctv-yolo/bin/python}"
INKLING_PYTHON="${INKLING_PYTHON:-$HOME/.venvs/cctv-inkling/bin/python}"
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-200}"
MAX_VIDEO_DURATION_S="${MAX_VIDEO_DURATION_S:-180}"
POLL_INTERVAL="${POLL_INTERVAL:-1.5}"
CHECK_ONLY=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Start local web review server (web.review_server) and single analysis worker (web.job_worker).

Options:
  --host HOST                     Bind host (default: $HOST)
  --port PORT                     Bind port (default: $PORT)
  --runs-root PATH                Drive review output root (default: $RUNS_ROOT)
  --reviews-root PATH             User review store root (default: $REVIEWS_ROOT)
  --uploads-root PATH             Uploaded MP4 directory (default: $UPLOADS_ROOT)
  --jobs-db PATH                  SQLite jobs DB path (default: $JOBS_DB)
  --runtime-dir PATH              Runtime PID/log directory (default: $RUNTIME_DIR)
  --web-python PATH               Python for web server & worker (default: $WEB_PYTHON)
  --yolo-python PATH              Python for YOLO venv (default: $YOLO_PYTHON)
  --inkling-python PATH           Python for Inkling venv (default: $INKLING_PYTHON)
  --max-upload-mb NUM             Max MP4 upload MiB (default: $MAX_UPLOAD_MB)
  --max-video-duration-s NUM      Max MP4 duration seconds (default: $MAX_VIDEO_DURATION_S)
  --poll-interval NUM             Worker queue poll interval seconds (default: $POLL_INTERVAL)
  --check-only                    Run pre-flight checks only and exit 0
  -h, --help                      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --runs-root) RUNS_ROOT="$2"; shift 2 ;;
    --reviews-root) REVIEWS_ROOT="$2"; shift 2 ;;
    --uploads-root) UPLOADS_ROOT="$2"; shift 2 ;;
    --jobs-db) JOBS_DB="$2"; shift 2 ;;
    --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
    --web-python) WEB_PYTHON="$2"; shift 2 ;;
    --yolo-python) YOLO_PYTHON="$2"; shift 2 ;;
    --inkling-python) INKLING_PYTHON="$2"; shift 2 ;;
    --max-upload-mb) MAX_UPLOAD_MB="$2"; shift 2 ;;
    --max-video-duration-s) MAX_VIDEO_DURATION_S="$2"; shift 2 ;;
    --poll-interval) POLL_INTERVAL="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

resolve_under_root() {
  local raw="$1"
  if [[ "$raw" == /* ]]; then
    printf '%s\n' "$raw"
  else
    printf '%s/%s\n' "$PROJECT_ROOT" "$raw"
  fi
}

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "[ERROR] --port 값이 올바르지 않습니다: $PORT" >&2
  exit 2
fi

WEB_PYTHON="${WEB_PYTHON/#\~/$HOME}"
YOLO_PYTHON="${YOLO_PYTHON/#\~/$HOME}"
INKLING_PYTHON="${INKLING_PYTHON/#\~/$HOME}"

RUNS_ROOT_ABS="$(resolve_under_root "$RUNS_ROOT")"
REVIEWS_ROOT_ABS="$(resolve_under_root "$REVIEWS_ROOT")"
UPLOADS_ROOT_ABS="$(resolve_under_root "$UPLOADS_ROOT")"
JOBS_DB_ABS="$(resolve_under_root "$JOBS_DB")"
JOBS_DB_DIR_ABS="$(dirname "$JOBS_DB_ABS")"
RUNTIME_DIR_ABS="$(resolve_under_root "$RUNTIME_DIR")"

echo "[check] Project root: $PROJECT_ROOT"

# (a) Venv executables, flask import (no heavy ML/GPU imports), and core project files
for py_label in "web:$WEB_PYTHON" "yolo:$YOLO_PYTHON" "inkling:$INKLING_PYTHON"; do
  name="${py_label%%:*}"
  py_path="${py_label#*:}"
  if [[ ! -x "$py_path" ]]; then
    echo "[ERROR] $name Python 실행 파일을 찾을 수 없거나 실행 권한이 없습니다: $py_path" >&2
    exit 1
  fi
done

if ! "$WEB_PYTHON" -c "import flask" >/dev/null 2>&1; then
  echo "[ERROR] WEB_PYTHON에서 flask를 import할 수 없습니다: $WEB_PYTHON" >&2
  exit 1
fi

for req_file in \
  "$PROJECT_ROOT/tools/drive_review.py" \
  "$PROJECT_ROOT/tools/yolo_video_detect.py" \
  "$PROJECT_ROOT/tools/inkling_frames_describe.py" \
  "$PROJECT_ROOT/yolo11n.pt"; do
  if [[ ! -f "$req_file" ]]; then
    echo "[ERROR] 필수 파일이 없습니다: $req_file" >&2
    exit 1
  fi
done

# (b) Create & verify writable directories
for dir_path in "$RUNS_ROOT_ABS" "$REVIEWS_ROOT_ABS" "$UPLOADS_ROOT_ABS" "$JOBS_DB_DIR_ABS" "$RUNTIME_DIR_ABS"; do
  mkdir -p "$dir_path"
  if [[ ! -w "$dir_path" ]]; then
    echo "[ERROR] 디렉터리 쓰기 권한이 없습니다: $dir_path" >&2
    exit 1
  fi
done

# Canonicalize jobs_db path for exact worker matching
JOBS_DB_REAL="$("$WEB_PYTHON" -c "import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())" "$JOBS_DB_ABS")"

# (c) Port availability check via socket bind
if ! "$WEB_PYTHON" - "$HOST" "$PORT" <<'PYEOF'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind((host, port))
except OSError as exc:
    print(f"BIND_FAILED:{exc}", file=sys.stderr)
    sys.exit(1)
finally:
    sock.close()
PYEOF
then
  echo "[ERROR] 포트 ${HOST}:${PORT}가 이미 사용 중입니다. 다른 프로세스를 종료하지 않고 실행을 중단합니다." >&2
  exit 1
fi

# (d) Check existing worker via worker.lock flock + /proc/<pid>/cmdline matching same jobs_db
WORKER_CHECK_OUT="$("$WEB_PYTHON" - "$JOBS_DB_DIR_ABS/worker.lock" "$JOBS_DB_REAL" "$PROJECT_ROOT" <<'PYEOF'
import fcntl, os, pathlib, sys

lock_path = pathlib.Path(sys.argv[1])
target_db = pathlib.Path(sys.argv[2]).resolve()
default_root = pathlib.Path(sys.argv[3]).resolve()

lock_busy = False
if lock_path.exists():
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        lock_busy = True
    finally:
        fh.close()

matching_pids = []
for entry in pathlib.Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    pid = int(entry.name)
    if pid == os.getpid():
        continue
    try:
        raw = (entry / "cmdline").read_bytes()
    except OSError:
        continue
    args = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
    if not any("web.job_worker" in a or "job_worker.py" in a for a in args):
        continue
    db_arg = "runs/jobs/jobs.sqlite3"
    for i, a in enumerate(args):
        if a == "--jobs-db" and i + 1 < len(args):
            db_arg = args[i + 1]
            break
        if a.startswith("--jobs-db="):
            db_arg = a.split("=", 1)[1]
            break
    try:
        cwd = pathlib.Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        cwd = default_root
    db_path = pathlib.Path(db_arg)
    if not db_path.is_absolute():
        db_path = cwd / db_path
    try:
        if db_path.resolve() == target_db:
            matching_pids.append(str(pid))
    except OSError:
        continue

if matching_pids:
    print(f"BUSY:{','.join(matching_pids)}")
elif lock_busy:
    print("LOCKED:unknown")
else:
    print("FREE:")
PYEOF
)"

EXISTING_WORKER_PID=""
if [[ "$WORKER_CHECK_OUT" == BUSY:* ]]; then
  EXISTING_WORKER_PID="${WORKER_CHECK_OUT#BUSY:}"
elif [[ "$WORKER_CHECK_OUT" == LOCKED:* ]]; then
  EXISTING_WORKER_PID="lock-held"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[check-only] OK: 3개 venv, flask, 핵심 파일, 쓰기 디렉터리, 포트(${HOST}:${PORT}) 점검 완료"
  if [[ -n "$EXISTING_WORKER_PID" ]]; then
    echo "[check-only] 참고: 동일 jobs_db의 기존 워커가 실행 중입니다 (PID=${EXISTING_WORKER_PID})"
  else
    echo "[check-only] 워커 상태: 대기(미실행, 실행 시 신규 시작)"
  fi
  exit 0
fi

STARTED_WORKER_PID=""
STARTED_SERVER_PID=""
CREATED_WORKER_PID_FILE=""
CREATED_SERVER_PID_FILE=""
CLEANUP_DONE=0

stop_owned_pid() {
  local pid="$1"
  local expected_token="$2"
  local label="$3"
  if [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  if [[ ! -r "/proc/$pid/cmdline" ]]; then
    return 0
  fi
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  if [[ "$cmdline" != *"$expected_token"* ]]; then
    echo "[WARN] PID $pid cmdline mismatch for $label; skipping kill" >&2
    return 0
  fi
  kill -TERM "$pid" 2>/dev/null || true
  local i=0
  while [[ $i -lt 40 ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
    sleep 0.2
    i=$((i + 1))
  done
  kill -KILL "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  if [[ "$CLEANUP_DONE" -eq 1 ]]; then
    return 0
  fi
  CLEANUP_DONE=1
  stop_owned_pid "$STARTED_SERVER_PID" "web.review_server" "review_server"
  stop_owned_pid "$STARTED_WORKER_PID" "web.job_worker" "job_worker"
  if [[ -n "$CREATED_SERVER_PID_FILE" && -f "$CREATED_SERVER_PID_FILE" ]]; then
    rm -f "$CREATED_SERVER_PID_FILE"
  fi
  if [[ -n "$CREATED_WORKER_PID_FILE" && -f "$CREATED_WORKER_PID_FILE" ]]; then
    rm -f "$CREATED_WORKER_PID_FILE"
  fi
}

trap cleanup EXIT INT TERM

if [[ -n "$EXISTING_WORKER_PID" ]]; then
  echo "[worker] 동일 jobs_db(${JOBS_DB_REAL})의 기존 워커가 이미 실행 중입니다 (PID=${EXISTING_WORKER_PID}). 중복 실행하지 않습니다."
else
  WORKER_LOG="$RUNTIME_DIR_ABS/worker.log"
  WORKER_PID_FILE="$RUNTIME_DIR_ABS/worker.pid"
  (
    cd "$PROJECT_ROOT"
    exec "$WEB_PYTHON" -m web.job_worker \
      --jobs-db "$JOBS_DB_ABS" \
      --runs-root "$RUNS_ROOT_ABS" \
      --project-root "$PROJECT_ROOT" \
      --yolo-python "$YOLO_PYTHON" \
      --inkling-python "$INKLING_PYTHON" \
      --poll-interval "$POLL_INTERVAL"
  ) >> "$WORKER_LOG" 2>&1 &
  STARTED_WORKER_PID="$!"
  printf '%s\n' "$STARTED_WORKER_PID" > "$WORKER_PID_FILE"
  CREATED_WORKER_PID_FILE="$WORKER_PID_FILE"
  sleep 0.3
  if ! kill -0 "$STARTED_WORKER_PID" 2>/dev/null; then
    echo "[ERROR] 분석 워커가 즉시 종료되었습니다. 로그를 확인하세요: $WORKER_LOG" >&2
    tail -n 20 "$WORKER_LOG" >&2 || true
    exit 1
  fi
fi

SERVER_LOG="$RUNTIME_DIR_ABS/server.log"
SERVER_PID_FILE="$RUNTIME_DIR_ABS/server.pid"
(
  cd "$PROJECT_ROOT"
  exec "$WEB_PYTHON" -m web.review_server \
    --runs-root "$RUNS_ROOT_ABS" \
    --reviews-root "$REVIEWS_ROOT_ABS" \
    --uploads-root "$UPLOADS_ROOT_ABS" \
    --jobs-db "$JOBS_DB_ABS" \
    --max-upload-mb "$MAX_UPLOAD_MB" \
    --max-video-duration-s "$MAX_VIDEO_DURATION_S" \
    --yolo-python "$YOLO_PYTHON" \
    --host "$HOST" \
    --port "$PORT" \
    --project-root "$PROJECT_ROOT"
) >> "$SERVER_LOG" 2>&1 &
STARTED_SERVER_PID="$!"
printf '%s\n' "$STARTED_SERVER_PID" > "$SERVER_PID_FILE"
CREATED_SERVER_PID_FILE="$SERVER_PID_FILE"

HEALTH_HOST="$HOST"
if [[ "$HEALTH_HOST" == "0.0.0.0" ]]; then
  HEALTH_HOST="127.0.0.1"
fi
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/api/health"
READY=0
for _ in $(seq 1 75); do
  if ! kill -0 "$STARTED_SERVER_PID" 2>/dev/null; then
    echo "[ERROR] 웹 서버가 기동 중 종료되었습니다. 로그: $SERVER_LOG" >&2
    tail -n 20 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if "$WEB_PYTHON" - "$HEALTH_URL" >/dev/null 2>&1 <<'PYEOF'
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=1.0) as resp:
    sys.exit(0 if resp.status == 200 else 1)
PYEOF
  then
    READY=1
    break
  fi
  sleep 0.2
done

if [[ "$READY" -ne 1 ]]; then
  echo "[ERROR] 웹 서버 헬스체크(${HEALTH_URL})가 15초 내에 응답하지 않았습니다. 로그: $SERVER_LOG" >&2
  tail -n 20 "$SERVER_LOG" >&2 || true
  exit 1
fi

echo "=========================================="
echo " CCTV Drive Review MVP 실행 완료"
echo "------------------------------------------"
echo " 접속 주소     : http://${HOST}:${PORT}"
echo " 서버 PID      : ${STARTED_SERVER_PID} (log: ${SERVER_LOG})"
if [[ -n "$STARTED_WORKER_PID" ]]; then
  echo " 워커 PID      : ${STARTED_WORKER_PID} (신규 시작, log: ${RUNTIME_DIR_ABS}/worker.log)"
else
  echo " 워커 PID      : ${EXISTING_WORKER_PID} (기존 외부 워커 재사용)"
fi
echo " runs_root     : ${RUNS_ROOT_ABS}"
echo " reviews_root  : ${REVIEWS_ROOT_ABS}"
echo " uploads_root  : ${UPLOADS_ROOT_ABS}"
echo " jobs_db       : ${JOBS_DB_ABS}"
echo " 종료 방법     : Ctrl+C 또는 ${PROJECT_ROOT}/scripts/stop_mvp.sh --runtime-dir ${RUNTIME_DIR_ABS}"
echo "=========================================="

wait "$STARTED_SERVER_PID"
