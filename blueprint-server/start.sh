#!/usr/bin/env bash
# Nocturne Resonance — One-Command Blueprint Companion Server Launcher
# Usage:
#   ./start.sh                 # Fast local mode (yt-dlp + pitch/register engine)
#   ./start.sh --tunnel        # Exposes a free HTTPS URL for iPhone Safari (via cloudflared)
#   ./start.sh --pro --tunnel  # Installs Demucs vocal isolation + Whisper lyrics + HTTPS tunnel

set -euo pipefail
cd "$(dirname "$0")"

PRO=0
TUNNEL=0
PORT="${PORT:-8787}"
APP_URL="https://atmoon25.github.io/Nocturne-renosance/"

for arg in "$@"; do
  case "$arg" in
    --pro) PRO=1 ;;
    --tunnel) TUNNEL=1 ;;
    --port=*) PORT="${arg#*=}" ;;
    *) echo "Unknown flag: $arg (supported: --pro, --tunnel, --port=8787)"; exit 1 ;;
  esac
done

if [ ! -d ".venv" ]; then
  echo "→ Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "→ Installing/checking dependencies..."
pip install -q -r requirements.txt
if [ "$PRO" -eq 1 ]; then
  echo "→ Installing Studio Pro upgrades (Demucs vocal isolation + faster-whisper lyrics)..."
  pip install -q -r requirements-pro.txt
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "⚠  ffmpeg not found. Install it for full MP3/YouTube support (macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg)"
fi

SERVER_PID=""
TUNNEL_PID=""
cleanup() {
  [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "→ Starting Nocturne Blueprint Server on http://localhost:${PORT} ..."
uvicorn server:app --host 0.0.0.0 --port "$PORT" &
SERVER_PID=$!
sleep 2

if [ "$TUNNEL" -eq 1 ]; then
  if ! command -v cloudflared >/dev/null 2>&1; then
    echo ""
    echo "⚠  'cloudflared' is not installed yet."
    echo "   Install it once for free instant HTTPS access from your iPhone:"
    echo "     macOS:   brew install cloudflared"
    echo "     Windows: winget install Cloudflare.cloudflared"
    echo "     Linux:   https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    echo ""
    echo "   Server is still running locally at http://localhost:${PORT}"
    wait "$SERVER_PID"
    exit 0
  fi

  LOG_FILE="$(mktemp)"
  cloudflared tunnel --url "http://localhost:${PORT}" >"$LOG_FILE" 2>&1 &
  TUNNEL_PID=$!
  echo "→ Opening instant HTTPS tunnel for iPhone Safari..."
  HTTPS_URL=""
  for _ in $(seq 1 30); do
    HTTPS_URL=$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$LOG_FILE" | head -n 1 || true)
    [ -n "$HTTPS_URL" ] && break
    sleep 1
  done

  if [ -n "$HTTPS_URL" ]; then
    echo ""
    echo "====================================================================="
    echo "  NOCTURNE BLUEPRINT SERVER IS LIVE!"
    echo "  Server URL:  ${HTTPS_URL}"
    echo ""
    echo "  Open this link on your iPhone to auto-connect in 1 tap:"
    echo "  ${APP_URL}?server=${HTTPS_URL}"
    echo "====================================================================="
    echo ""
  else
    echo "⚠  Tunnel started, check logs at $LOG_FILE"
  fi
  rm -f "$LOG_FILE"
else
  echo ""
  echo "====================================================================="
  echo "  NOCTURNE BLUEPRINT SERVER IS LIVE (Local Desktop)"
  echo "  Server URL:  http://localhost:${PORT}"
  echo "  Tip: Run ./start.sh --tunnel to connect directly from your iPhone!"
  echo "====================================================================="
  echo ""
fi

wait "$SERVER_PID"
