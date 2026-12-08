#!/bin/bash
# Run the full bot (live web search) and open it in a browser.
#   ./start.sh
# A language model is optional: see README.md.
set -u
cd "$(dirname "$0")" || exit 1

command -v python3 >/dev/null 2>&1 || { echo "python3 is not installed."; exit 1; }

PORT="${WEBSURF_PORT:-8765}"
echo "Starting WebSurf on http://localhost:$PORT (Ctrl+C to stop)"

if command -v xdg-open >/dev/null 2>&1; then
  ( sleep 2; xdg-open "http://localhost:$PORT/" >/dev/null 2>&1 ) &
elif command -v open >/dev/null 2>&1; then
  ( sleep 2; open "http://localhost:$PORT/" >/dev/null 2>&1 ) &
fi

exec python3 server.py --port "$PORT"
