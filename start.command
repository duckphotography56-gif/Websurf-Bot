#!/bin/bash
# Double-click this in Finder to run the full bot: live web search, citations,
# source tiers. It opens http://localhost:8765 in your browser.
#
# A language model is optional. To use one, set it before launching, e.g.
#   export ANTHROPIC_API_KEY=...
# or point at a model running on this machine:
#   export WEBSURF_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
#   export WEBSURF_LLM_MODEL=llama3.1
# Without either, answers are verbatim quotes from the pages it read.

cd "$(dirname "$0")" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is not installed. Install it from https://www.python.org/downloads/"
  echo "Press return to close."
  read -r _
  exit 1
fi

PORT="${WEBSURF_PORT:-8765}"
echo "Starting WebSurf on http://localhost:$PORT"
echo "Close this window, or press Ctrl+C, to stop it."
echo

# Give the server a moment, then open a browser at it.
( sleep 2; open "http://localhost:$PORT/" >/dev/null 2>&1 ) &

python3 server.py --port "$PORT"

echo
echo "WebSurf has stopped. Press return to close."
read -r _
