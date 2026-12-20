#!/bin/zsh
# KT-2 Web — double-click launcher for macOS.
# Starts the KT-2 web interface and opens it in your browser.
# No typing needed: just double-click this file in Finder.
# (First time only, macOS may ask: right-click -> Open -> Open.)

cd "$(dirname "$0")" || exit 1

echo "KT-2 — King's Terminal"
echo "----------------------"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  echo "First run: setting up the environment (one-off, needs internet)..."
  uv venv && uv pip install -r requirements.txt
  if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
  else
    echo
    echo "Setup did not finish — press any key to close."
    read -k 1
    exit 1
  fi
else
  PY="$(command -v python3)"
fi

echo "Starting KT-2 Web — your browser will open by itself."
echo "Keep this window open while you use KT-2; close it to stop."
echo
"$PY" -m kt2.web

echo
echo "KT-2 has stopped. Press any key to close this window."
read -k 1
