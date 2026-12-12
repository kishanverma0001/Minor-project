#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "Starting FastAPI backend on http://127.0.0.1:8001 ..."
python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 &
API_PID=$!

trap 'kill $API_PID 2>/dev/null || true' EXIT

echo "Starting Node.js frontend on http://127.0.0.1:3000 ..."
node frontend/server.js
