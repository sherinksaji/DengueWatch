#!/bin/sh
set -e

export DENGUEWATCH_API_URL=http://127.0.0.1:8000/predict

echo "Starting FastAPI backend..."

python -m uvicorn api.main:app \
    --host 0.0.0.0 \
    --port 8000 &

API_PID=$!

trap 'kill "$API_PID" 2>/dev/null || true' EXIT
trap 'exit 0' TERM INT

echo "Waiting for API startup..."

python - <<'PY'
import time
import urllib.request

for _ in range(30):
    try:
        urllib.request.urlopen(
            "http://127.0.0.1:8000/health",
            timeout=2
        )
        break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("API failed to start")
PY

echo "Starting Streamlit frontend..."

python -m streamlit run front-end/app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true