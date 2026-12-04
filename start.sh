#!/bin/sh

echo ""
echo "=========================================="
echo "          DengueWatch API"
echo "=========================================="
echo ""
echo "Health Check:"
echo "  http://localhost:8000/health"
echo ""
echo "Swagger Documentation:"
echo "  http://localhost:8000/docs"
echo ""
echo "Example Prediction:"
echo "  http://localhost:8000/predict?target_week=2020-03-23"
echo ""
echo "=========================================="

exec python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
