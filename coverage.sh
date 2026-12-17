#!/bin/bash
# Calculates test coverage inside a Docker container
echo "Calculating test coverage in Docker container..."
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -e COVERAGE_FILE=/tmp/.coverage -e PYTHONPATH=/app:/app/executor_v2.0/wtrain/app -v "$(pwd)":/app -w /app python:3.10-slim bash -c "apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision pytest pytest-cov pydantic pyyaml loguru rich setproctitle wredis wpipe 'wyolo>=2.2.18' && pytest -p no:cacheprovider --cov=executor_v2.0/wtrain/app --cov-report=term-missing tests/"
