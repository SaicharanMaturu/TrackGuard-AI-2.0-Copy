FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRACKGUARD_MODEL_PATH=/app/models/yolox_nano.onnx \
    TRACKGUARD_STORAGE_DIR=/app/backend/storage

WORKDIR /app

# Install ffmpeg for browser-compatible H.264 MP4 output and minimal OpenCV runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY trackguard/ ./trackguard/
COPY backend/ ./backend/
COPY samples/ ./samples/
COPY pyproject.toml .

# Pre-fetch lightweight YOLOX-Nano ONNX weights (3.66 MB) so runtime works out of the box
RUN python -c "from trackguard.detector.yolox_onnx import YOLOXOnnxDetector; YOLOXOnnxDetector('/app/models/yolox_nano.onnx')"

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
