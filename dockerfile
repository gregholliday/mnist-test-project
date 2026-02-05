# CPU-safe base; works everywhere. For GPU acceleration, see compose.yaml notes below.
FROM python:3.11-slim

WORKDIR /workspace

# Basic build deps (small, but enough for many wheels). Pillow may need libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

ENV PYTHONPATH=/workspace
CMD ["python", "-m", "src.train", "--epochs", "5", "--device", "auto"]
