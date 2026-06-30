FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app/ /app/app/

RUN mkdir -p /app/models

WORKDIR /app

ENV MODELS_DIR=/app/models \
    DEFAULT_MODEL=small \
    DEVICE=cpu \
    COMPUTE_TYPE=int8 \
    CPU_THREADS=4 \
    POOL_SIZE=4 \
    MAX_CONCURRENT=8

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
