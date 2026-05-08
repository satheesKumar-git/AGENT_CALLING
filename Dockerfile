# Annexmed Voice Agent — Docker image
#
# CPU-only image. For RunPod GPU pods, install directly on the pod instead
# (PyTorch + CUDA are pre-installed on RunPod templates).
#
#   docker build -t annexmed-agent -f Dockerfile .
#   docker run --env-file .env.local annexmed-agent
#
# Required env vars: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET,
#                    OPENAI_BASE_URL (vLLM endpoint)
#
# With Whisper STT sidecar on the same container:
#   docker run --env-file .env.local annexmed-agent bash run_runpod.sh

FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

RUN chmod +x run_runpod.sh

ENV PYTHONUNBUFFERED=1

CMD ["python", "agent_local.py", "start"]
