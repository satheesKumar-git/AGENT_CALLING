#!/usr/bin/env bash
# =============================================================================
# RunPod: **one command** — LiveKit server + STT sidecar (optional) + Agent worker.
#
#   bash run_runpod.sh
#
# Prereqs: `.env.local` on the pod with LIVEKIT_*, OPENAI_* / LLM_MODEL
#
# Env:
#   START_LIVEKIT_SERVER=1   (default) — set 0 if LiveKit runs elsewhere
#   LIVEKIT_CONFIG=/opt/livekit.yaml — path to LiveKit server config
#   START_WHISPER_SIDECAR=1  (default) — set 0 if LOCAL_STT_URL is remote
#   WHISPER_WARMUP_SECONDS=4 wait after starting Whisper before agent connects
#   WHISPER_HOST=127.0.0.1   bind address for STT
#   WHISPER_PORT=18001        STT listen port (must match LOCAL_STT_URL)
#   WHISPER__INFERENCE_DEVICE default cpu — set cuda on GPU pods
#   WHISPER__COMPUTE_TYPE     default int8 — float16 with CUDA
#
# STT backends:
#   STT_BACKEND=whisper  → starts faster-whisper-server sidecar (default)
#   STT_BACKEND=nemo     → Parakeet runs in-process (no sidecar needed)
#
# RunPod exposed ports: 7880 (LiveKit), 3000 (browser UI), 8888 (optional)
# Internal-only ports:  8000 (vLLM), 18001 (STT), 18081 (agent health)
# =============================================================================

set -euo pipefail
cd "$(dirname "$0")"

# ── Activate venv if present (so python3 resolves to the venv's interpreter) ──
if [[ -f "venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source venv/bin/activate
fi

set -a
# shellcheck source=/dev/null
source .env.local 2>/dev/null || true
set +a

eval "$(python3 -c "
from pathlib import Path
import sys
sys.path.insert(0, str(Path('.').resolve()))
from model_config import shell_exports_for_stt
print(shell_exports_for_stt(Path('.').resolve()), end='')
")"

PIDS_TO_KILL=()
cleanup() {
  echo "[run_runpod] Shutting down background services..."
  for pid in "${PIDS_TO_KILL[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# ── 1. LiveKit server (self-hosted) ──────────────────────────────────────────
START_LIVEKIT_SERVER="${START_LIVEKIT_SERVER:-1}"
# Default: use the livekit.yaml shipped alongside this script. Fall back to
# /opt/livekit.yaml for legacy deployments. Override with LIVEKIT_CONFIG=<path>.
if [[ -z "${LIVEKIT_CONFIG:-}" ]]; then
  if [[ -f "./livekit.yaml" ]]; then
    LIVEKIT_CONFIG="$(pwd)/livekit.yaml"
  else
    LIVEKIT_CONFIG="/opt/livekit.yaml"
  fi
fi

if [[ "${START_LIVEKIT_SERVER}" == "1" ]]; then
  if ! command -v livekit-server &>/dev/null; then
    echo "[run_runpod] Installing LiveKit server..."
    curl -sSL https://get.livekit.io | bash
  fi

  if [[ ! -f "${LIVEKIT_CONFIG}" ]]; then
    echo "[run_runpod] ERROR: LiveKit config not found at ${LIVEKIT_CONFIG}" >&2
    echo "[run_runpod] Expected livekit.yaml in project dir or at /opt/livekit.yaml." >&2
    exit 1
  fi

  echo "[run_runpod] Starting LiveKit server (config: ${LIVEKIT_CONFIG})"
  livekit-server --config "${LIVEKIT_CONFIG}" &
  PIDS_TO_KILL+=($!)
  sleep 2
  if ! kill -0 "${PIDS_TO_KILL[-1]}" 2>/dev/null; then
    echo "[run_runpod] ERROR: LiveKit server failed to start — port 7880 likely in use." >&2
    exit 1
  fi
  echo "[run_runpod] LiveKit server running on port 7880"
else
  echo "[run_runpod] START_LIVEKIT_SERVER=0 — using external LIVEKIT_URL=${LIVEKIT_URL:-unset}"
fi

# ── 2. STT sidecar (only needed for Whisper backend) ────────────────────────
# When STT_BACKEND=nemo, Parakeet runs in-process inside the agent worker
# (loaded via stt_nemo.py). No separate server needed — skip this section.

STT_BACKEND="${STT_BACKEND:-whisper}"

if [[ "${STT_BACKEND}" == "nemo" ]]; then
  echo "[run_runpod] STT_BACKEND=nemo — Parakeet runs in-process (no Whisper sidecar needed)"
elif [[ "${STT_BACKEND}" == "whisper" ]]; then
  STT_MODEL="${WHISPER_MODEL:-Systran/faster-whisper-small.en}"
  WHISPER_HOST="${WHISPER_HOST:-127.0.0.1}"
  WHISPER_PORT="${WHISPER_PORT:-18001}"
  WHISPER_WARMUP_SECONDS="${WHISPER_WARMUP_SECONDS:-4}"
  START_WHISPER_SIDECAR="${START_WHISPER_SIDECAR:-1}"

  # faster_whisper_server version lookup workaround.
  SITE_PACKAGES="$(python3 -c "import site; print(next((p for p in site.getsitepackages() if p.endswith('site-packages')), ''))" 2>/dev/null || true)"
  if [[ -n "${SITE_PACKAGES}" ]] && [[ ! -f "${SITE_PACKAGES}/pyproject.toml" ]]; then
    cat > "${SITE_PACKAGES}/pyproject.toml" <<'EOF'
[project]
name = "faster-whisper-server"
version = "0.0.0"
EOF
  fi

  if [[ "${START_WHISPER_SIDECAR}" == "1" ]]; then
    echo "[run_runpod] Starting Whisper STT on ${WHISPER_HOST}:${WHISPER_PORT} (model: ${STT_MODEL})"
    FWS_MODEL_NAME="${STT_MODEL}" \
    FWS_BATCH_SIZE="${FWS_BATCH_SIZE:-1}" \
    WHISPER__MODEL="${STT_MODEL}" \
    WHISPER__INFERENCE_DEVICE="${WHISPER__INFERENCE_DEVICE:-cpu}" \
    WHISPER__COMPUTE_TYPE="${WHISPER__COMPUTE_TYPE:-int8}" \
      python3 -m uvicorn faster_whisper_server.api:app --host "${WHISPER_HOST}" --port "${WHISPER_PORT}" &
    PIDS_TO_KILL+=($!)
    sleep 1
    if ! kill -0 "${PIDS_TO_KILL[-1]}" 2>/dev/null; then
      echo "[run_runpod] ERROR: Whisper exited immediately — port ${WHISPER_PORT} likely in use." >&2
      exit 1
    fi
    echo "[run_runpod] Waiting ${WHISPER_WARMUP_SECONDS}s for STT to warm up..."
    sleep "${WHISPER_WARMUP_SECONDS}"
  else
    echo "[run_runpod] START_WHISPER_SIDECAR=0 — using LOCAL_STT_URL=${LOCAL_STT_URL:-unset}"
  fi
else
  echo "[run_runpod] STT_BACKEND=${STT_BACKEND} — assuming in-process or external STT"
fi

# ── 3. Agent worker ──────────────────────────────────────────────────────────
echo "[run_runpod] Starting LiveKit agent worker (agent_local.py start)"
echo "[run_runpod] STT=${STT_BACKEND}, TTS=${TTS_BACKEND:-kokoro}"
exec python3 agent_local.py start
