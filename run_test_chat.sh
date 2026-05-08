#!/usr/bin/env bash
# =============================================================================
# Text chat test — starts vLLM (if needed) and runs test_chat.py
#
#   bash run_test_chat.sh
#
# test_chat.py only needs:
#   - OpenAI-compatible LLM at OPENAI_BASE_URL (default http://127.0.0.1:8000/v1)
#   - LLM_MODEL matching vLLM --model (local path or Hugging Face model id)
#   - Python deps from this repo's venv (LangChain, LangGraph, etc.)
#   - .env.local (at least OPENAI_BASE_URL + LLM_MODEL for local weights path)
#
# This script does NOT start LiveKit, Whisper, or TTS — not required for text chat.
#
# Env:
#   START_VLLM=1          Set 0 if vLLM is already running elsewhere
#   VLLM_WAIT_SEC=600     Max seconds to wait for /v1/models after starting vLLM
#   VLLM_TOOL_CALL_PARSER=hermes   (passed to vLLM; graph may use tools)
#   VLLM_EXTRA_ARGS       Extra args for vLLM (quoted string)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
export ROOT

if [[ ! -f "${ROOT}/.env.local" ]]; then
  echo "[run_test_chat] ERROR: ${ROOT}/.env.local not found." >&2
  echo "  Copy from README / create with OPENAI_BASE_URL and LLM_MODEL." >&2
  exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ROOT}/.env.local"
set +a

PY="${ROOT}/venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "[run_test_chat] ERROR: venv not found at ${ROOT}/venv — run: python3 -m venv venv && pip install -r requirements.txt" >&2
  exit 1
fi

# ── Resolve env from .env.local + model_config.yaml (same as Python entrypoints) ──
eval "$("$PY" <<PY
import os, shlex, sys
from pathlib import Path
root = Path("${ROOT}")
sys.path.insert(0, str(root))
os.chdir(root)
from model_config import bootstrap_runtime_env
bootstrap_runtime_env(root)
lm = (os.environ.get("LLM_MODEL") or "").strip()
if not lm:
    raise SystemExit(
        "[run_test_chat] LLM_MODEL empty after bootstrap — set llm.model_id in model_config.yaml"
    )
for key in ("LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
    v = os.environ.get(key)
    if v:
        print(f"export {key}={shlex.quote(v)}")
PY
)"
echo "[run_test_chat] Using LLM_MODEL=${LLM_MODEL}"

eval "$("$PY" <<'PY'
import os
from urllib.parse import urlparse

raw = (os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1").strip().rstrip("/")
p = urlparse(raw)
host = p.hostname or "127.0.0.1"
scheme = p.scheme or "http"
if p.port is not None:
    port = p.port
else:
    port = 443 if scheme == "https" else 80

model = (os.environ.get("LLM_MODEL") or "").strip()
if not model:
    raise SystemExit("LLM_MODEL is empty after resolution.")

print(f"export VLLM_BIND_HOST={host!r}")
print(f"export VLLM_BIND_PORT={port!r}")
print(f"export VLLM_MODEL_PATH={model!r}")
PY
)"

MODELS_URL="${OPENAI_BASE_URL%/}/models"
START_VLLM="${START_VLLM:-1}"
VLLM_WAIT_SEC="${VLLM_WAIT_SEC:-600}"
VLLM_STARTED=0
VLLM_PID=""

cleanup() {
  if [[ "$VLLM_STARTED" == "1" ]] && [[ -n "$VLLM_PID" ]]; then
    echo "[run_test_chat] Stopping vLLM (pid ${VLLM_PID})..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

llm_ready() {
  curl -sfS --connect-timeout 2 --max-time 5 "${MODELS_URL}" >/dev/null 2>&1
}

if llm_ready; then
  echo "[run_test_chat] LLM already up at ${MODELS_URL}"
elif [[ "$START_VLLM" != "1" ]]; then
  echo "[run_test_chat] ERROR: No server at ${MODELS_URL} and START_VLLM!=1" >&2
  exit 1
else
  if ! "$PY" -c "import vllm" 2>/dev/null; then
    echo "[run_test_chat] ERROR: vllm not installed in venv. pip install vllm (GPU) or start your own OpenAI-compatible server." >&2
    exit 1
  fi
  TOOL_PARSER="${VLLM_TOOL_CALL_PARSER:-hermes}"
  echo "[run_test_chat] Starting vLLM in background (model=${VLLM_MODEL_PATH} ${VLLM_BIND_HOST}:${VLLM_BIND_PORT})..."
  # shellcheck disable=SC2086
  "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$VLLM_MODEL_PATH" \
    --host "$VLLM_BIND_HOST" \
    --port "$VLLM_BIND_PORT" \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_PARSER" \
    ${VLLM_EXTRA_ARGS:-} &
  VLLM_PID=$!
  VLLM_STARTED=1

  echo "[run_test_chat] Waiting for ${MODELS_URL} (up to ${VLLM_WAIT_SEC}s)..."
  for ((i = 0; i < VLLM_WAIT_SEC; i++)); do
    if llm_ready; then
      echo "[run_test_chat] vLLM ready."
      break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[run_test_chat] ERROR: vLLM process exited early (check GPU / CUDA / logs above)." >&2
      exit 1
    fi
    sleep 1
    if ((i % 15 == 14)); then
      echo "[run_test_chat] ...still loading (${i}s)"
    fi
  done
  if ! llm_ready; then
    echo "[run_test_chat] ERROR: Timeout waiting for vLLM." >&2
    exit 1
  fi
fi

# ── Download embedding model if missing ──
echo "[run_test_chat] Checking embedding model..."
"$PY" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" 2>/dev/null \
  && echo "[run_test_chat] Embedding model: all-MiniLM-L6-v2 (cached)" \
  || {
    echo "[run_test_chat] Downloading embedding model: all-MiniLM-L6-v2..."
    "$PY" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
    echo "[run_test_chat] Embedding model downloaded"
  }

# ── Check embedding files ──
if [[ ! -f "${ROOT}/embeddings/scenario_embeddings.npy" ]]; then
  echo "[run_test_chat] ERROR: embeddings/scenario_embeddings.npy not found." >&2
  exit 1
fi

echo "[run_test_chat] Starting text chat (type quit to exit; Ctrl+C stops chat and vLLM if we started it)..."
"$PY" "${ROOT}/test_chat.py"
CHAT_EXIT=$?
exit "$CHAT_EXIT"
