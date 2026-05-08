#!/usr/bin/env bash
# =============================================================================
# Annexmed Voice Agent — End-to-End Runner
#
#   bash run_e2e.sh          # interactive menu
#   bash run_e2e.sh chat     # text chat only (no STT/TTS/LiveKit)
#   bash run_e2e.sh voice    # full voice: LiveKit + STT + TTS + Agent
#   bash run_e2e.sh runpod   # RunPod deployment (LiveKit server + STT + Agent)
#
# Prerequisites:
#   - Python venv at ./venv with deps installed (pip install -r requirements.txt)
#   - .env.local with OPENAI_BASE_URL, LLM_MODEL, LIVEKIT_* keys
#   - model_config.yaml configured
#   - vLLM or any OpenAI-compatible LLM server running (or START_VLLM=1)
#
# Agent Flow (V2):
#   GreetingAgent → AuthAgent → ScenarioAgent (55 scenarios)
#   → answer_received gate (A/A+Q/Q classification)
#   → process_answer / UnexpectedAgent → WrapUpAgent → PostCallAgent
#
# Env overrides:
#   START_VLLM=1          Start vLLM automatically (default: 1 for chat, 0 for voice)
#   VLLM_WAIT_SEC=600     Max seconds to wait for vLLM
#   VLLM_TOOL_CALL_PARSER=hermes
#   START_LIVEKIT=1       Start LiveKit server (voice/runpod mode)
#   START_STT=1           Start Whisper STT sidecar (voice/runpod mode)
#   SCENARIO_DATA_DIR     Override scenario YAML directory
#   LOG_LEVEL=INFO        Agent log level (DEBUG for verbose)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
export ROOT

# ── Colors ──
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

log()  { echo -e "${CYAN}[run_e2e]${RESET} $*"; }
ok()   { echo -e "${GREEN}[run_e2e] ✓${RESET} $*"; }
warn() { echo -e "${YELLOW}[run_e2e] ⚠${RESET} $*"; }
err()  { echo -e "${RED}[run_e2e] ✗${RESET} $*" >&2; }

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 0. Preflight checks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

preflight() {
  log "Running preflight checks..."

  # .env.local
  if [[ ! -f "${ROOT}/.env.local" ]]; then
    err ".env.local not found."
    echo "  Copy .env.example to .env.local and fill in OPENAI_BASE_URL, LLM_MODEL, etc."
    exit 1
  fi
  ok ".env.local found"

  # Load env
  set -a
  # shellcheck source=/dev/null
  source "${ROOT}/.env.local"
  set +a

  # Python venv
  PY="${ROOT}/venv/bin/python"
  if [[ ! -x "$PY" ]]; then
    err "Python venv not found at ${ROOT}/venv"
    echo "  Run: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
  fi
  ok "Python venv found"
  export PY

  # Bootstrap model_config (resolves LLM_MODEL, OPENAI_BASE_URL, etc.)
  eval "$("$PY" <<PY
import os, shlex, sys
from pathlib import Path
root = Path("${ROOT}")
sys.path.insert(0, str(root))
os.chdir(root)
from model_config import bootstrap_runtime_env
bootstrap_runtime_env(root)
for key in ("LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
    v = os.environ.get(key)
    if v:
        print(f"export {key}={shlex.quote(v)}")
PY
)"
  if [[ -z "${LLM_MODEL:-}" ]]; then
    err "LLM_MODEL is empty after bootstrap. Set llm.model_id in model_config.yaml"
    exit 1
  fi
  ok "LLM_MODEL=${LLM_MODEL}"

  # Scenario directory
  export SCENARIO_DATA_DIR="${SCENARIO_DATA_DIR:-${ROOT}/all_55_scenarios_v4}"
  if [[ ! -d "$SCENARIO_DATA_DIR" ]]; then
    err "Scenario directory not found: ${SCENARIO_DATA_DIR}"
    echo "  Unzip all_55_scenarios_v4.zip into the project root."
    exit 1
  fi
  SCENARIO_COUNT=$(ls "${SCENARIO_DATA_DIR}"/scenario_*.yaml 2>/dev/null | wc -l)
  ok "Scenarios loaded: ${SCENARIO_COUNT} files in ${SCENARIO_DATA_DIR}"

  # Check key Python imports
  "$PY" -c "import langchain_core, langgraph, yaml" 2>/dev/null || {
    err "Missing Python dependencies. Run: pip install -r requirements.txt"
    exit 1
  }
  ok "Python dependencies OK"

  # Embedding files
  if [[ ! -f "${ROOT}/embeddings/scenario_embeddings.npy" ]]; then
    err "Embedding files not found: embeddings/scenario_embeddings.npy"
    echo "  Ensure the embeddings/ folder is in the project root."
    exit 1
  fi
  ok "Embedding files found"

  echo ""
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 0b. Download models if missing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

download_models() {
  log "Checking models..."

  # 1. Embedding model (sentence-transformers, auto-downloads on first use)
  "$PY" -c "
from sentence_transformers import SentenceTransformer
SentenceTransformer('all-MiniLM-L6-v2')
" 2>/dev/null && ok "Embedding model: all-MiniLM-L6-v2 (cached)" || {
    log "Downloading embedding model: all-MiniLM-L6-v2..."
    "$PY" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
    ok "Embedding model downloaded"
  }

  # 2. STT model — downloaded automatically by faster-whisper-server on first run
  ok "STT model: will download on first run if needed"

  # 3. LLM model — check if weights exist locally
  LLM_MODEL_PATH="${LLM_MODEL:-}"
  if [[ -n "$LLM_MODEL_PATH" ]] && [[ -d "$LLM_MODEL_PATH" ]]; then
    ok "LLM model: ${LLM_MODEL_PATH}"
  elif [[ -n "$LLM_MODEL_PATH" ]] && [[ -f "${LLM_MODEL_PATH}/config.json" ]]; then
    ok "LLM model: ${LLM_MODEL_PATH}"
  else
    LLM_HF_ID="$("$PY" -c "
import os, yaml
from pathlib import Path
d = yaml.safe_load(open(Path('${ROOT}') / 'model_config.yaml'))
print(d.get('llm', {}).get('huggingface_model_id', '') or '')
" 2>/dev/null)"
    if [[ -n "$LLM_HF_ID" ]]; then
      warn "LLM model not found locally. Download with:"
      echo "    huggingface-cli download ${LLM_HF_ID} --local-dir ${ROOT}/models/llm/${LLM_HF_ID}"
    else
      warn "LLM model path not set or not found: ${LLM_MODEL_PATH:-unset}"
    fi
  fi

  echo ""
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. vLLM management
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

VLLM_PID=""
VLLM_STARTED=0

resolve_vllm_url() {
  eval "$("$PY" <<'PY'
import os
from urllib.parse import urlparse
raw = (os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1").strip().rstrip("/")
p = urlparse(raw)
host = p.hostname or "127.0.0.1"
scheme = p.scheme or "http"
port = p.port if p.port else (443 if scheme == "https" else 80)
model = (os.environ.get("LLM_MODEL") or "").strip()
print(f"export VLLM_BIND_HOST={host!r}")
print(f"export VLLM_BIND_PORT={port!r}")
print(f"export VLLM_MODEL_PATH={model!r}")
PY
)"
  MODELS_URL="${OPENAI_BASE_URL%/}/models"
}

llm_ready() {
  curl -sfS --connect-timeout 2 --max-time 5 "${MODELS_URL}" >/dev/null 2>&1
}

start_vllm() {
  resolve_vllm_url
  VLLM_WAIT_SEC="${VLLM_WAIT_SEC:-600}"

  if llm_ready; then
    ok "LLM already running at ${MODELS_URL}"
    return 0
  fi

  if [[ "${START_VLLM:-1}" != "1" ]]; then
    err "No LLM server at ${MODELS_URL} and START_VLLM!=1"
    echo "  Start vLLM or set OPENAI_BASE_URL to a running server."
    exit 1
  fi

  if ! "$PY" -c "import vllm" 2>/dev/null; then
    err "vllm not installed. Install it or start your own OpenAI-compatible server."
    exit 1
  fi

  TOOL_PARSER="${VLLM_TOOL_CALL_PARSER:-hermes}"
  log "Starting vLLM (model=${VLLM_MODEL_PATH} on ${VLLM_BIND_HOST}:${VLLM_BIND_PORT})..."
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

  log "Waiting for vLLM (up to ${VLLM_WAIT_SEC}s)..."
  for ((i = 0; i < VLLM_WAIT_SEC; i++)); do
    if llm_ready; then
      ok "vLLM ready"
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      err "vLLM exited early — check GPU / CUDA / logs."
      exit 1
    fi
    sleep 1
    if ((i % 30 == 29)); then
      log "...still loading (${i}s)"
    fi
  done
  err "Timeout waiting for vLLM."
  exit 1
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. STT (Whisper) management
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STT_PID=""
STT_STARTED=0

start_stt() {
  if [[ "${START_STT:-1}" != "1" ]]; then
    log "START_STT=0 — using external STT at LOCAL_STT_URL=${LOCAL_STT_URL:-unset}"
    return 0
  fi

  # Resolve STT config from model_config
  eval "$("$PY" -c "
from pathlib import Path
import sys
sys.path.insert(0, str(Path('.').resolve()))
from model_config import shell_exports_for_stt
print(shell_exports_for_stt(Path('.').resolve()), end='')
")"

  STT_MODEL="${WHISPER_MODEL:-Systran/faster-whisper-small.en}"
  WHISPER_HOST="${WHISPER_HOST:-127.0.0.1}"
  WHISPER_PORT="${WHISPER_PORT:-18001}"
  WHISPER_WARMUP="${WHISPER_WARMUP_SECONDS:-4}"

  # faster_whisper_server version workaround
  SITE_PACKAGES="$("$PY" -c "import site; print(next((p for p in site.getsitepackages() if p.endswith('site-packages')), ''))" 2>/dev/null || true)"
  if [[ -n "$SITE_PACKAGES" ]] && [[ ! -f "${SITE_PACKAGES}/pyproject.toml" ]]; then
    cat > "${SITE_PACKAGES}/pyproject.toml" <<'EOF'
[project]
name = "faster-whisper-server"
version = "0.0.0"
EOF
  fi

  log "Starting Whisper STT on ${WHISPER_HOST}:${WHISPER_PORT} (model: ${STT_MODEL})..."
  FWS_MODEL_NAME="$STT_MODEL" \
  FWS_BATCH_SIZE="${FWS_BATCH_SIZE:-1}" \
  WHISPER__MODEL="$STT_MODEL" \
  WHISPER__INFERENCE_DEVICE="${WHISPER__INFERENCE_DEVICE:-cpu}" \
  WHISPER__COMPUTE_TYPE="${WHISPER__COMPUTE_TYPE:-int8}" \
    "$PY" -m uvicorn faster_whisper_server.api:app \
      --host "$WHISPER_HOST" --port "$WHISPER_PORT" &
  STT_PID=$!
  STT_STARTED=1
  sleep 1

  if ! kill -0 "$STT_PID" 2>/dev/null; then
    err "Whisper STT failed to start — port ${WHISPER_PORT} likely in use."
    exit 1
  fi
  log "Waiting ${WHISPER_WARMUP}s for STT warmup..."
  sleep "$WHISPER_WARMUP"
  ok "Whisper STT running"
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. LiveKit server management
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LIVEKIT_PID=""
LIVEKIT_STARTED=0

start_livekit() {
  if [[ "${START_LIVEKIT:-1}" != "1" ]]; then
    log "START_LIVEKIT=0 — using external LIVEKIT_URL=${LIVEKIT_URL:-unset}"
    return 0
  fi

  LIVEKIT_CONFIG="${LIVEKIT_CONFIG:-${ROOT}/livekit.yaml}"

  if ! command -v livekit-server &>/dev/null; then
    log "Installing LiveKit server..."
    curl -sSL https://get.livekit.io | bash
  fi

  if [[ ! -f "$LIVEKIT_CONFIG" ]]; then
    err "LiveKit config not found: ${LIVEKIT_CONFIG}"
    echo "  Copy livekit.yaml and configure API keys."
    exit 1
  fi

  log "Starting LiveKit server (config: ${LIVEKIT_CONFIG})..."
  livekit-server --config "$LIVEKIT_CONFIG" &
  LIVEKIT_PID=$!
  LIVEKIT_STARTED=1
  sleep 2

  if ! kill -0 "$LIVEKIT_PID" 2>/dev/null; then
    err "LiveKit server failed — port 7880 likely in use."
    exit 1
  fi
  ok "LiveKit server running on port 7880"
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Cleanup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

cleanup() {
  echo ""
  log "Shutting down..."
  [[ "$VLLM_STARTED" == "1" ]] && [[ -n "$VLLM_PID" ]] && {
    log "Stopping vLLM (pid ${VLLM_PID})..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  }
  [[ "$STT_STARTED" == "1" ]] && [[ -n "$STT_PID" ]] && {
    log "Stopping STT (pid ${STT_PID})..."
    kill "$STT_PID" 2>/dev/null || true
    wait "$STT_PID" 2>/dev/null || true
  }
  [[ "$LIVEKIT_STARTED" == "1" ]] && [[ -n "$LIVEKIT_PID" ]] && {
    log "Stopping LiveKit (pid ${LIVEKIT_PID})..."
    kill "$LIVEKIT_PID" 2>/dev/null || true
    wait "$LIVEKIT_PID" 2>/dev/null || true
  }
  ok "All services stopped."
}
trap cleanup EXIT INT TERM

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mode: CHAT (text only — no STT/TTS/LiveKit)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

run_chat() {
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo -e "${BOLD}  MODE: TEXT CHAT${RESET}"
  echo -e "${DIM}  Services: vLLM only (no STT, no TTS, no LiveKit)${RESET}"
  echo -e "${DIM}  Script:   test_chat.py (uses same agents as agent_local.py)${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""

  start_vllm

  echo ""
  log "Starting text chat..."
  log "You play the insurance representative. Type 'quit' to exit."
  echo ""
  "$PY" "${ROOT}/test_chat.py"
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mode: VOICE (full stack — LiveKit + STT + TTS + Agent)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

run_voice() {
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo -e "${BOLD}  MODE: VOICE (console — mic + speakers)${RESET}"
  echo -e "${DIM}  Services: vLLM + STT (Whisper) + LiveKit + Agent${RESET}"
  echo -e "${DIM}  Script:   agent_local.py console${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""

  # LiveKit env defaults
  export LIVEKIT_URL="${LIVEKIT_URL:-ws://127.0.0.1:7880}"
  export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-devkey}"
  export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-secret}"

  start_vllm
  start_livekit
  start_stt

  echo ""
  log "Starting voice agent in console mode..."
  log "You play the insurance representative. Speak into your mic."
  log "Press Ctrl+C to stop."
  echo ""
  "$PY" "${ROOT}/agent_local.py" console
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mode: VOICE-DEV (agent worker connects to external LiveKit)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

run_voice_dev() {
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo -e "${BOLD}  MODE: VOICE-DEV (agent worker → external LiveKit)${RESET}"
  echo -e "${DIM}  Services: vLLM + STT + Agent worker${RESET}"
  echo -e "${DIM}  Script:   agent_local.py dev${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""

  export LIVEKIT_URL="${LIVEKIT_URL:-ws://127.0.0.1:7880}"
  export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-devkey}"
  export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-secret}"
  export START_LIVEKIT=0

  start_vllm
  start_stt

  echo ""
  log "Starting agent worker (dev mode)..."
  echo ""
  "$PY" "${ROOT}/agent_local.py" dev
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mode: RUNPOD (production — LiveKit server + STT + Agent worker)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

run_runpod() {
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo -e "${BOLD}  MODE: RUNPOD (production deployment)${RESET}"
  echo -e "${DIM}  Services: LiveKit server + STT + Agent worker${RESET}"
  echo -e "${DIM}  Script:   agent_local.py start${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""

  export LIVEKIT_URL="${LIVEKIT_URL:-ws://127.0.0.1:7880}"
  export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-devkey}"
  export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-secret}"

  # vLLM assumed already running on RunPod
  resolve_vllm_url
  if ! llm_ready; then
    warn "LLM not yet available at ${MODELS_URL} — agent will retry on connect"
  else
    ok "LLM available at ${MODELS_URL}"
  fi

  start_livekit
  start_stt

  echo ""
  log "Starting agent worker (production)..."
  echo ""
  exec "$PY" "${ROOT}/agent_local.py" start
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Interactive menu
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

show_menu() {
  echo ""
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo -e "${BOLD}  ANNEXMED VOICE AGENT — E2E LAUNCHER${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""
  echo -e "  ${BOLD}1)${RESET} ${CYAN}chat${RESET}       Text chat (vLLM only, no audio)"
  echo -e "  ${BOLD}2)${RESET} ${CYAN}voice${RESET}      Full voice (LiveKit + STT + TTS + Agent)"
  echo -e "  ${BOLD}3)${RESET} ${CYAN}voice-dev${RESET}  Agent worker → external LiveKit"
  echo -e "  ${BOLD}4)${RESET} ${CYAN}runpod${RESET}     Production (LiveKit server + STT + Agent)"
  echo -e "  ${BOLD}5)${RESET} ${DIM}quit${RESET}"
  echo ""
  echo -e "${YELLOW}───────────────────────────────────────────────────────────${RESET}"
  echo -e "${DIM}  Services per mode:${RESET}"
  echo -e "${DIM}  chat      = vLLM${RESET}"
  echo -e "${DIM}  voice     = vLLM + LiveKit + Whisper STT + TTS${RESET}"
  echo -e "${DIM}  voice-dev = vLLM + Whisper STT (LiveKit external)${RESET}"
  echo -e "${DIM}  runpod    = LiveKit + Whisper STT (vLLM assumed running)${RESET}"
  echo -e "${YELLOW}═══════════════════════════════════════════════════════════${RESET}"
  echo ""
  read -rp "  Select mode [1-5]: " choice
  case "$choice" in
    1|chat)      MODE="chat" ;;
    2|voice)     MODE="voice" ;;
    3|voice-dev) MODE="voice-dev" ;;
    4|runpod)    MODE="runpod" ;;
    5|quit|q)    echo "Bye."; exit 0 ;;
    *)           err "Invalid choice: $choice"; exit 1 ;;
  esac
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MODE="${1:-}"

if [[ -z "$MODE" ]]; then
  show_menu
fi

preflight
download_models

case "$MODE" in
  chat)      run_chat ;;
  voice)     run_voice ;;
  voice-dev) run_voice_dev ;;
  runpod)    run_runpod ;;
  *)         err "Unknown mode: $MODE"; echo "Usage: $0 [chat|voice|voice-dev|runpod]"; exit 1 ;;
esac
