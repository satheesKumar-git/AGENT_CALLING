#!/bin/bash
# ── Terminal 1: Start local Whisper STT server on CPU ──
# Run with: bash ./run_stt.sh (do not run with python).
cd "$(dirname "$0")"
set -a; source .env.local 2>/dev/null; set +a
# Apply model_config.yaml (HF model id + HF_HOME) over .env
eval "$(python3 -c "
from pathlib import Path
import sys
sys.path.insert(0, str(Path('.').resolve()))
from model_config import shell_exports_for_stt
print(shell_exports_for_stt(Path('.').resolve()), end='')
")"

echo "Starting Whisper STT on CPU (port ${WHISPER_PORT:-18001})..."
echo "Model: ${WHISPER_MODEL:?Set stt.huggingface_model_id in model_config.yaml}"
echo "First run may download weights from Hugging Face. Be patient."
echo ""

# Work around faster_whisper_server version lookup bug:
# it expects pyproject.toml at site-packages root.
SITE_PACKAGES="$(python -c "import site; print(next((p for p in site.getsitepackages() if p.endswith('site-packages')), ''))" 2>/dev/null)"
if [ -n "$SITE_PACKAGES" ] && [ ! -f "$SITE_PACKAGES/pyproject.toml" ]; then
  cat > "$SITE_PACKAGES/pyproject.toml" <<'EOF'
[project]
name = "faster-whisper-server"
version = "0.0.0"
EOF
fi

STT_MODEL="${WHISPER_MODEL:?WHISPER_MODEL unset — run model_config bootstrap (see model_config.yaml)}"

# Newer faster_whisper_server expects FWS_* env keys.
# Keep WHISPER__* keys too for compatibility with older builds.
FWS_MODEL_NAME="$STT_MODEL" \
FWS_BATCH_SIZE=1 \
WHISPER__MODEL="$STT_MODEL" \
WHISPER__INFERENCE_DEVICE=cpu \
WHISPER__COMPUTE_TYPE=int8 \
python -m uvicorn faster_whisper_server.api:app --host 0.0.0.0 --port "${WHISPER_PORT:-18001}"
