#!/bin/bash
# ── Terminal 2: Start the voice agent (after STT is running) ──
cd "$(dirname "$0")"
set -a; source .env.local 2>/dev/null; set +a

# Newer livekit-agents requires these env vars even in console fake-job mode.
# Keep defaults local and override only when user hasn't provided values.
export LIVEKIT_URL="${LIVEKIT_URL:-ws://127.0.0.1:7880}"
export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-devkey}"
export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-secret}"

echo "Starting voice agent in console mode (mic + speakers)..."
echo "You play the insurance representative."
echo "Press Ctrl+C to stop."
echo ""

python agent_local.py console
