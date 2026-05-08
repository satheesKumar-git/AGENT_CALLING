# Annexmed Voice Agent

AI voice agent that calls insurance companies to follow up on medical claims.
Uses LiveKit for real-time voice, LangGraph for call flow, and 55 YAML scenarios
for deterministic question branching.

## Architecture

```
Your laptop (browser + mic)
    ↓ WebRTC (wss://)
LiveKit server (self-hosted, port 7880)
    ↓ WebRTC
RunPod agent worker
    ├── agent_local.py     — LiveKit agent (voice I/O + handoffs)
    ├── graph_brain.py     — LangGraph state machine (call flow)
    ├── scenario_engine.py — 55 YAML scenarios (question branching)
    ├── model_plugins.py   — All model factories (LLM, STT, TTS, VAD)
    ├── tts_kokoro.py      — Kokoro local GPU TTS (primary)
    ├── tts_hf_api.py      — HuggingFace API TTS (backup)
    ├── vLLM               — Qwen2.5-7B-Instruct (port 8000)
    └── faster-whisper     — Whisper STT (port 18001)
```

## RunPod Setup (Step by Step)

### Prerequisites
- RunPod GPU pod with exposed ports: **7880**, **3000**, **8888**
- vLLM running on the same pod with Qwen2.5-7B-Instruct

### Step 1: Clone project to RunPod

Upload or clone the project to your RunPod pod (e.g. `/workspace/call_code/`).

### Step 2: Install Python dependencies

```bash
cd /workspace/call_code
pip install -r requirements.txt
```

> **Note:** On RunPod GPU templates, `torch` is usually pre-installed.
> If not, the requirements.txt will install it.

### Step 3: Set up LiveKit server

```bash
# Install LiveKit server binary
curl -sSL https://get.livekit.io | bash

# Copy the config template and edit your API keys
cp livekit.yaml /opt/livekit.yaml
nano /opt/livekit.yaml
```

In `/opt/livekit.yaml`, change the `keys:` section to your own random strings:
```yaml
keys:
  YourAPIKey1234567890: YourSecretAbcDef1234567890
```

### Step 4: Configure .env.local

Edit `.env.local` and fill in:

```bash
# 1. Set your LiveKit API key/secret (MUST match /opt/livekit.yaml)
LIVEKIT_API_KEY=YourAPIKey1234567890
LIVEKIT_API_SECRET=YourSecretAbcDef1234567890

# 2. Set your RunPod pod ID for browser access
#    Find it: RunPod dashboard → pod → Connect → proxy URL
LIVEKIT_PUBLIC_URL=wss://<YOUR-POD-ID>-7880.proxy.runpod.net

# 3. Verify LLM model path matches your vLLM setup
LLM_MODEL=/workspace/models/Qwen2.5-7B-Instruct
```

### Step 5: Start everything (one command)

```bash
bash run_runpod.sh
```

This starts (in order):
1. LiveKit server on port 7880
2. Whisper STT sidecar on port 18001
3. Agent worker connecting to LiveKit

### Step 6: Connect from your laptop

On your laptop, start the browser token server:
```bash
cd /path/to/call_code
uvicorn livekit_client.serve:app --host 0.0.0.0 --port 3000
```

Open your browser:
```
http://localhost:3000/?room=claim-demo
```

Click "Connect & microphone" — you're now talking to the agent.

## Call Flow

```
GreetingAgent  →  AuthAgent  →  ScenarioAgent (loop)  →  WrapUpAgent
     │                │               │                        │
     │           verify patient    ask questions           summarize
     │           & claim info     from YAML scenario       & goodbye
     │                │               │
     └── hand_to_auth ┘    graph.ainvoke() for
                           classification &
                           deterministic branching
```

## Port Map (RunPod)

| Port  | Service              | Exposed? | Who connects          |
|-------|---------------------|----------|-----------------------|
| 7880  | LiveKit server       | YES      | Agent (local) + browser (proxy) |
| 3000  | Browser UI (token)   | YES      | Your browser          |
| 8888  | Jupyter/monitoring   | YES      | You (SSH/web)         |
| 8000  | vLLM                 | No       | Agent only (localhost) |
| 18001 | Whisper STT          | No       | Agent only (localhost) |
| 18081 | Agent health check   | No       | Internal only          |

## Switching Models (Zero Code Changes)

Edit `.env.local` — all switching is via environment variables:

| What        | Variables                        | Example                              |
|-------------|----------------------------------|--------------------------------------|
| LLM server  | OPENAI_BASE_URL + LLM_MODEL      | Ollama: `http://localhost:11434/v1`  |
| STT model   | LOCAL_STT_URL + WHISPER_MODEL     | Large: `Systran/faster-whisper-large-v3` |
| TTS engine  | TTS_BACKEND                       | `kokoro` (local) or `hf` (API)      |

## Project Structure

```
agent_local.py        # Main entry point — LiveKit agent with handoffs
graph_brain.py        # LangGraph state machine (call brain)
scenario_engine.py    # Loads 55 YAML scenarios, deterministic branching
model_plugins.py      # Single source of truth for all model factories
model_config.py       # Env bootstrap (.env.local → model_config.yaml)
model_config.yaml     # YAML model config (all nulled, .env.local wins)
test_data.py          # Demo claim/patient/provider data
tts_kokoro.py         # Kokoro local TTS (primary, GPU)
tts_hf_api.py         # HuggingFace API TTS (backup)
livekit.yaml          # LiveKit server config template
.env.local            # Runtime config (DO NOT COMMIT)
.env.example          # Template for .env.local
requirements.txt      # Python dependencies
Dockerfile            # Container build (CPU; RunPod uses direct install)
run_runpod.sh         # One-command startup: LiveKit + STT + Agent
run_agent.sh          # Local dev: agent in console mode
run_stt.sh            # Local dev: standalone STT server
all_scenarios/        # 55 YAML scenario files
livekit_client/       # Browser WebRTC client + token server
lang_graph/           # Option B architecture (separate, experimental)
_unused/              # Archived files not part of runtime
```

## lang_graph/ (Option B — Experimental)

Alternative architecture where LangGraph owns the entire conversation flow
and LiveKit is just a voice renderer. Not used in production. See
`lang_graph/README.md` for details.
