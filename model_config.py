"""Central model + Hugging Face hub config (``model_config.yaml``).

Load order
  1. ``.env.local`` then ``.env`` (dotenv)
  2. ``model_config.yaml`` — overrides listed env vars (plug-in IDs / cache paths)

LLM / vLLM: YAML ``llm.openai_*`` and ``model_id`` set ``OPENAI_BASE_URL``,
``OPENAI_API_KEY``, and ``LLM_MODEL``. **Keep those env names** — the agent uses
OpenAI-*compatible* HTTP to reach vLLM (not necessarily api.openai.com).

YAML ``llm.huggingface_model_id`` sets ``LLM_HUGGINGFACE_MODEL_ID`` (optional notes for
provisioning vLLM). The agent does not download LLM weights; use ``huggingface-cli download``
into ``models/llm`` (or your configured path) on the host.

Call ``bootstrap_runtime_env(project_root)`` early in ``agent_local.py`` and
``graph_brain*.py`` so ``os.environ`` is ready before LLM/STT clients are built.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_CONFIG_NAME = "model_config.yaml"


def _setenv(key: str, value: Any) -> None:
    if value is None or value == "":
        return
    os.environ[key] = str(value)


def _apply_huggingface_hub(cfg: dict[str, Any]) -> None:
    if not cfg:
        return
    _setenv("HF_HOME", cfg.get("hf_home"))
    _setenv("HUGGINGFACE_HUB_CACHE", cfg.get("hub_cache"))


def _apply_stt(cfg: dict[str, Any]) -> None:
    if not cfg:
        return
    # Backend selection (whisper, nemo, etc.)
    _setenv("STT_BACKEND", cfg.get("backend"))
    # NeMo model ID (for backend=nemo)
    _setenv("STT_MODEL_ID", cfg.get("model_id"))
    # Whisper model ID (for backend=whisper or fallback)
    _setenv("WHISPER_MODEL", cfg.get("huggingface_model_id"))
    _setenv("STT_LANGUAGE", cfg.get("language"))
    _setenv("WHISPER__INFERENCE_DEVICE", cfg.get("inference_device"))
    _setenv("WHISPER__COMPUTE_TYPE", cfg.get("compute_type"))


def _apply_tts(cfg: dict[str, Any]) -> None:
    if not cfg:
        return
    _setenv("TTS_BACKEND", cfg.get("backend"))
    _setenv("HF_TTS_MODEL", cfg.get("huggingface_model_id"))
    _setenv("KOKORO_VOICE", cfg.get("kokoro_voice"))
    if (sp := cfg.get("kokoro_speed")) is not None:
        _setenv("KOKORO_SPEED", sp)


def _apply_llm(cfg: dict[str, Any]) -> None:
    if not cfg:
        return
    if cfg.get("enabled") is False:
        return
    _setenv("OPENAI_BASE_URL", cfg.get("openai_base_url"))
    _setenv("OPENAI_API_KEY", cfg.get("openai_api_key"))
    _setenv("LLM_MODEL", cfg.get("model_id"))
    # HF Hub source for weights (download happens on vLLM host / image build, not in agent_local)
    _setenv("LLM_HUGGINGFACE_MODEL_ID", cfg.get("huggingface_model_id"))
    _setenv("LLM_HUGGINGFACE_REVISION", cfg.get("huggingface_revision"))


def _apply_embedding(cfg: dict[str, Any]) -> None:
    if not cfg:
        return
    _setenv("EMBEDDING_MODEL", cfg.get("model_name"))
    _setenv("EMBEDDING_THRESHOLD", cfg.get("threshold"))
    _setenv("EMBEDDING_TOP_K", cfg.get("top_k"))


def _resolve_llm_model_path(root: Path) -> None:
    """Turn relative in-repo ``LLM_MODEL`` paths absolute; leave Hugging Face ids unchanged."""
    m = (os.getenv("LLM_MODEL") or "").strip()
    if not m or "://" in m:
        return
    if m.startswith("/"):
        return
    candidate = (root / m).resolve()
    if candidate.exists():
        os.environ["LLM_MODEL"] = str(candidate)


def bootstrap_runtime_env(project_root: Path | None = None) -> None:
    """Load dotenv then ``model_config.yaml`` from *project_root*."""
    root = project_root or Path(__file__).resolve().parent
    load_dotenv(root / ".env.local")
    load_dotenv(root / ".env", override=False)

    path = root / _CONFIG_NAME
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        _apply_huggingface_hub(data.get("huggingface_hub") or {})
        _apply_stt(data.get("stt") or {})
        _apply_tts(data.get("tts") or {})
        _apply_llm(data.get("llm") or {})
        _apply_embedding(data.get("embedding") or {})

    _resolve_llm_model_path(root)


def whisper_model_for_shell(project_root: Path | None = None) -> str:
    """Resolve WHISPER_MODEL after bootstrap (for ``run_stt.sh``)."""
    root = project_root or Path(__file__).resolve().parent
    bootstrap_runtime_env(root)
    w = (os.getenv("WHISPER_MODEL") or "").strip()
    if not w:
        raise RuntimeError(
            "WHISPER_MODEL is not set. Define stt.huggingface_model_id in model_config.yaml "
            "or WHISPER_MODEL in .env.local."
        )
    return w


def shell_exports_for_stt(project_root: Path | None = None) -> str:
    """Bash ``export`` lines for STT + HF cache (source after ``.env.local`` if you want yaml to win)."""
    root = project_root or Path(__file__).resolve().parent
    bootstrap_runtime_env(root)
    keys = ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "WHISPER_MODEL", "STT_BACKEND", "STT_MODEL_ID")
    lines: list[str] = []
    for k in keys:
        v = os.environ.get(k)
        if v:
            lines.append(f"export {k}={shlex.quote(v)}")
    return "\n".join(lines) + ("\n" if lines else "")
