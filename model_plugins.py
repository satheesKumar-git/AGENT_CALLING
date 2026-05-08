"""Consolidated model factory functions — single source of truth.

All LiveKit plugin instances (LLM, TTS, STT, VAD) and the LangChain LLM
are created here. Every other module imports from this file.

Plug-in / plug-out (open-source models only):
  All switching is done via model_config.yaml — zero code changes.

  LLM  — All open-source servers (vLLM, Ollama, llama.cpp, TGI) expose the
         same OpenAI-compatible API. Switch by changing OPENAI_BASE_URL + LLM_MODEL.

  STT  — Registry pattern (like TTS). Switch by changing STT_BACKEND.
           whisper — OpenAI-compatible Whisper server (faster-whisper-server)
           nemo    — NVIDIA NeMo Parakeet (in-process GPU, no server needed)

  TTS  — Registry pattern. Switch by changing TTS_BACKEND.
           kokoro  — local Kokoro TTS (fast, ~100ms, 24kHz, no network)
           hf      — HuggingFace Inference API (remote, needs HF_TOKEN)

  VAD  — Silero (the open-source standard, no alternatives needed).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from livekit.plugins import openai as lk_openai
from livekit.plugins import silero

logger = logging.getLogger(__name__)

_MISSING = object()


def _require_env(key: str, default=_MISSING) -> str:
    val = os.getenv(key)
    if val:
        return val
    if default is not _MISSING:
        return default
    raise RuntimeError(
        f"Required env var {key!r} is not set. "
        f"Check .env.local and model_config.yaml."
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LLM — plug-in / plug-out via OPENAI_BASE_URL + LLM_MODEL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# All open-source LLM servers speak OpenAI-compatible API.
# No registry needed — just change the URL to switch.

_lk_llm = None


def make_llm() -> lk_openai.LLM:
    """Cached LiveKit LLM — reused across agent handoffs."""
    global _lk_llm
    if _lk_llm is None:
        base_url = _require_env("OPENAI_BASE_URL")
        model = _require_env("LLM_MODEL")
        logger.info("LLM: model=%s url=%s", model, base_url)
        _lk_llm = lk_openai.LLM(
            model=model,
            base_url=base_url,
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        )
    return _lk_llm


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TTS — plug-in / plug-out via TTS_BACKEND env var
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TTS engines have different code paths → registry pattern.

_TTS_BACKENDS = {}


def _register_tts(name: str):
    """Decorator to register a TTS backend factory."""
    def decorator(fn):
        _TTS_BACKENDS[name] = fn
        return fn
    return decorator


@_register_tts("kokoro")
def _make_kokoro_tts():
    from tts_kokoro import KokoroTTS
    return KokoroTTS(
        voice=_require_env("KOKORO_VOICE"),
        speed=float(os.getenv("KOKORO_SPEED", "1.0")),
    )


@_register_tts("hf")
def _make_hf_tts():
    from tts_hf_api import HuggingFaceTTS
    return HuggingFaceTTS(
        model=_require_env("HF_TTS_MODEL"),
        token=os.getenv("HF_TOKEN") or None,
    )


_lk_tts = None


def make_tts():
    """Cached TTS instance — reused across agent handoffs."""
    global _lk_tts
    if _lk_tts is not None:
        return _lk_tts

    backend = _require_env("TTS_BACKEND").strip().lower()
    if backend in ("huggingface",):
        backend = "hf"

    factory = _TTS_BACKENDS.get(backend)
    if factory is None:
        logger.warning(
            "Unknown TTS_BACKEND=%r — available: %s — falling back to kokoro",
            backend, ", ".join(_TTS_BACKENDS),
        )
        factory = _TTS_BACKENDS["kokoro"]

    logger.info("TTS: backend=%s", backend)
    _lk_tts = factory()
    return _lk_tts


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STT — plug-in / plug-out via STT_BACKEND env var
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STT engines have different code paths → registry pattern.
# Same design as TTS — add a new backend by:
#   1. Create stt_<name>.py with a class implementing livekit.agents.stt.STT
#   2. Add @_register_stt("<name>") below
#   3. Change model_config.yaml → stt.backend: <name>
# Done. Zero changes to agent_local.py.

_STT_BACKENDS = {}


def _register_stt(name: str):
    """Decorator to register an STT backend factory."""
    def decorator(fn):
        _STT_BACKENDS[name] = fn
        return fn
    return decorator


@_register_stt("whisper")
def _make_whisper_stt():
    """OpenAI-compatible Whisper server (faster-whisper-server on port 18001)."""
    base_url = _require_env("LOCAL_STT_URL")
    model = _require_env("WHISPER_MODEL", "Systran/faster-whisper-small.en")
    return lk_openai.STT(
        model=model,
        base_url=base_url,
        api_key=os.getenv("LOCAL_STT_API_KEY", "not-needed-local"),
        language=os.getenv("STT_LANGUAGE", "en"),
    )


@_register_stt("nemo")
def _make_nemo_stt():
    """NVIDIA NeMo Parakeet — in-process GPU (no server needed)."""
    from stt_nemo import NemoSTT
    model = os.getenv("STT_MODEL_ID", "nvidia/parakeet-tdt-0.6b-v2")
    language = os.getenv("STT_LANGUAGE", "en")
    return NemoSTT(model=model, language=language)


_lk_stt = None


def make_stt():
    """Cached STT instance — reused across agent handoffs.

    Backend is chosen by STT_BACKEND env var (set from model_config.yaml).
    Default: "whisper" (backward compatible with existing setup).
    """
    global _lk_stt
    if _lk_stt is not None:
        return _lk_stt

    backend = os.getenv("STT_BACKEND", "whisper").strip().lower()

    factory = _STT_BACKENDS.get(backend)
    if factory is None:
        logger.warning(
            "Unknown STT_BACKEND=%r — available: %s — falling back to whisper",
            backend, ", ".join(_STT_BACKENDS),
        )
        factory = _STT_BACKENDS["whisper"]

    logger.info("STT: backend=%s", backend)
    _lk_stt = factory()
    return _lk_stt


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VAD — Silero (the open-source standard)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@lru_cache(maxsize=1)
def make_vad():
    """Silero VAD with tuned parameters for insurance call agent.

    Defaults are too aggressive — cuts speech too early, misses
    the beginning of utterances. These settings:
      - min_speech_duration: ignore speech bursts < 300ms (noise/clicks)
      - min_silence_duration: wait 500ms of silence before cutting
        (gives speaker time to pause between words)
      - prefix_padding_duration: capture 300ms BEFORE speech starts
        (catches "claim" in "claim paid" that default VAD misses)
    """
    _min_speech = float(os.getenv("VAD_MIN_SPEECH_DURATION", "0.3"))
    _min_silence = float(os.getenv("VAD_MIN_SILENCE_DURATION", "0.5"))
    _prefix_pad = float(os.getenv("VAD_PREFIX_PADDING", "0.3"))
    logger.info(
        "VAD: silero (min_speech=%.1fs, min_silence=%.1fs, prefix_pad=%.1fs)",
        _min_speech, _min_silence, _prefix_pad,
    )
    return silero.VAD.load(
        min_speech_duration=_min_speech,
        min_silence_duration=_min_silence,
        prefix_padding_duration=_prefix_pad,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LangChain LLM — same plug-in/plug-out as LiveKit LLM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Used by graph_brain.py / LangGraph nodes.
# Follows the same OPENAI_BASE_URL + LLM_MODEL env vars.

_langchain_llm = None


def make_langchain_llm():
    """Lazy-initialised ChatOpenAI for LangGraph nodes. Thinking OFF — fast, cheap."""
    global _langchain_llm
    if _langchain_llm is None:
        from langchain_openai import ChatOpenAI

        base_url = _require_env("OPENAI_BASE_URL")
        model = _require_env("LLM_MODEL")
        logger.info("LangChain LLM: model=%s url=%s", model, base_url)
        _langchain_llm = ChatOpenAI(
            base_url=base_url,
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
            model=model,
            temperature=0.1,
            max_tokens=4096,
            model_kwargs={
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            },
        )
    return _langchain_llm


_langchain_llm_thinking = None


def make_langchain_llm_thinking():
    """Lazy-initialised ChatOpenAI with thinking ENABLED — for reasoning tasks.

    Used by: answer validation, correction analysis, scenario classification
    fallback, branch matching, yes/no fallback.
    Slower but more accurate for tasks that need step-by-step reasoning.
    """
    global _langchain_llm_thinking
    if _langchain_llm_thinking is None:
        from langchain_openai import ChatOpenAI

        base_url = _require_env("OPENAI_BASE_URL")
        model = _require_env("LLM_MODEL")
        logger.info("LangChain LLM (thinking ON): model=%s url=%s", model, base_url)
        _langchain_llm_thinking = ChatOpenAI(
            base_url=base_url,
            api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
            model=model,
            temperature=0.1,
            max_tokens=8192,
            model_kwargs={
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": True}
                }
            },
        )
    return _langchain_llm_thinking
