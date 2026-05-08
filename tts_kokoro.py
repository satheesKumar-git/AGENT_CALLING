"""Kokoro local GPU/CPU TTS — bypasses ChunkedStream, works with LiveKit 1.5.x

Features (adopted from voice-agent reference):
  - Phrase caching: pre-generates common short phrases for instant playback
  - torch.inference_mode(): faster than no_grad() for inference-only workloads
  - torch.cuda.amp.autocast(): mixed-precision for faster GPU inference
  - warmup(): call during prewarm to pre-cache common phrases
"""

from __future__ import annotations

import asyncio
import logging
import time

import torch
import numpy as np
from livekit import rtc
from livekit.agents import tts, utils

logger = logging.getLogger(__name__)

_kokoro_pipeline = None

# ── Phrase cache (pre-generated audio for common short phrases) ─────────────
# Shared across all KokoroSynthesis instances. Populated by warmup().
_phrase_cache: dict[str, list[tts.SynthesizedAudio]] = {}


def _get_pipeline():
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        logger.info("Loading Kokoro TTS model (first run downloads ~80MB)...")
        from kokoro import KPipeline
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            _kokoro_pipeline = KPipeline(lang_code="a", device=device)
        except RuntimeError:
            logger.warning("GPU load failed, falling back to CPU")
            _kokoro_pipeline = KPipeline(lang_code="a", device="cpu")
        logger.info("Kokoro loaded on %s", _kokoro_pipeline.model.device if hasattr(_kokoro_pipeline, 'model') and _kokoro_pipeline.model is not None else device)
    return _kokoro_pipeline


def warmup(voice: str = "af_heart", speed: float = 1.0):
    """Pre-generate and cache common short phrases for instant first response.

    Call during prewarm (agent_local.py _prewarm function).
    Typical call agent phrases that appear frequently.
    """
    phrases = [
        "Sure.", "Sure,", "Okay,", "Okay.", "Thank you.",
        "Got it.", "Got it,", "Hi,", "Hi.", "Hello.",
        "Yes.", "No.", "Right.", "Right,", "Alright.",
        "I see.", "I understand.", "One moment please.",
        "Let me check.", "Thank you for that information.",
        "Could you repeat that?", "I appreciate your help.",
    ]

    pipeline = _get_pipeline()
    cached = 0
    for phrase in phrases:
        key = phrase.strip().lower()
        if key in _phrase_cache:
            continue
        try:
            frames = _generate_frames(pipeline, phrase, voice, speed)
            if frames:
                _phrase_cache[key] = frames
                cached += 1
        except Exception:
            pass

    logger.info("TTS phrase cache ready: %d phrases pre-generated", len(_phrase_cache))


def _generate_frames(
    pipeline, text: str, voice: str, speed: float
) -> list[tts.SynthesizedAudio]:
    """Generate audio frames from text using Kokoro pipeline.

    Uses torch.inference_mode() and autocast for optimal GPU performance.
    """
    frames = []
    use_cuda = next(pipeline.model.parameters()).is_cuda if hasattr(pipeline, 'model') and pipeline.model is not None else False

    with torch.inference_mode():
        with torch.cuda.amp.autocast(enabled=use_cuda):
            for _, _, audio in pipeline(text, voice=voice, speed=speed):
                if audio is None:
                    continue
                pcm = (audio.cpu().numpy() * 32767).astype(np.int16)
                frame = rtc.AudioFrame(
                    data=pcm.tobytes(),
                    sample_rate=24000,
                    num_channels=1,
                    samples_per_channel=len(pcm),
                )
                frames.append(
                    tts.SynthesizedAudio(
                        request_id=utils.shortuuid("kokoro-"),
                        frame=frame,
                    )
                )
    return frames


class KokoroTTS(tts.TTS):
    def __init__(self, *, voice: str = "af_heart", speed: float = 1.0):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._voice = voice
        self._speed = speed

    def update_options(self, **kwargs):
        pass

    def synthesize(self, text, *, conn_options=None, **kwargs):
        return KokoroSynthesis(
            text=text, voice=self._voice, speed=self._speed,
        )

    def stream(self):
        return tts.StreamAdapter(tts=self, sentence_tokenizer=None)

    async def aclose(self):
        pass


class KokoroSynthesis:
    """Simple async context manager + async iterator.
    No ChunkedStream, no output_emitter — just yields SynthesizedAudio.

    Checks phrase cache first for instant playback of common phrases.
    """

    def __init__(self, text: str, voice: str, speed: float):
        self._text = text
        self._voice = voice
        self._speed = speed
        self._frames: list[tts.SynthesizedAudio] = []
        self._index = 0

    async def __aenter__(self):
        # Check phrase cache first (instant for pre-generated phrases)
        cache_key = self._text.strip().lower()
        cached = _phrase_cache.get(cache_key)
        if cached:
            logger.debug("TTS cache hit: '%s'", self._text[:40])
            self._frames = cached
        else:
            loop = asyncio.get_event_loop()
            self._frames = await loop.run_in_executor(None, self._generate)

            # Cache short phrases (≤30 chars) for future instant playback
            if self._text.strip() and len(self._text.strip()) <= 30:
                _phrase_cache[cache_key] = self._frames

        self._index = 0
        return self

    async def __aexit__(self, *args):
        # Don't clear cached frames
        if self._text.strip().lower() not in _phrase_cache:
            self._frames.clear()

    def __aiter__(self):
        return self

    async def __anext__(self) -> tts.SynthesizedAudio:
        if self._index >= len(self._frames):
            raise StopAsyncIteration
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def _generate(self) -> list[tts.SynthesizedAudio]:
        t0 = time.perf_counter()
        pipeline = _get_pipeline()
        frames = _generate_frames(pipeline, self._text, self._voice, self._speed)
        t_gen = time.perf_counter() - t0
        logger.debug("TTS gen: '%s' -> %d frames in %.2fs", self._text[:40], len(frames), t_gen)
        return frames
