"""NVIDIA NeMo Parakeet STT — LiveKit-compatible drop-in replacement for Whisper.

Runs Parakeet TDT 0.6B v2 (or any NeMo ASR model) in-process on GPU.
No separate STT server needed — same pattern as tts_kokoro.py.

Features (adopted from voice-agent reference):
  - Hallucination filter: drops common STT garbage (silence artifacts, URL patterns)
  - torch.inference_mode(): faster than no_grad() for inference-only workloads
  - Duplicate segment deduplication

Usage:
    # In model_config.yaml:
    stt:
      backend: nemo
      model_id: nvidia/parakeet-tdt-0.6b-v2

    # In model_plugins.py (auto-registered):
    @_register_stt("nemo") → this file
"""

from __future__ import annotations

import asyncio
import io
import logging
import tempfile
import os

import numpy as np
import torch
from livekit import rtc
from livekit.agents import stt, utils

logger = logging.getLogger(__name__)

# ── Hallucination filter ────────────────────────────────────────────────────
# Common garbage outputs from STT models on silence, noise, or short audio.
# Adopted from voice-agent reference (WhisperSTT._is_hallucination).
_HALLUCINATION_PATTERNS: set[str] = {
    "", "you", "thank you", "thanks", "thanks for watching",
    "thanks for listening", "thank you for watching",
    "the end", "bye", "goodbye", "bye bye",
    "subscribe", "like and subscribe", "please subscribe",
    "www", "http", ".com", ".org", ".gov",
    "uh", "um", "hmm", "huh", "ah", "oh",
}


def _is_hallucination(text: str) -> bool:
    """Check if STT output is a common hallucination/artifact."""
    t = text.strip().lower().rstrip(".")
    if t in _HALLUCINATION_PATTERNS:
        return True
    if len(t) < 3:
        return True
    if any(pat in t for pat in ("www.", "http", ".com", ".org", ".gov")):
        return True
    return False


# ── Singleton NeMo model (loaded once, reused) ──────────────────────────────
_nemo_model = None


def _get_nemo_model(model_name: str = "nvidia/parakeet-tdt-0.6b-v2"):
    """Load NeMo ASR model (singleton). First call downloads ~2.5GB."""
    global _nemo_model
    if _nemo_model is None:
        logger.info("Loading NeMo ASR model: %s (first run downloads ~2.5GB)...", model_name)

        # NeMo requires this for some checkpoints
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        import nemo.collections.asr as nemo_asr

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            _nemo_model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=model_name
            )
            _nemo_model = _nemo_model.to(device)
            _nemo_model.eval()
        except RuntimeError:
            logger.warning("GPU load failed for NeMo, falling back to CPU")
            _nemo_model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=model_name
            )
            _nemo_model = _nemo_model.to("cpu")
            _nemo_model.eval()

        logger.info("NeMo ASR loaded on %s", next(_nemo_model.parameters()).device)
    return _nemo_model


def preload_nemo_model(model_name: str = "nvidia/parakeet-tdt-0.6b-v2"):
    """Call during prewarm to load the model before any calls arrive."""
    _get_nemo_model(model_name)


class NemoSTT(stt.STT):
    """LiveKit STT plugin using NVIDIA NeMo Parakeet (in-process GPU).

    Replaces the OpenAI-compatible Whisper server approach.
    Audio frames → NeMo model → transcribed text.
    """

    def __init__(
        self,
        *,
        model: str = "nvidia/parakeet-tdt-0.6b-v2",
        language: str = "en",
    ):
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
            ),
        )
        self._model_name = model
        self._language = language

    def update_options(self, **kwargs):
        pass

    async def _recognize_impl(
        self,
        buffer,
        *,
        language=None,
        conn_options=None,
        **kwargs,
    ) -> stt.SpeechEvent:
        """Non-streaming recognition — returns SpeechEvent directly."""
        loop = asyncio.get_event_loop()
        recognition = NemoRecognition(
            buffer=buffer,
            model_name=self._model_name,
            language=language or self._language,
        )
        return await loop.run_in_executor(None, recognition._transcribe)

    async def aclose(self):
        pass


class NemoRecognition:
    """Async context manager + iterator that transcribes audio via NeMo."""

    def __init__(self, buffer, model_name: str, language: str):
        self._buffer = buffer
        self._model_name = model_name
        self._language = language
        self._event: stt.SpeechEvent | None = None

    async def __aenter__(self):
        loop = asyncio.get_event_loop()
        self._event = await loop.run_in_executor(None, self._transcribe)
        return self

    async def __aexit__(self, *args):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self) -> stt.SpeechEvent:
        if self._event is None:
            raise StopAsyncIteration
        event = self._event
        self._event = None
        return event

    def _transcribe(self) -> stt.SpeechEvent:
        """Run NeMo transcription on the audio buffer.

        Includes audio padding: if the clip is shorter than MIN_AUDIO_SECONDS,
        pad with silence so NeMo has enough context for accurate transcription.
        Short clips (< 1s) cause NeMo to hallucinate or miss words.
        """
        model = _get_nemo_model(self._model_name)

        # Extract PCM audio from LiveKit buffer
        audio_data = self._extract_audio(self._buffer)

        if audio_data is None or len(audio_data) < 1600:  # < 100ms at 16kHz
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text="", language=self._language)
                ],
            )

        # ── Audio padding: pad short clips to minimum length ──
        # NeMo struggles with clips < 1 second — pads with silence
        MIN_AUDIO_SECONDS = 1.0
        min_samples = int(MIN_AUDIO_SECONDS * 16000)
        if len(audio_data) < min_samples:
            padding = np.zeros(min_samples - len(audio_data), dtype=audio_data.dtype)
            audio_data = np.concatenate([audio_data, padding])

        # Save to temp WAV file (NeMo prefers file paths)
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
            sf.write(tmp_path, audio_data, 16000, subtype="PCM_16")

        try:
            # Suppress noisy NeMo/Lhotse warnings during transcription
            import warnings
            _lhotse_logger = logging.getLogger("lhotse")
            _nemo_logger = logging.getLogger("nemo_logger")
            _root_logger = logging.getLogger("root")
            old_lhotse = _lhotse_logger.level
            old_nemo = _nemo_logger.level
            old_root = _root_logger.level
            _lhotse_logger.setLevel(logging.ERROR)
            _nemo_logger.setLevel(logging.ERROR)
            _root_logger.setLevel(logging.ERROR)

            with torch.inference_mode(), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Lhotse.*")
                warnings.filterwarnings("ignore", message=".*non-tarred.*")
                warnings.filterwarnings("ignore", message=".*use_start_end_token.*")
                result = model.transcribe([tmp_path])

            # Restore log levels
            _lhotse_logger.setLevel(old_lhotse)
            _nemo_logger.setLevel(old_nemo)
            _root_logger.setLevel(old_root)

            # Extract text from result
            if hasattr(result[0], "text"):
                text = result[0].text
            elif isinstance(result[0], str):
                text = result[0]
            else:
                text = str(result[0])

            text = text.strip()

            # Hallucination filter — drop garbage STT output
            if _is_hallucination(text):
                logger.debug("STT hallucination dropped: %r", text)
                text = ""
            else:
                logger.info("NeMo STT: '%s'", text[:80])

        except Exception as e:
            logger.error("NeMo transcription failed: %s", e)
            text = ""
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(text=text, language=self._language)
            ],
        )

    def _extract_audio(self, buffer) -> np.ndarray | None:
        """Extract PCM audio from LiveKit audio buffer and convert to 16kHz mono float32."""
        try:
            # LiveKit buffer can be AudioBuffer or list of AudioFrames
            if hasattr(buffer, "data"):
                # Single AudioFrame
                pcm = np.frombuffer(buffer.data, dtype=np.int16)
                sample_rate = getattr(buffer, "sample_rate", 16000)
            elif hasattr(buffer, "__iter__"):
                # List of AudioFrames — concatenate
                frames = []
                sample_rate = 16000
                for frame in buffer:
                    if hasattr(frame, "data"):
                        frames.append(np.frombuffer(frame.data, dtype=np.int16))
                        sample_rate = getattr(frame, "sample_rate", sample_rate)
                    elif hasattr(frame, "frame"):
                        # SynthesizedAudio wrapper
                        frames.append(
                            np.frombuffer(frame.frame.data, dtype=np.int16)
                        )
                        sample_rate = getattr(
                            frame.frame, "sample_rate", sample_rate
                        )
                if not frames:
                    return None
                pcm = np.concatenate(frames)
            else:
                logger.warning("Unknown buffer type: %s", type(buffer))
                return None

            # Convert to float32 [-1, 1]
            audio = pcm.astype(np.float32) / 32768.0

            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)

            # Resample to 16kHz if needed (NeMo requires 16kHz)
            if sample_rate != 16000:
                try:
                    import librosa

                    audio = librosa.resample(
                        audio, orig_sr=sample_rate, target_sr=16000
                    )
                except ImportError:
                    # Simple decimation as fallback
                    ratio = sample_rate / 16000
                    indices = np.round(
                        np.arange(0, len(audio), ratio)
                    ).astype(int)
                    indices = indices[indices < len(audio)]
                    audio = audio[indices]

            return audio

        except Exception as e:
            logger.error("Audio extraction failed: %s", e)
            return None
