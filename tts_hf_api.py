"""HuggingFace Inference API TTS — LiveKit-compatible drop-in replacement."""

from __future__ import annotations

import asyncio
import io
import logging
import wave

import httpx
import numpy as np
from livekit import rtc
from livekit.agents import tts, utils

logger = logging.getLogger(__name__)

HF_API_BASE = "https://api-inference.huggingface.co/models"

class HuggingFaceTTS(tts.TTS):
    def __init__(
        self,
        *,
        model: str = "facebook/mms-tts-eng",
        token: str | None = None,
        sample_rate: int = 16000,
        api_base: str = HF_API_BASE,
    ):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._model = model
        self._token = token or ""
        self._sample_rate = sample_rate
        self._api_url = f"{api_base}/{model}"
        self._client = httpx.AsyncClient(
            timeout=30.0,
            headers={"Authorization": f"Bearer {self._token}"} if self._token else {},
        )

    def update_options(self, *, model: str | None = None) -> None:
        if model:
            self._model = model
            self._api_url = f"{HF_API_BASE}/{model}"

    def synthesize(self, text: str, *, conn_options=None, **kwargs) -> "HFSynthesizeStream":
        return HFSynthesizeStream(
            tts=self,
            input_text=text,
            conn_options=conn_options or tts.DEFAULT_CONN_OPTIONS,
            client=self._client,
            api_url=self._api_url,
            target_sample_rate=self._sample_rate,
        )

    def stream(self) -> tts.StreamAdapter:
        return tts.StreamAdapter(tts=self, sentence_tokenizer=None)

    async def aclose(self) -> None:
        await self._client.aclose()


class HFSynthesizeStream(tts.ChunkedStream):
    def __init__(self, *, tts, input_text, client, api_url, target_sample_rate, conn_options=None):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options or tts.DEFAULT_CONN_OPTIONS)
        self._client = client
        self._api_url = api_url
        self._target_sample_rate = target_sample_rate

    async def _run(self, output_emitter) -> None:
        try:
            resp = await self._client.post(self._api_url, json={"inputs": self._input_text})

            if resp.status_code == 503:
                logger.warning("HF model loading, retrying in 10s...")
                await asyncio.sleep(10)
                resp = await self._client.post(self._api_url, json={"inputs": self._input_text})

            resp.raise_for_status()

            samples, sr = self._decode_audio(resp.content)

            if sr != self._target_sample_rate:
                samples = self._resample(samples, sr, self._target_sample_rate)
                sr = self._target_sample_rate

            if samples.dtype != np.int16:
                if np.issubdtype(samples.dtype, np.floating):
                    peak = np.max(np.abs(samples)) or 1.0
                    samples = (samples / peak * 32767).astype(np.int16)
                else:
                    samples = samples.astype(np.int16)

            frame = rtc.AudioFrame(
                data=samples.tobytes(),
                sample_rate=sr,
                num_channels=1,
                samples_per_channel=len(samples),
            )

            output_emitter.push(
                tts.SynthesizedAudio(
                    request_id=utils.shortuuid("hf-tts-"),
                    frame=frame,
                )
            )

        except Exception as e:
            logger.error(f"HF TTS failed: {e}")
            raise

    def _decode_audio(self, data: bytes) -> tuple[np.ndarray, int]:
        try:
            with io.BytesIO(data) as buf:
                with wave.open(buf, "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                    w = wf.getsampwidth()
                    if w == 2:
                        return np.frombuffer(raw, dtype=np.int16), sr
                    elif w == 4:
                        s = np.frombuffer(raw, dtype=np.int32)
                        return (s / 2147483648.0 * 32767).astype(np.int16), sr
                    return np.frombuffer(raw, dtype=np.uint8).astype(np.int16) * 256, sr
        except Exception:
            pass
        try:
            import soundfile as sf
            with io.BytesIO(data) as buf:
                samples, sr = sf.read(buf)
                if samples.ndim > 1:
                    samples = samples[:, 0]
                return samples.astype(np.float32), sr
        except Exception:
            pass
        return np.frombuffer(data, dtype=np.int16), 16000

    def _resample(self, samples, from_sr, to_sr):
        if from_sr == to_sr:
            return samples
        n_out = int(len(samples) * to_sr / from_sr)
        indices = np.linspace(0, len(samples) - 1, n_out)
        return np.interp(indices, np.arange(len(samples)), samples.astype(np.float64)).astype(samples.dtype) 