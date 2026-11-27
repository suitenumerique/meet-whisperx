"""Batched Nemotron Transcribe FP8 client for pyannoteAI."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
import logging
from time import perf_counter
import wave

import httpx
from pyannoteai.stt import STT
from stt_audio import clip_samples

logger = logging.getLogger("pyanote")
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8"
TRANSCRIPTION_PROMPT = (
    "Transcribe the audio word for word in the original languages. Preserve fillers, "
    "hesitations, repetitions, false starts, and language switches. Preserve the exact "
    "names, numbers, and units you hear. Use punctuation and capitalization. "
    "Return only the transcript, without translation, paraphrase, or invented words. You should expect to have only one speaker in the audio you receive. It's likely to be in French and use a lot of administrative Jargon / accronimes that you should transcribe properly."
)


def wav_data_url(audio, sample_rate):
    pcm = (audio * 32768).round().clip(-32768, 32767).astype("<i2")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + b64encode(buffer.getvalue()).decode("ascii")


class BatchedNemotronSTT(STT):
    id = MODEL_ID
    sample_rate = 16000
    target_max_duration = 60 * 5

    def __init__(
        self,
        batch_size=8,
        *,
        base_url,
        context_terms=(),
        context=None,
        word_timestamps=True,
    ):
        if batch_size < 1:
            raise ValueError("STT batch size must be at least 1")
        self.batch_size = batch_size
        self.audio_duration = None
        self.word_timestamps = word_timestamps
        self.unaligned_transcripts = []
        self.base_url = base_url.rstrip("/")
        self.prompt = TRANSCRIPTION_PROMPT
        if context or context_terms:
            self.prompt += "\nUse the hints below only to disambiguate what is spoken."
        if context:
            self.prompt += "\nRecording context: " + context
        if context_terms:
            self.prompt += "\nContext terms: " + ", ".join(context_terms)
        self._client = httpx.Client(
            timeout=300,
            limits=httpx.Limits(
                max_connections=batch_size, max_keepalive_connections=batch_size
            ),
            trust_env=False,
        )
        self._executor = ThreadPoolExecutor(max_workers=batch_size)

    def close(self):
        self._executor.shutdown()
        self._client.close()

    def _transcribe_clip(
        self, bounds, *, waveform, word_timestamps, keep_special_tokens
    ):
        start, end = bounds
        offset = start / self.sample_rate
        end_time = end / self.sample_rate
        encode_started = perf_counter()
        url = wav_data_url(waveform[start:end], self.sample_rate)
        encode_elapsed = perf_counter() - encode_started
        body = {
            "model": self.id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {"type": "audio_url", "audio_url": {"url": url}},
                    ],
                }
            ],
            "temperature": 0,
            "top_p": 1,
            "seed": 0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": not (word_timestamps or keep_special_tokens),
            "spaces_between_special_tokens": False,
        }
        if word_timestamps:
            body["mm_processor_kwargs"] = {"capture_ctc_timestamps": True}
        try:
            logger.debug(
                "Sending Nemotron clip %.3f–%.3fs (WAV prepared in %.3fs)",
                offset,
                end_time,
                encode_elapsed,
            )
            request_started = perf_counter()
            response = self._client.post(f"{self.base_url}/chat/completions", json=body)
            request_elapsed = perf_counter() - request_started
            logger.debug(
                "Nemotron clip %.3f–%.3fs returned HTTP %d in %.3fs",
                offset,
                end_time,
                response.status_code,
                request_elapsed,
            )
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"unexpected finish reason: {choice['finish_reason']}")
            text = (choice["message"]["content"] or "").strip()
            words = []
            if word_timestamps:
                alignment = result.get("ctc_timestamps")
                if alignment is None:
                    raise ValueError(
                        "missing CTC timestamps; check the NeMo middleware"
                    )
                if alignment["error"] is not None:
                    raise ValueError(f"CTC alignment failed: {alignment['error']}")
                words = [
                    (
                        min(end_time, offset + float(word["start"])),
                        min(end_time, offset + float(word["end"])),
                        word["word"].strip(),
                    )
                    for word in alignment["words"]
                ]
        except (
            httpx.HTTPError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as error:
            raise RuntimeError(
                f"Nemotron request failed at {offset:.3f}s: {error}"
            ) from error

        return (
            {"start": offset, "end": end_time, "text": text},
            words,
            encode_elapsed,
            request_elapsed,
        )

    def _transcribe(
        self,
        waveform,
        cut_points=None,
        *,
        word_timestamps=False,
        keep_special_tokens=False,
    ):
        prep_started = perf_counter()
        duration = len(waveform) / self.sample_rate
        self.audio_duration = duration
        clips = clip_samples(
            len(waveform), cut_points, self.sample_rate, self.target_max_duration
        )
        logger.debug(
            "Prepared %d Nemotron clips from %.3fs of audio in %.3fs",
            len(clips),
            duration,
            perf_counter() - prep_started,
        )
        if not clips:
            return [], []
        started = perf_counter()
        logger.info(
            "Starting Nemotron FP8 ASR (clips=%d, batch_size=%d, endpoint=%s)",
            len(clips),
            self.batch_size,
            self.base_url,
        )
        transcribe_clip = partial(
            self._transcribe_clip,
            waveform=waveform,
            word_timestamps=word_timestamps,
            keep_special_tokens=keep_special_tokens,
        )
        # vLLM schedules concurrent requests together. Consume results in clip order.
        segments = []
        words = []
        max_encode = max_request = 0.0
        for segment, clip_words, encode_time, request_time in self._executor.map(
            transcribe_clip, clips
        ):
            segments.append(segment)
            words.extend(clip_words)
            max_encode = max(max_encode, encode_time)
            max_request = max(max_request, request_time)

        elapsed = perf_counter() - started
        logger.info(
            "Nemotron FP8 ASR finished in %.2fs (audio=%.2fs, RTFx=%.2f, "
            "word_timestamps=%s, max_wav_encode=%.3fs, max_http_request=%.3fs)",
            elapsed,
            duration,
            duration / elapsed,
            word_timestamps,
            max_encode,
            max_request,
        )
        return segments, words

    def transcribe(self, waveform):
        segments, _ = self._transcribe(waveform)
        return segments

    def apply(self, file, cut_points=None):
        started = perf_counter()
        logger.debug("Entered Nemotron STT.apply")
        try:
            source = file["waveform"]
            waveform = source.squeeze(0).cpu().numpy()
            logger.debug(
                "Nemotron STT waveform ready on CPU in %.3fs (source_device=%s, samples=%d)",
                perf_counter() - started,
                source.device,
                len(waveform),
            )
            segments, words = self._transcribe(
                waveform,
                cut_points,
                word_timestamps=self.word_timestamps,
                keep_special_tokens=True,
            )
            if not self.word_timestamps:
                self.unaligned_transcripts.extend(
                    segment["text"] for segment in segments if segment["text"]
                )
            logger.debug(
                "Nemotron STT.apply returned after %.3fs (words=%d)",
                perf_counter() - started,
                len(words),
            )
            return words
        except Exception:
            logger.exception("Nemotron ASR failed (batch_size=%d)", self.batch_size)
            raise
