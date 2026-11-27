"""Check the vLLM protocol and pyannote adapter without a GPU."""

from base64 import b64decode
from contextlib import contextmanager
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Barrier
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
import wave

import httpx
import numpy as np


def load_adapter():
    stt = ModuleType("pyannoteai.stt")
    stt.STT = object
    path = Path(__file__).resolve().parents[1] / "nemotron_stt.py"
    spec = importlib.util.spec_from_file_location("nemotron_stt", path)
    module = importlib.util.module_from_spec(spec)
    with (
        patch.dict(sys.modules, {"pyannoteai.stt": stt}),
        patch.object(sys, "path", [str(path.parent), *sys.path]),
    ):
        spec.loader.exec_module(module)
    return module.BatchedNemotronSTT


def completion(text, *, finish_reason="stop", **fields):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": finish_reason}],
            **fields,
        },
    )


class NemotronTests(unittest.TestCase):
    def setUp(self):
        self.adapter = load_adapter()(
            batch_size=2,
            base_url="http://127.0.0.1:8000/v1/",
            context_terms=("Élodie Martin", "Visio"),
            context="Réunion sur le déploiement de Visio.",
        )
        self.addCleanup(self.adapter.close)
        self.audio = np.zeros(65 * 16000, dtype=np.float32)

    @contextmanager
    def mock_client(self, handler):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with patch.object(self.adapter, "_client", client):
                yield client

    def test_reuses_http_client_across_transcriptions(self):
        handler = Mock(side_effect=lambda _: completion("Bonjour."))
        with self.mock_client(handler) as client:
            for _ in range(2):
                self.adapter.transcribe(self.audio[:16000])
                self.assertFalse(client.is_closed)
        self.assertEqual(handler.call_count, 2)

    def test_transcribe_sends_concurrent_wav_requests_and_keeps_clip_order(self):
        self.adapter.target_max_duration = 120
        first_two = Barrier(2, timeout=3)
        waveform = np.zeros(245 * 16000, dtype=np.float32)
        waveform[120 * 16000] = 0.25
        waveform[240 * 16000] = 0.5

        def handler(request):
            self.assertEqual(
                str(request.url), "http://127.0.0.1:8000/v1/chat/completions"
            )
            body = json.loads(request.content)
            self.assertEqual(
                body["model"], "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8"
            )
            self.assertNotIn("mm_processor_kwargs", body)
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(
                (body["temperature"], body["top_p"], body["seed"]), (0, 1, 0)
            )
            text, audio = body["messages"][0]["content"]
            self.assertIn("word for word in the original languages", text["text"])
            self.assertIn("Use the hints below only to disambiguate", text["text"])
            self.assertIn(
                "Recording context: Réunion sur le déploiement de Visio.", text["text"]
            )
            self.assertIn("Context terms: Élodie Martin, Visio", text["text"])
            prefix, encoded = audio["audio_url"]["url"].split(",", 1)
            self.assertEqual(prefix, "data:audio/wav;base64")
            with wave.open(BytesIO(b64decode(encoded)), "rb") as wav:
                self.assertEqual(
                    (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()),
                    (1, 16000, 2),
                )
                if wav.getnframes() == 120 * 16000:
                    first_two.wait()
                sample = int.from_bytes(wav.readframes(1), "little", signed=True)
            return completion({0: "one", 8192: "two", 16384: "three"}[sample])

        with self.mock_client(handler):
            self.assertEqual(
                self.adapter.transcribe(waveform),
                [
                    {"start": 0, "end": 120, "text": "one"},
                    {"start": 120, "end": 240, "text": "two"},
                    {"start": 240, "end": 245, "text": "three"},
                ],
            )

    def test_apply_offsets_ctc_word_timestamps_and_accepts_empty_clips(self):
        waveform = Mock()
        waveform.squeeze.return_value.cpu.return_value.numpy.return_value = self.audio
        self.audio[28 * 16000] = 0.5

        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(
                body["mm_processor_kwargs"], {"capture_ctc_timestamps": True}
            )
            self.assertFalse(body["skip_special_tokens"])
            text, audio = body["messages"][0]["content"]
            self.assertIn(
                "Recording context: Réunion sur le déploiement de Visio.", text["text"]
            )
            with wave.open(
                BytesIO(b64decode(audio["audio_url"]["url"].split(",", 1)[1])), "rb"
            ) as wav:
                has_word = wav.readframes(1) != b"\x00\x00"
            words = (
                [{"start": 1.0, "end": 1.5, "word": "bonjour", "speaker": 0}]
                if has_word
                else []
            )
            return completion(
                "bonjour" if has_word else "",
                ctc_timestamps={"error": None, "words": words},
            )

        with (
            self.mock_client(handler),
            self.assertLogs("pyanote", level="DEBUG") as logs,
        ):
            self.assertEqual(
                self.adapter.apply({"waveform": waveform}, [28.0]),
                [(29.0, 29.5, "bonjour")],
            )
        messages = "\n".join(logs.output)
        self.assertIn("Entered Nemotron STT.apply", messages)
        self.assertIn("waveform ready on CPU", messages)
        self.assertIn("returned HTTP 200", messages)
        self.assertIn("Nemotron STT.apply returned", messages)

    def test_apply_can_skip_ctc_and_keep_raw_clip_text(self):
        self.adapter.word_timestamps = False
        waveform = Mock()
        waveform.squeeze.return_value.cpu.return_value.numpy.return_value = self.audio[
            : 5 * 16000
        ]

        def handler(request):
            body = json.loads(request.content)
            self.assertNotIn("mm_processor_kwargs", body)
            self.assertFalse(body["skip_special_tokens"])
            return completion("Bonjour.")

        with self.mock_client(handler):
            self.assertEqual(self.adapter.apply({"waveform": waveform}, [2.0]), [])
        self.assertEqual(self.adapter.unaligned_transcripts, ["Bonjour.", "Bonjour."])

    def test_reports_missing_timestamps_and_incomplete_generation(self):
        for response, error in [
            (completion("partial", finish_reason="length"), "finish reason: length"),
            (completion("bonjour"), "missing CTC timestamps"),
            (
                completion("bonjour", ctc_timestamps={"error": "no_capture"}),
                "no_capture",
            ),
        ]:
            with (
                self.subTest(error=error),
                self.mock_client(lambda _: response),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                self.adapter._transcribe(self.audio[:16000], word_timestamps=True)


if __name__ == "__main__":
    unittest.main()
