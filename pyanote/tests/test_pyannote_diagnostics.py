"""Check callback timing diagnostics without the private pyannote runtime."""

from pathlib import Path
import runpy
from threading import Event
import unittest
from unittest.mock import patch

diagnostics = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "pyannote_diagnostics.py")
)
monitor_pyannote = diagnostics["monitor_pyannote"]


class DiagnosticsTests(unittest.TestCase):
    def test_heartbeat_and_phase_summaries(self):
        heartbeat = Event()
        logger = diagnostics["logger"]

        class STT:
            def apply(self, file, cut_points=None):
                return file, cut_points

        def record(message, *args):
            if "waiting for first ASR callback" in (message % args):
                heartbeat.set()

        stt = STT()
        with (
            patch.object(logger, "debug", side_effect=record) as debug,
            monitor_pyannote(stt, "input", interval=0.01),
        ):
            self.assertTrue(heartbeat.wait(timeout=3))
            self.assertEqual(stt.apply("first", cut_points=[1]), ("first", [1]))
            self.assertEqual(stt.apply("second"), ("second", None))
        messages = [call.args[0] % call.args[1:] for call in debug.call_args_list]
        self.assertTrue(any("before ASR callback 1" in line for line in messages))
        self.assertTrue(any("before ASR callback 2" in line for line in messages))
        self.assertIn("at pipeline exit (2 ASR callbacks)", messages[-1])
        self.assertNotIn("apply", vars(stt))
