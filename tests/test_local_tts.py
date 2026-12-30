"""Unit tests for local-first CPU TTS (Kokoro ONNX + Piper TTS) and word alignment."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from pptx2video import cli, generate_edge_audio, local_tts


class LocalTtsTests(unittest.TestCase):
    def test_parse_rate_to_speed(self) -> None:
        self.assertEqual(local_tts.parse_rate_to_speed("+0%"), 1.0)
        self.assertAlmostEqual(local_tts.parse_rate_to_speed("-8%"), 0.92, places=3)
        self.assertAlmostEqual(local_tts.parse_rate_to_speed("+15%"), 1.15, places=3)
        self.assertEqual(local_tts.parse_rate_to_speed("-90%"), 0.5)
        self.assertEqual(local_tts.parse_rate_to_speed("+250%"), 2.0)

    def test_voice_mapping_maps_legacy_edge_voices_offline(self) -> None:
        self.assertEqual(local_tts.resolve_kokoro_voice("en-US-AriaNeural"), "af_heart")
        self.assertEqual(local_tts.resolve_kokoro_voice("en-US-AndrewNeural"), "am_michael")
        self.assertEqual(local_tts.resolve_kokoro_voice("bf_emma"), "bf_emma")
        self.assertEqual(local_tts.resolve_piper_voice("en-US-AriaNeural"), local_tts.DEFAULT_PIPER_VOICE)
        self.assertEqual(local_tts.resolve_piper_voice("en_US-lessac-medium"), "en_US-lessac-medium")

    def test_heuristic_word_boundaries_monotone_and_bounded(self) -> None:
        text = "Hello world. This is an offline local TTS narration test!"
        words = local_tts.estimate_word_boundaries_heuristic(text, 4.2)
        self.assertEqual(len(words), len(text.split()))
        prev_end = 0.0
        for w in words:
            self.assertGreaterEqual(w["start"], prev_end - 1e-6)
            self.assertGreater(w["end"], w["start"])
            self.assertLessEqual(w["end"], 4.201)
            self.assertGreater(w["duration"], 0.0)
            prev_end = w["end"]

    def test_cache_identity_isolates_providers(self) -> None:
        id_kokoro = generate_edge_audio.build_tts_cache_identity(
            "Slide one", voice="af_heart", rate="+0%", pitch="+0Hz", provider="kokoro", provider_version="0.4.0"
        )
        id_piper = generate_edge_audio.build_tts_cache_identity(
            "Slide one", voice="af_heart", rate="+0%", pitch="+0Hz", provider="piper", provider_version="1.2.0"
        )
        self.assertNotEqual(id_kokoro["cache_key"], id_piper["cache_key"])

    def test_resolve_provider_auto_prefers_kokoro_then_piper(self) -> None:
        with mock.patch.object(local_tts, "kokoro_available", return_value=True), mock.patch.object(
            local_tts, "piper_available", return_value=True
        ):
            self.assertEqual(local_tts.resolve_provider("auto"), "kokoro")
        with mock.patch.object(local_tts, "kokoro_available", return_value=False), mock.patch.object(
            local_tts, "piper_available", return_value=True
        ):
            self.assertEqual(local_tts.resolve_provider("auto"), "piper")
        with mock.patch.object(local_tts, "kokoro_available", return_value=False), mock.patch.object(
            local_tts, "piper_available", return_value=False
        ):
            with self.assertRaises(RuntimeError):
                local_tts.resolve_provider("auto")

    def test_doctor_does_not_require_edge_tts_when_local_tts_available(self) -> None:
        with mock.patch.object(local_tts, "available_local_providers", return_value=["kokoro", "piper"]):
            payload = cli._doctor_payload(check_svg=False)
            self.assertEqual(payload["local_tts_providers"], ["kokoro", "piper"])
            self.assertFalse(payload["edge_tts_network_required"])
            self.assertNotIn("edge-tts", payload["python_packages"])


if __name__ == "__main__":
    unittest.main()
