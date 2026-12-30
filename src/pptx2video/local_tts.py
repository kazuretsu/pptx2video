#!/usr/bin/env python3
"""
Local-first CPU TTS backends (Kokoro ONNX primary, Piper TTS fallback)
plus offline word-boundary alignment for pptx2video.

Zero cloud calls are made unless the caller explicitly selects --provider edge.
Models are loaded on demand per invocation so idle RAM usage stays at 0.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from .ffmpeg import find_ffmpeg_pair

DEFAULT_KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
DEFAULT_PIPER_VOICE = os.environ.get("PIPER_VOICE", "en_US-lessac-medium")

# Map legacy Edge/Azure voice names onto natural local Kokoro/Piper voices
# so existing script.json / narration.json files run offline seamlessly.
_EDGE_TO_KOKORO_VOICE: dict[str, str] = {
    "en-us-arianeural": "af_heart",
    "en-us-jennyneural": "af_bella",
    "en-us-emmaneural": "af_sky",
    "en-us-andrewneural": "am_michael",
    "en-us-guyneural": "am_adam",
    "en-us-brianneural": "am_fenrir",
    "en-gb-sonianeural": "bf_emma",
    "en-gb-ryanneural": "bm_george",
    "alloy": "af_heart",
    "nova": "af_bella",
    "shimmer": "af_sky",
    "echo": "am_adam",
    "onyx": "am_michael",
    "fable": "bf_emma",
}

_VOWEL_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_WORD_RE = re.compile(r"\S+")


def models_base_dir() -> Path:
    """Return persistent directory for local TTS ONNX voice models."""
    override = os.environ.get("LOCAL_TTS_MODELS_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "local-tts"


def parse_rate_to_speed(rate: str | None) -> float:
    """Convert Edge-style percentage rate ('+0%', '-8%', '+12%') to a speed multiplier."""
    if not rate:
        return 1.0
    raw = str(rate).strip()
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1])
        except ValueError:
            return 1.0
        return max(0.5, min(2.0, round(1.0 + pct / 100.0, 4)))
    try:
        return max(0.5, min(2.0, float(raw)))
    except ValueError:
        return 1.0


def resolve_kokoro_voice(voice: str | None) -> str:
    if not voice:
        return DEFAULT_KOKORO_VOICE
    cleaned = str(voice).strip()
    if not cleaned:
        return DEFAULT_KOKORO_VOICE
    mapped = _EDGE_TO_KOKORO_VOICE.get(cleaned.lower())
    if mapped:
        return mapped
    # Kokoro voice IDs look like af_heart, am_michael, bf_emma, etc.
    if re.match(r"^[a-z]{2}_[a-z0-9_]+$", cleaned):
        return cleaned
    return DEFAULT_KOKORO_VOICE


def resolve_piper_voice(voice: str | None) -> str:
    if not voice:
        return DEFAULT_PIPER_VOICE
    cleaned = str(voice).strip()
    if not cleaned:
        return DEFAULT_PIPER_VOICE
    if cleaned.endswith(".onnx") or re.match(r"^[a-z]{2}_[A-Z]{2}-", cleaned):
        return cleaned
    return DEFAULT_PIPER_VOICE


def _find_kokoro_assets() -> tuple[Path | None, Path | None]:
    kokoro_dir = Path(
        os.environ.get("KOKORO_MODELS_DIR") or (models_base_dir() / "kokoro")
    ).expanduser()
    model_env = os.environ.get("KOKORO_MODEL_PATH")
    voices_env = os.environ.get("KOKORO_VOICES_PATH")
    model = Path(model_env).expanduser() if model_env else (kokoro_dir / "kokoro-v1.0.onnx")
    voices = Path(voices_env).expanduser() if voices_env else (kokoro_dir / "voices-v1.0.bin")
    if not model.is_file():
        candidates = sorted(kokoro_dir.glob("kokoro*.onnx")) if kokoro_dir.is_dir() else []
        model = candidates[0] if candidates else model
    if not voices.is_file():
        candidates = sorted(kokoro_dir.glob("voices*.bin")) if kokoro_dir.is_dir() else []
        voices = candidates[0] if candidates else voices
    return (model if model.is_file() else None, voices if voices.is_file() else None)


def _find_piper_model(voice: str) -> Path | None:
    candidate = Path(voice).expanduser()
    if candidate.is_file():
        return candidate
    piper_dir = Path(
        os.environ.get("PIPER_MODELS_DIR") or (models_base_dir() / "piper")
    ).expanduser()
    stem = voice[:-5] if voice.endswith(".onnx") else voice
    direct = piper_dir / f"{stem}.onnx"
    if direct.is_file():
        return direct
    if piper_dir.is_dir():
        matches = sorted(piper_dir.glob("*.onnx"))
        if matches:
            return matches[0]
    return None


def kokoro_available() -> bool:
    if importlib.util.find_spec("kokoro_onnx") is None:
        return False
    model, voices = _find_kokoro_assets()
    return model is not None and voices is not None


def piper_available(voice: str | None = None) -> bool:
    has_runtime = (
        importlib.util.find_spec("piper") is not None
        or shutil.which("piper") is not None
    )
    if not has_runtime:
        return False
    return _find_piper_model(resolve_piper_voice(voice)) is not None


def available_local_providers() -> list[str]:
    providers: list[str] = []
    if kokoro_available():
        providers.append("kokoro")
    if piper_available():
        providers.append("piper")
    return providers


def resolve_provider(requested: str | None) -> str:
    """Resolve 'auto' to local kokoro -> piper; never silently selects cloud edge."""
    raw = (requested or os.environ.get("PPTX2VIDEO_TTS_PROVIDER") or "auto").strip().lower()
    if raw in ("auto", "local"):
        if kokoro_available():
            return "kokoro"
        if piper_available():
            return "piper"
        raise RuntimeError(
            "No local TTS backend ready. Install kokoro-onnx (with kokoro-v1.0.onnx + "
            "voices-v1.0.bin under LOCAL_TTS_MODELS_DIR/kokoro) or piper-tts (with a "
            "*.onnx voice under LOCAL_TTS_MODELS_DIR/piper)."
        )
    if raw in ("kokoro", "piper", "edge"):
        return raw
    raise ValueError(f"Unsupported TTS provider: {requested!r} (expected auto|kokoro|piper|edge)")


def _encode_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    ffmpeg, _ffprobe = find_ffmpeg_pair(required=True, component="local_tts")
    assert ffmpeg is not None
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(mp3_path),
        ],
        check=True,
    )


def _write_pcm_wav(samples: Any, sample_rate: int, wav_path: Path) -> None:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def synthesize_kokoro_to_mp3(
    text: str,
    *,
    voice: str | None,
    rate: str | None,
    out_path: Path,
) -> tuple[str, float]:
    from kokoro_onnx import Kokoro  # type: ignore

    model, voices = _find_kokoro_assets()
    if model is None or voices is None:
        raise RuntimeError(
            "Kokoro ONNX model files missing. Expected kokoro-v1.0.onnx and voices-v1.0.bin "
            f"under {models_base_dir() / 'kokoro'} (or set KOKORO_MODEL_PATH / KOKORO_VOICES_PATH)."
        )
    resolved_voice = resolve_kokoro_voice(voice)
    speed = parse_rate_to_speed(rate)
    lang = os.environ.get("KOKORO_LANG", "en-us")
    engine = Kokoro(str(model), str(voices))
    samples, sample_rate = engine.create(text, voice=resolved_voice, speed=speed, lang=lang)
    duration = float(len(samples)) / float(sample_rate) if sample_rate else 0.0
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        _write_pcm_wav(samples, int(sample_rate), wav_path)
        _encode_wav_to_mp3(wav_path, out_path)
    finally:
        wav_path.unlink(missing_ok=True)
    return resolved_voice, duration


def synthesize_piper_to_mp3(
    text: str,
    *,
    voice: str | None,
    rate: str | None,
    out_path: Path,
) -> tuple[str, float]:
    resolved_voice = resolve_piper_voice(voice)
    model_path = _find_piper_model(resolved_voice)
    if model_path is None:
        raise RuntimeError(
            f"Piper voice model not found for {resolved_voice!r} under "
            f"{models_base_dir() / 'piper'} (or set PIPER_MODELS_DIR)."
        )
    speed = parse_rate_to_speed(rate)
    length_scale = round(1.0 / speed, 4)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        if importlib.util.find_spec("piper") is not None:
            from piper import PiperVoice  # type: ignore

            pv = PiperVoice.load(str(model_path))
            syn_cfg = None
            try:
                from piper.config import SynthesisConfig  # type: ignore

                syn_cfg = SynthesisConfig(length_scale=length_scale)
            except Exception:
                syn_cfg = None
            with wave.open(str(wav_path), "wb") as wf:
                if syn_cfg is not None:
                    pv.synthesize_wav(text, wf, syn_config=syn_cfg)
                elif hasattr(pv, "synthesize_wav"):
                    pv.synthesize_wav(text, wf)
                else:
                    pv.synthesize(text, wf, length_scale=length_scale)
        else:
            piper_bin = shutil.which("piper")
            if not piper_bin:
                raise RuntimeError("piper-tts Python package or 'piper' CLI is not installed.")
            subprocess.run(
                [
                    piper_bin,
                    "--model",
                    str(model_path),
                    "--length_scale",
                    str(length_scale),
                    "--output_file",
                    str(wav_path),
                ],
                input=text.encode("utf-8"),
                check=True,
            )
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            duration = float(frames) / float(sr) if sr else 0.0
        _encode_wav_to_mp3(wav_path, out_path)
    finally:
        wav_path.unlink(missing_ok=True)
    return model_path.stem, duration


def _word_weight(token: str) -> tuple[float, float]:
    """Return (speech_weight, trailing_pause_weight) for deterministic fallback alignment."""
    stripped = re.sub(r"[^A-Za-z0-9]", "", token)
    syllables = max(1, len(_VOWEL_RE.findall(stripped))) if stripped else 1
    speech_weight = max(1.0, syllables * 0.85 + len(stripped) * 0.15)
    pause_weight = 0.0
    if token.endswith((".", "!", "?", "。", "！", "？")):
        pause_weight = 2.4
    elif token.endswith((",", ";", ":", "，", "；", "：")):
        pause_weight = 1.2
    elif token.endswith(("—", "-", ")")):
        pause_weight = 0.6
    return speech_weight, pause_weight


def estimate_word_boundaries_heuristic(text: str, duration_seconds: float) -> list[dict[str, Any]]:
    """Allocate monotone word boundaries scaled to exact audio duration."""
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return []
    total_dur = max(0.05, float(duration_seconds))
    weights = [_word_weight(tok) for tok in tokens]
    total_units = sum(w + p for w, p in weights)
    if total_units <= 0 or not math.isfinite(total_units):
        total_units = float(len(tokens))
    words: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, (tok, (speech_w, pause_w)) in enumerate(zip(tokens, weights)):
        word_dur = total_dur * (speech_w / total_units)
        pause_dur = total_dur * (pause_w / total_units)
        start = cursor
        end = min(total_dur, start + max(0.01, word_dur))
        if idx == len(tokens) - 1:
            end = min(total_dur, max(start + 0.01, end))
        words.append(
            {
                "text": tok,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(max(0.0, end - start), 3),
            }
        )
        cursor = min(total_dur, end + pause_dur)
    return words


def align_word_boundaries_whisper(
    audio_path: Path,
    text: str,
    duration_seconds: float,
) -> list[dict[str, Any]] | None:
    """Use local faster-whisper (tiny.en int8 CPU) if installed for acoustic word boundaries."""
    if os.environ.get("PPTX2VIDEO_WORD_ALIGNER", "auto").strip().lower() == "heuristic":
        return None
    if importlib.util.find_spec("faster_whisper") is None:
        return None
    try:
        from faster_whisper import WhisperModel  # type: ignore

        model_name = os.environ.get("LOCAL_TTS_WHISPER_MODEL", "tiny.en")
        download_root = str(models_base_dir() / "whisper")
        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            download_root=download_root,
        )
        segments, _info = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            vad_filter=True,
            language="en",
        )
        words: list[dict[str, Any]] = []
        for seg in segments:
            for w in getattr(seg, "words", None) or []:
                token = str(getattr(w, "word", "") or "").strip()
                if not token:
                    continue
                start = max(0.0, float(getattr(w, "start", 0.0) or 0.0))
                end = max(start, float(getattr(w, "end", start) or start))
                if duration_seconds > 0:
                    end = min(end, duration_seconds)
                    start = min(start, end)
                words.append(
                    {
                        "text": token,
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": round(max(0.0, end - start), 3),
                    }
                )
        if words:
            return words
    except Exception:
        return None
    return None


def synthesize_local_to_mp3(
    text: str,
    *,
    provider: str,
    voice: str | None,
    rate: str | None,
    out_path: Path,
    collect_timings: bool,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Synthesize text using local CPU TTS (kokoro or piper) and return (provider, voice, words)."""
    resolved = resolve_provider(provider)
    if resolved == "kokoro":
        try:
            used_voice, duration = synthesize_kokoro_to_mp3(
                text, voice=voice, rate=rate, out_path=out_path
            )
            used_provider = "kokoro"
        except Exception:
            if (provider or "auto").strip().lower() in ("auto", "local") and piper_available(voice):
                used_voice, duration = synthesize_piper_to_mp3(
                    text, voice=voice, rate=rate, out_path=out_path
                )
                used_provider = "piper"
            else:
                raise
    elif resolved == "piper":
        used_voice, duration = synthesize_piper_to_mp3(
            text, voice=voice, rate=rate, out_path=out_path
        )
        used_provider = "piper"
    else:
        raise ValueError(f"synthesize_local_to_mp3 called with non-local provider: {resolved!r}")

    words: list[dict[str, Any]] = []
    if collect_timings:
        words = (
            align_word_boundaries_whisper(out_path, text, duration)
            or estimate_word_boundaries_heuristic(text, duration)
        )
    return used_provider, used_voice, words
