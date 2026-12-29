"""Per-scene voiceover synthesis with delivery cues, provider fallback, and JSON persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import types

from src.config import (
    DEFAULT_EDGE_TTS_VOICES,
    DEFAULT_GEMINI_TTS_MODEL,
    DEFAULT_GEMINI_TTS_VOICE,
    SUPPORTED_CONTENT_LANGS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneAudio:
    """Synthesized narration audio and timing for a single scene."""

    scene_number: int
    audio_path: Path
    duration_sec: float
    caption_hi: str = ""


def get_ffmpeg_executable() -> str:
    """Locate an FFmpeg executable from PATH or the bundled imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg executable not found. Install ffmpeg or imageio-ffmpeg."
        ) from exc


def get_audio_duration(audio_path: str | Path) -> float:
    """Return audio duration in seconds for .wav or .mp3 (and other mutagen-supported) files."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate() or 24000
                return wf.getnframes() / float(rate)
        except (wave.Error, OSError):
            pass
    try:
        from mutagen import File as MutagenFile

        info = MutagenFile(str(path))
        if info is not None and getattr(info, "info", None) is not None:
            length = float(getattr(info.info, "length", 0.0))
            if length > 0:
                return length
    except Exception:
        pass
    raise RuntimeError(f"Could not determine audio duration for {path.name}.")


def _run_async_safely(factory: Callable[[], Awaitable[Any]]) -> Any:
    """Run an async coroutine from sync code without crashing if an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())

    result: dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["value"] = asyncio.run(factory())
        except BaseException as exc:  # propagate to calling thread
            result["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _extract_audio_bytes(response: Any) -> tuple[bytes, str]:
    """Extract inline audio bytes and mime type from a Gemini TTS response."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                mime = getattr(inline_data, "mime_type", "") or "audio/L16"
                return inline_data.data, mime
    raise RuntimeError("Gemini TTS response contained no audio inline_data.")


def _write_pcm_as_wav(pcm_bytes: bytes, wav_path: Path, sample_rate: int = 24000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _synth_gemini_tts(
    text: str,
    out_path: Path,
    *,
    model_name: str,
    voice_name: str,
    delivery: str,
    speaker: str = "",
) -> Path:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    speaker_line = f"Speaker: {speaker}.\n" if speaker else ""
    prompt = (
        "Natural, expressive voiceover narration for a 2D animated YouTube Short.\n"
        f"Delivery: {delivery}.\n"
        f"{speaker_line}"
        f"Speak this exact text clearly:\n{text}"
    )
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name
                        )
                    )
                ),
            ),
        )
    finally:
        client.close()

    audio_bytes, mime_type = _extract_audio_bytes(response)

    if audio_bytes[:4] == b"RIFF" or "wav" in mime_type.lower():
        target = out_path.with_suffix(".wav")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(audio_bytes)
        return target

    wav_target = out_path.with_suffix(".wav")
    _write_pcm_as_wav(audio_bytes, wav_target, sample_rate=24000)
    return wav_target


def _delivery_to_edge_prosody(delivery: str) -> tuple[str, str, str]:
    d = (delivery or "").lower()
    rate, volume, pitch = "+0%", "+0%", "+0Hz"
    if any(k in d for k in ("whisper", "quiet", "soft", "hushed", "low voice", "muttered")):
        volume, rate = "-25%", "-6%"
    if any(k in d for k in ("shout", "yell", "excited", "urgent", "panic", "fast", "frantic")):
        rate, volume = "+12%", "+18%"
    if any(k in d for k in ("slow", "sad", "somber", "heavy", "tired")):
        rate, pitch = "-10%", "-4Hz"
    if any(k in d for k in ("tense", "suspense", "mysterious", "scared", "afraid")):
        rate, pitch = "-3%", "-2Hz"
    if any(k in d for k in ("bright", "happy", "playful", "cheerful")):
        rate, pitch = "+5%", "+4Hz"
    return rate, volume, pitch


async def _edge_save_async(
    text: str,
    out_mp3: Path,
    *,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
) -> None:
    import edge_tts

    communicator = edge_tts.Communicate(
        text, voice, rate=rate, volume=volume, pitch=pitch
    )
    await communicator.save(str(out_mp3))


def _synth_edge_tts(
    text: str,
    out_path: Path,
    *,
    voice: str,
    delivery: str,
    attempts: int = 2,
) -> Path:
    mp3_target = out_path.with_suffix(".mp3")
    mp3_target.parent.mkdir(parents=True, exist_ok=True)
    rate, volume, pitch = _delivery_to_edge_prosody(delivery)

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            _run_async_safely(
                lambda: _edge_save_async(
                    text,
                    mp3_target,
                    voice=voice,
                    rate=rate,
                    volume=volume,
                    pitch=pitch,
                )
            )
            if mp3_target.is_file() and mp3_target.stat().st_size > 0:
                return mp3_target
            raise RuntimeError("edge-tts produced no audio file")
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(0.8 * attempt)
    raise RuntimeError(f"edge-tts failed: {last_error}")


def _synth_gtts(text: str, out_path: Path, *, content_lang: str) -> Path:
    from gtts import gTTS

    mp3_target = out_path.with_suffix(".mp3")
    mp3_target.parent.mkdir(parents=True, exist_ok=True)
    gTTS(text=text, lang=content_lang, slow=False).save(str(mp3_target))
    return mp3_target


def _field(scene: Any, *names: str, default: Any = "") -> Any:
    if isinstance(scene, dict):
        for name in names:
            value = scene.get(name)
            if value not in (None, ""):
                return value
        return default
    for name in names:
        value = getattr(scene, name, None)
        if value not in (None, ""):
            return value
    return default


def _clamp_caption(caption: str, narration: str) -> str:
    words = " ".join((caption or "").split()).split()
    if len(words) < 2:
        words = " ".join((narration or "").split()).split()
    return " ".join(words[:4]) or narration.strip()


def _synthesize_scene(
    narration: str,
    *,
    out_base: Path,
    delivery: str,
    speaker: str,
    voice_override: str,
    prefer_gemini: bool,
    content_lang: str,
    gemini_model: str,
    gemini_voice: str,
    edge_voice: str,
) -> tuple[Path, str, str]:
    errors: list[str] = []

    if prefer_gemini:
        chosen_voice = voice_override or gemini_voice
        try:
            path = _synth_gemini_tts(
                narration,
                out_base,
                model_name=gemini_model,
                voice_name=chosen_voice,
                delivery=delivery,
                speaker=speaker,
            )
            return path, "gemini", chosen_voice
        except Exception as exc:
            errors.append(f"gemini: {exc}")
            logger.warning("Gemini TTS failed (%s); falling back to edge-tts.", exc)

    chosen_edge_voice = (
        voice_override if voice_override and "-" in voice_override else edge_voice
    )
    try:
        path = _synth_edge_tts(
            narration,
            out_base,
            voice=chosen_edge_voice,
            delivery=delivery,
        )
        return path, "edge-tts", chosen_edge_voice
    except Exception as exc:
        errors.append(f"edge-tts: {exc}")
        logger.warning("edge-tts failed (%s); falling back to gTTS.", exc)

    try:
        path = _synth_gtts(narration, out_base, content_lang=content_lang)
        return path, "gtts", f"gtts:{content_lang}"
    except Exception as exc:
        errors.append(f"gtts: {exc}")

    raise RuntimeError("All TTS providers failed for scene: " + " | ".join(errors))


def _persist_updated_script(script: Any, json_path: Path) -> None:
    try:
        data = script.to_dict()
    except AttributeError:
        return
    scenes = data.get("scenes") or []
    if scenes:
        data["total_estimated_duration_sec"] = round(
            sum(float(s.get("duration_sec", 0.0)) for s in scenes), 2
        )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("[voiceover] Updated script JSON saved to %s", json_path)


def generate_scene_voiceovers(
    scenes: list[Any],
    work_dir: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    prefer_gemini: bool = True,
    script: Any = None,
    json_path: str | Path | None = None,
    content_lang: str = "en",
    gemini_model: str = DEFAULT_GEMINI_TTS_MODEL,
    gemini_voice: str = DEFAULT_GEMINI_TTS_VOICE,
    edge_voice: str | None = None,
) -> list[SceneAudio]:
    """Synthesize each scene directly from its narration + delivery and attach audio metadata."""
    lang = (content_lang or "en").strip().lower()
    if lang not in SUPPORTED_CONTENT_LANGS:
        raise ValueError(f"Unsupported content_lang={content_lang!r}.")
    resolved_edge_voice = edge_voice or DEFAULT_EDGE_TTS_VOICES[lang]

    root = Path(work_dir or output_dir or "output/audio") / "audio"
    root.mkdir(parents=True, exist_ok=True)

    results: list[SceneAudio] = []
    for idx, scene in enumerate(scenes, start=1):
        scene_number = int(_field(scene, "scene_number", default=idx))
        narration = str(
            _field(scene, "narration", "narration_hi", "hindi_text", "dialogue", "text")
        ).strip()
        if not narration:
            raise ValueError(f"Scene {scene_number} has no narration text.")
        delivery = str(
            _field(scene, "delivery", "tone", "emotion", default="natural, engaging storytelling")
        ).strip()
        speaker = str(_field(scene, "speaker", default="")).strip()
        voice_override = str(_field(scene, "voice", "voice_override", default="")).strip()
        caption = _clamp_caption(
            str(_field(scene, "caption", "caption_hi", default="")).strip(), narration
        )

        audio_path, provider, voice_used = _synthesize_scene(
            narration,
            out_base=root / f"scene_{scene_number:02d}",
            delivery=delivery,
            speaker=speaker,
            voice_override=voice_override,
            prefer_gemini=prefer_gemini,
            content_lang=lang,
            gemini_model=gemini_model,
            gemini_voice=gemini_voice,
            edge_voice=resolved_edge_voice,
        )
        duration = get_audio_duration(audio_path)
        logger.info(
            "[voiceover] scene=%d provider=%s voice=%s duration=%.2fs",
            scene_number,
            provider,
            voice_used,
            duration,
        )

        if isinstance(scene, dict):
            scene["audio_path"] = str(audio_path)
            scene["duration_sec"] = round(duration, 3)
            scenes[idx - 1] = scene
        else:
            scenes[idx - 1] = replace(
                scene,
                audio_path=str(audio_path),
                duration_sec=round(duration, 3),
            )

        results.append(
            SceneAudio(
                scene_number=scene_number,
                audio_path=Path(audio_path),
                duration_sec=duration,
                caption_hi=caption,
            )
        )

    if script is not None:
        if isinstance(getattr(script, "scenes", None), list) and script.scenes is not scenes:
            script.scenes[:] = scenes
        if json_path is not None:
            _persist_updated_script(script, Path(json_path))

    return results
