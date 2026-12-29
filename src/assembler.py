"""Final 1080x1920 MP4 assembler: visuals, voiceover, optional assets BGM/SFX, and kinetic captions."""

from __future__ import annotations

import logging
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.animator_2d import OUT_H, OUT_W, SceneVideo
from src.script_generator import StoryScript
from src.voiceover import SceneAudio, get_ffmpeg_executable

logger = logging.getLogger(__name__)

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".aac")
CAPTION_MAX_WORDS = 4

FONT_CANDIDATES_COMMON: tuple[str, ...] = (
    # Linux / GitHub Actions Ubuntu
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/NirmalaB.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/mangalb.ttf",
    "C:/Windows/Fonts/mangal.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
FONT_CANDIDATES_EN: tuple[str, ...] = (
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
) + FONT_CANDIDATES_COMMON
FONT_CANDIDATES_HI: tuple[str, ...] = (
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "C:/Windows/Fonts/NirmalaB.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/mangalb.ttf",
    "C:/Windows/Fonts/mangal.ttf",
) + FONT_CANDIDATES_COMMON


def _find_caption_font(size: int, content_lang: str = "en") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_CANDIDATES_HI if content_lang == "hi" else FONT_CANDIDATES_EN
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _discover_bgm(assets_dir: Path) -> Path | None:
    if not assets_dir.is_dir():
        return None
    for sub in (assets_dir / "music", assets_dir):
        if sub.is_dir():
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS and "sfx" not in p.stem.lower():
                    return p
    return None


def _discover_sfx(assets_dir: Path) -> Path | None:
    sfx_dir = assets_dir / "sfx"
    if not sfx_dir.is_dir():
        return None
    for p in sorted(sfx_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            return p
    return None


def _caption_words(text: str) -> list[str]:
    words = re.sub(r"\s+", " ", (text or "")).strip().strip("\"'").split()
    return words[:CAPTION_MAX_WORDS]


def _layout_words(
    draw: ImageDraw.ImageDraw,
    words: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    spacing: int,
) -> list[list[tuple[str, int, int]]]:
    lines: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    current_w = 0
    for idx, word in enumerate(words):
        try:
            ww = int(draw.textlength(word, font=font))
        except Exception:
            bbox = draw.textbbox((0, 0), word, font=font)
            ww = bbox[2] - bbox[0]
        if current and current_w + spacing + ww > max_width:
            lines.append(current)
            current = []
            current_w = 0
        current.append((word, idx, ww))
        current_w = (current_w + spacing + ww) if len(current) > 1 else ww
    if current:
        lines.append(current)
    return lines


def _fit_caption_layout(
    draw: ImageDraw.ImageDraw,
    words: list[str],
    content_lang: str,
    max_width: int = OUT_W - 150,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, int, list[list[tuple[str, int, int]]]]:
    for size in range(78, 35, -4):
        font = _find_caption_font(size, content_lang)
        spacing = max(8, int(size * 0.28))
        lines = _layout_words(draw, words, font, max_width, spacing)
        if len(lines) <= 2 and all(ww <= max_width for line in lines for _, _, ww in line):
            return font, size, lines
    font = _find_caption_font(36, content_lang)
    return font, 36, _layout_words(draw, words, font, max_width, 10)


def _render_kinetic_caption_overlay(
    words: list[str],
    active_idx: int,
    out_png: Path,
    content_lang: str = "en",
    is_hook: bool = False,
    is_twist: bool = False,
) -> None:
    """Render one kinetic caption state (active word popped/highlighted) as a 1080x1920 PNG."""
    img = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    font, size, lines = _fit_caption_layout(draw, words, content_lang)
    spacing = max(8, int(size * 0.28))
    line_gap = int(size * 0.26)
    line_h = int(size * 1.12)

    line_widths = [
        sum(ww for _, _, ww in line) + spacing * max(0, len(line) - 1)
        for line in lines
    ]
    total_text_h = line_h * len(lines) + line_gap * max(0, len(lines) - 1)
    pad_x, pad_y = 46, 30
    box_w = min(OUT_W - 60, max(line_widths) + pad_x * 2)
    box_h = total_text_h + pad_y * 2
    box_x0 = (OUT_W - box_w) // 2
    box_y0 = 1430 - box_h // 2
    box_x1 = box_x0 + box_w
    box_y1 = box_y0 + box_h

    if is_hook:
        border_col = (255, 196, 54, 240)
        accent = (255, 224, 102, 255)
    elif is_twist:
        border_col = (255, 96, 72, 240)
        accent = (255, 128, 96, 255)
    else:
        border_col = (255, 255, 255, 150)
        accent = (255, 214, 86, 255)

    draw.rounded_rectangle(
        [box_x0, box_y0, box_x1, box_y1],
        radius=30,
        fill=(10, 12, 20, 200),
        outline=border_col,
        width=5,
    )

    cur_y = box_y0 + pad_y
    for line, line_w in zip(lines, line_widths):
        x = (OUT_W - line_w) // 2
        for word, word_idx, ww in line:
            if word_idx < active_idx:
                color = (255, 255, 255, 255)
            elif word_idx == active_idx:
                color = accent
            else:
                color = (168, 174, 190, 210)

            if word_idx == active_idx:
                draw.text(
                    (x, cur_y - int(size * 0.10)),
                    word,
                    font=font,
                    fill=color,
                    stroke_width=max(3, size // 16),
                    stroke_fill=(0, 0, 0, 235),
                )
                bar_y = cur_y + line_h + 2
                draw.rounded_rectangle(
                    [x + 2, bar_y, x + max(4, ww - 2), bar_y + 6],
                    radius=3,
                    fill=accent,
                )
            else:
                draw.text(
                    (x, cur_y),
                    word,
                    font=font,
                    fill=color,
                    stroke_width=2,
                    stroke_fill=(0, 0, 0, 205),
                )
            x += ww + spacing
        cur_y += line_h + line_gap

    img.save(out_png, format="PNG")


def _slugify(text: str) -> str:
    ascii_only = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return ascii_only[:32] or "short_2d_video"


def _build_padded_voice_track(
    ffmpeg: str,
    ordered_nums: list[int],
    videos_by_num: dict[int, SceneVideo],
    audios_by_num: dict[int, SceneAudio],
    work_dir: Path,
) -> Path:
    """Pad each scene's audio (.wav or .mp3) with silence to match its scene timeline."""
    padded_dir = work_dir / "padded_audio"
    padded_dir.mkdir(parents=True, exist_ok=True)
    padded_paths: list[Path] = []

    for n in ordered_nums:
        audio = audios_by_num[n]
        timeline = videos_by_num[n].duration_sec
        padded = padded_dir / f"scene_{n:02d}.wav"
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(audio.audio_path),
                "-af",
                "apad",
                "-t",
                f"{timeline:.3f}",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(padded),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg audio padding failed for scene {n} ({audio.audio_path.name}): "
                f"{proc.stderr.decode(errors='replace')}"
            )
        padded_paths.append(padded)

    concat_audio_list = work_dir / "concat_audio.txt"
    concat_audio_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in padded_paths),
        encoding="utf-8",
    )
    raw_voice = work_dir / "combined_voice.wav"
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_audio_list), "-c", "copy", str(raw_voice)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg voice concat failed: {proc.stderr.decode(errors='replace')}")
    return raw_voice


def assemble_final_video(
    script: StoryScript,
    scene_videos: list[SceneVideo],
    scene_audios: list[SceneAudio],
    assets_dir: Path,
    output_dir: Path,
    work_dir: Path,
) -> Path:
    """Concatenate scenes, mix voiceover + optional BGM/SFX, burn kinetic captions, and export 1080x1920 MP4."""
    ffmpeg = get_ffmpeg_executable()
    output_dir.mkdir(parents=True, exist_ok=True)
    captions_dir = work_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    videos_by_num = {v.scene_number: v for v in scene_videos}
    audios_by_num = {a.scene_number: a for a in scene_audios}
    scenes_by_num = {s.scene_number: s for s in script.scenes}

    ordered_nums = sorted(videos_by_num.keys())
    concat_video_list = work_dir / "concat_video.txt"
    concat_video_list.write_text(
        "\n".join(f"file '{videos_by_num[n].video_path.resolve().as_posix()}'" for n in ordered_nums),
        encoding="utf-8",
    )

    raw_video = work_dir / "combined_video.mp4"
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_video_list), "-c", "copy", str(raw_video)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg video concat failed: {proc.stderr.decode(errors='replace')}")

    raw_voice = _build_padded_voice_track(ffmpeg, ordered_nums, videos_by_num, audios_by_num, work_dir)

    # Render kinetic 2-4 word captions & calculate exact word highlight timestamps on the scene timeline.
    caption_entries: list[tuple[Path, float, float]] = []
    cursor_t = 0.0
    content_lang = getattr(script, "content_lang", "en")
    for idx, n in enumerate(ordered_nums):
        video = videos_by_num[n]
        audio = audios_by_num[n]
        scene_spec = scenes_by_num.get(n)
        is_twist = idx == len(ordered_nums) - 1 or (
            scene_spec is not None and getattr(scene_spec, "mood", "") in ("shocking", "dramatic")
        )
        words = _caption_words(audio.caption_hi)
        scene_start = cursor_t
        scene_end = cursor_t + video.duration_sec
        if words:
            speech_dur = min(audio.duration_sec, video.duration_sec)
            if speech_dur <= 0:
                speech_dur = video.duration_sec
            n_words = len(words)
            for wi in range(n_words):
                cap_png = captions_dir / f"cap_{n:02d}_{wi}.png"
                _render_kinetic_caption_overlay(
                    words,
                    wi,
                    cap_png,
                    content_lang=content_lang,
                    is_hook=(idx == 0),
                    is_twist=is_twist,
                )
                st = scene_start + speech_dur * wi / n_words
                et = scene_start + speech_dur * (wi + 1) / n_words if wi < n_words - 1 else scene_end
                caption_entries.append((cap_png, st, et))
        cursor_t = scene_end

    total_duration = cursor_t
    bgm_path = _discover_bgm(assets_dir)
    sfx_path = _discover_sfx(assets_dir)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    final_mp4 = output_dir / f"{stamp}_{_slugify(script.youtube_title)}.mp4"

    # Build FFmpeg filter_complex for burned-in timed kinetic captions + optional BGM/SFX audio mix
    cmd: list[str] = [ffmpeg, "-y", "-i", str(raw_video), "-i", str(raw_voice)]
    input_idx = 2

    bgm_input_idx: int | None = None
    if bgm_path is not None:
        logger.info("Using background music asset: %s", bgm_path.name)
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        bgm_input_idx = input_idx
        input_idx += 1

    sfx_input_idx: int | None = None
    if sfx_path is not None:
        logger.info("Using SFX asset for twist climax: %s", sfx_path.name)
        cmd.extend(["-i", str(sfx_path)])
        sfx_input_idx = input_idx
        input_idx += 1

    caption_input_indices: list[tuple[int, float, float]] = []
    for cap_png, st, et in caption_entries:
        cmd.extend(["-i", str(cap_png)])
        caption_input_indices.append((input_idx, st, et))
        input_idx += 1

    filter_parts: list[str] = []
    last_v = "[0:v]"
    for step_idx, (c_idx, st, et) in enumerate(caption_input_indices):
        next_v = f"[v{step_idx}]"
        filter_parts.append(f"{last_v}[{c_idx}:v]overlay=0:0:enable='between(t,{st:.3f},{et:.3f})'{next_v}")
        last_v = next_v

    # Audio mixing
    audio_labels = ["[1:a]"]
    if bgm_input_idx is not None:
        fade_start = max(0.0, total_duration - 1.5)
        filter_parts.append(
            f"[{bgm_input_idx}:a]atrim=0:{total_duration:.3f},volume=0.12,"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_start:.3f}:d=1.4[bgm]"
        )
        audio_labels.append("[bgm]")

    if sfx_input_idx is not None and len(ordered_nums) >= 2:
        twist_start_ms = int((total_duration - videos_by_num[ordered_nums[-1]].duration_sec) * 1000)
        filter_parts.append(f"[{sfx_input_idx}:a]adelay={twist_start_ms}|{twist_start_ms},volume=0.35[sfx]")
        audio_labels.append("[sfx]")

    if len(audio_labels) > 1:
        filter_parts.append(
            f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:duration=first:dropout_transition=2[aout]"
        )
        audio_map = "[aout]"
    else:
        audio_map = "1:a"

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            last_v,
            "-map",
            audio_map,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-t",
            f"{total_duration:.3f}",
            str(final_mp4),
        ]
    )

    logger.info("Assembling final 1080x1920 MP4 (%.2fs) -> %s", total_duration, final_mp4)
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg final assembly failed: {proc.stderr.decode(errors='replace')}")

    return final_mp4
