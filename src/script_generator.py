"""Short-form story script generation via Google GenAI with model fallback."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
)
MODEL_CHAIN: tuple[str, ...] = (PRIMARY_MODEL, *FALLBACK_MODELS)
ATTEMPTS_PER_MODEL = 4
RETRY_BACKOFF_SEC = 2.0

SUPPORTED_LANGS: tuple[str, ...] = ("en", "hi")
LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "hi": "Hindi written in Devanagari script",
}

FORBIDDEN_STYLE_TERMS = (
    "3d",
    "3d render",
    "photorealistic",
    "photorealism",
    "hyperrealistic",
    "unreal engine",
    "octane render",
    "cgi",
    "live action",
)

NICHE_BRIEFS: dict[str, str] = {
    "educational_facts": (
        "surprising, verifiable 'did you know' facts delivered as a fast explainer with a clear visual payoff"
    ),
    "ai_tech_tips": (
        "practical AI, app, and tech tips that teach one immediately useful trick or tool"
    ),
    "personal_finance": (
        "smart money habits, saving hacks, and beginner investing lessons with concrete numbers and a clear takeaway"
    ),
    "comedy_twist_stories": (
        "funny, relatable English storytime shorts that end in a sharp, surprising twist"
    ),
    "pet_stories": (
        "heartwarming or funny pet stories with an emotional arc and an uplifting or surprising ending"
    ),
}
DEFAULT_NICHE = "comedy_twist_stories"


@dataclass(frozen=True)
class SceneSpec:
    """Single scene specification for voiceover and 2D animation."""

    scene_number: int
    duration_sec: float
    narration: str
    delivery: str
    caption: str
    visual_prompt_2d: str
    mood: str
    camera_motion: str
    character_action: str
    color_palette: list[str] = field(default_factory=list)
    speaker: str = ""
    voice: str = ""
    audio_path: str = ""


@dataclass(frozen=True)
class StoryScript:
    """Complete structured 30-60s Shorts story and YouTube metadata."""

    title: str
    hook_summary: str
    twist_summary: str
    total_estimated_duration_sec: float
    youtube_title: str
    youtube_description: str
    youtube_tags: list[str]
    scenes: list[SceneSpec]
    content_lang: str = "en"
    model_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "content_lang": self.content_lang,
            "title": self.title,
            "hook_summary": self.hook_summary,
            "twist_summary": self.twist_summary,
            "total_estimated_duration_sec": self.total_estimated_duration_sec,
            "youtube_title": self.youtube_title,
            "youtube_description": self.youtube_description,
            "youtube_tags": self.youtube_tags,
            "model_used": self.model_used,
            "scenes": [
                {
                    "scene_number": s.scene_number,
                    "duration_sec": s.duration_sec,
                    "narration": s.narration,
                    "delivery": s.delivery,
                    "speaker": s.speaker,
                    "voice": s.voice,
                    "caption": s.caption,
                    "visual_prompt_2d": s.visual_prompt_2d,
                    "mood": s.mood,
                    "camera_motion": s.camera_motion,
                    "character_action": s.character_action,
                    "color_palette": s.color_palette,
                    "audio_path": s.audio_path,
                }
                for s in self.scenes
            ],
        }


RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": [
        "title",
        "hook_summary",
        "twist_summary",
        "total_estimated_duration_sec",
        "youtube_title",
        "youtube_description",
        "youtube_tags",
        "scenes",
    ],
    "properties": {
        "title": {"type": "STRING"},
        "hook_summary": {"type": "STRING"},
        "twist_summary": {"type": "STRING"},
        "total_estimated_duration_sec": {"type": "NUMBER"},
        "youtube_title": {"type": "STRING"},
        "youtube_description": {"type": "STRING"},
        "youtube_tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "scenes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": [
                    "scene_number",
                    "duration_sec",
                    "narration",
                    "delivery",
                    "caption",
                    "visual_prompt_2d",
                    "mood",
                    "camera_motion",
                    "character_action",
                    "color_palette",
                ],
                "properties": {
                    "scene_number": {"type": "INTEGER"},
                    "duration_sec": {"type": "NUMBER"},
                    "narration": {"type": "STRING"},
                    "delivery": {"type": "STRING"},
                    "speaker": {"type": "STRING"},
                    "voice": {"type": "STRING"},
                    "caption": {"type": "STRING"},
                    "visual_prompt_2d": {"type": "STRING"},
                    "mood": {"type": "STRING"},
                    "camera_motion": {"type": "STRING"},
                    "character_action": {"type": "STRING"},
                    "color_palette": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
            },
        },
    },
}


def _build_system_instruction(content_lang: str, selected_niche: str | None = None) -> str:
    language_label = LANGUAGE_LABELS[content_lang]
    language_rule = (
        "Write ALL narration, captions, title, summaries, and metadata in natural, "
        "punchy English. Do not use Devanagari script."
        if content_lang == "en"
        else "Write ALL narration, captions, title, summaries, and metadata in natural, "
        "expressive Hindi using Devanagari script only."
    )
    niche_rule = ""
    if selected_niche:
        brief = NICHE_BRIEFS.get(selected_niche, "an original video in the selected winning niche")
        niche_rule = (
            f"\nWinning niche: {selected_niche}. The entire Short MUST be an original "
            f"{selected_niche} video: {brief}. Tailor the title, description, tags, and every "
            "scene's visual cues to this exact niche."
        )
    return f"""You are an expert short-form 2D animated storyteller for YouTube Shorts (1080x1920 vertical, 30 to 60 seconds total).
Content language: {language_label}. {language_rule}{niche_rule}
Create gripping, original stories with:
1. Scene 1 MUST be an intense, curiosity-provoking 3-second hook (duration_sec around 3.0 to 3.5 seconds).
2. Dramatic pacing across 6 to 8 scenes totaling 38 to 55 seconds.
3. A memorable, shocking or clever twist ending in the final scene.
4. Every scene MUST include:
   - narration: the exact spoken line(s) for that scene, kept tight for its duration.
   - delivery: a concise tone/emotion cue for the voice actor (e.g. "urgent whisper", "excited shout", "tense low voice", "playful sarcastic").
   - speaker: optional short speaker label (e.g. "Narrator", "Raju") when useful, else "".
   - voice: optional per-scene Gemini TTS voice override (e.g. "Puck", "Kore", "Charon") only when the scene truly needs a different voice, else "".
   - caption: a punchy 2 to 4 word on-screen kinetic caption phrase (not a full sentence).
5. Keep caption between 2 and 4 words for crisp mobile readability.
6. Every visual_prompt_2d MUST describe a strictly 2D animated flat/cel-shaded vector illustration style (e.g., bold clean outlines, flat 2D colors, storybook/anime 2D cel shading, 9:16 vertical framing). NEVER include 3D, CGI, photorealistic, or live-action terms.
7. mood must be one of: mysterious, tense, dramatic, shocking, hopeful, calm.
8. camera_motion must be one of: zoom_in, zoom_out, pan_left, pan_right, tilt_up, shake.
9. character_action must be one of: walking, thinking, surprised, pointing, running, standing.
10. color_palette must be 3 valid 6-digit hex color strings (e.g. ["#1A1A2E", "#16213E", "#E94560"]) matching the scene mood.
11. youtube_title MUST be catchy (under 90 chars) and include #Shorts. youtube_description MUST include #Shorts and relevant story hashtags in the content language.
Return ONLY valid JSON matching the schema."""


def _is_retryable_status_error(exc: Exception) -> bool:
    """Return True if exception represents capacity, rate-limit, or transient timeout errors."""
    if isinstance(exc, (TimeoutError, OSError)) and "timed out" in str(exc).lower():
        return True
    if "timeout" in type(exc).__name__.lower():
        return True
    if isinstance(exc, APIError):
        code = getattr(exc, "code", None)
        if code in (408, 429, 500, 502, 503, 504):
            return True
        status = str(getattr(exc, "status", "") or "").upper()
        if any(
            token in status
            for token in ("408", "429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")
        ):
            return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "408",
            "429",
            "500",
            "502",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "TOO MANY REQUESTS",
            "SERVICE UNAVAILABLE",
            "TIMED OUT",
        )
    )


def _enforce_2d_prompt(prompt: str) -> str:
    """Strip any accidental 3D/photorealistic terms and enforce 2D animation cues."""
    cleaned = prompt.strip()
    for term in FORBIDDEN_STYLE_TERMS:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", "2D cel-shaded", cleaned, flags=re.IGNORECASE)
    if "2d" not in cleaned.lower():
        cleaned = f"2D flat vector cel-shaded animation style, {cleaned}"
    return f"{cleaned} (strictly 2D animated illustration, no 3D, no photorealism)"


def _normalize_hex_palette(palette: list[str]) -> list[str]:
    valid = [c.strip() for c in palette if isinstance(c, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", c.strip())]
    if len(valid) >= 3:
        return valid[:3]
    defaults = ["#141E30", "#243B55", "#F2A365"]
    return (valid + defaults)[:3]


def _normalize_caption(caption: str, narration: str) -> str:
    """Clamp on-screen caption to a punchy 2-4 word phrase."""
    cleaned = re.sub(r"\s+", " ", caption or "").strip().strip("\"'")
    words = cleaned.split()
    if len(words) < 2:
        words = re.sub(r"\s+", " ", narration or "").strip().split()
    if not words:
        return ""
    return " ".join(words[:4])


def _parse_story_payload(raw_text: str, model_used: str, content_lang: str = "en") -> StoryScript:
    data = json.loads(raw_text)
    raw_scenes = data.get("scenes") or []
    if not raw_scenes:
        raise ValueError("Generated script JSON contains no scenes.")

    scenes: list[SceneSpec] = []
    for idx, item in enumerate(raw_scenes, start=1):
        narration = str(item.get("narration") or item.get("narration_hi") or "").strip()
        if not narration:
            raise ValueError(f"Scene {idx} is missing narration.")
        caption_source = str(item.get("caption") or item.get("caption_hi") or "").strip()
        caption = _normalize_caption(caption_source, narration)
        delivery = str(item.get("delivery") or "").strip() or "natural, engaging storytelling"
        dur = float(item.get("duration_sec", 5.0))
        dur = max(2.5, min(12.0, dur))
        scenes.append(
            SceneSpec(
                scene_number=int(item.get("scene_number", idx)),
                duration_sec=dur,
                narration=narration,
                delivery=delivery,
                caption=caption,
                visual_prompt_2d=_enforce_2d_prompt(str(item.get("visual_prompt_2d", "2D dramatic scene"))),
                mood=str(item.get("mood", "dramatic")).lower().strip(),
                camera_motion=str(item.get("camera_motion", "zoom_in")).lower().strip(),
                character_action=str(item.get("character_action", "standing")).lower().strip(),
                color_palette=_normalize_hex_palette(list(item.get("color_palette") or [])),
                speaker=str(item.get("speaker") or "").strip(),
                voice=str(item.get("voice") or "").strip(),
            )
        )

    title = str(data.get("title") or data.get("title_hi") or data.get("youtube_title") or "").strip()
    yt_title = str(data.get("youtube_title", title or "Short Story")).strip()
    if "#shorts" not in yt_title.lower():
        yt_title = f"{yt_title[:88].rstrip()} #Shorts"
    yt_title = yt_title[:100]

    yt_desc = str(data.get("youtube_description", "")).strip()
    if "#shorts" not in yt_desc.lower():
        yt_desc = f"{yt_desc}\n\n#Shorts #2DAnimation".strip()

    tags = [str(t).strip() for t in (data.get("youtube_tags") or []) if str(t).strip()]
    required_tags = (
        ("Shorts", "2DAnimation", "HindiStory", "HindiKahani")
        if content_lang == "hi"
        else ("Shorts", "2DAnimation", "EnglishStory", "EnglishShorts")
    )
    for required_tag in required_tags:
        if required_tag.lower() not in {t.lower() for t in tags}:
            tags.append(required_tag)

    total_est = sum(s.duration_sec for s in scenes)
    return StoryScript(
        title=title or yt_title,
        hook_summary=str(data.get("hook_summary", "")).strip(),
        twist_summary=str(data.get("twist_summary", "")).strip(),
        total_estimated_duration_sec=round(total_est, 2),
        youtube_title=yt_title,
        youtube_description=yt_desc,
        youtube_tags=tags[:15],
        scenes=scenes,
        content_lang=content_lang,
        model_used=model_used,
    )


def _load_trend_report(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        logger.warning("Could not read trend report at %s; continuing without trend context.", path)
        return None


def _resolve_selected_niche(report: dict[str, Any] | None) -> str | None:
    if not report:
        return None
    selected = str(report.get("selected_niche") or "").strip()
    if selected:
        return selected
    scores = report.get("niche_scores")
    if isinstance(scores, dict) and scores:
        try:
            return max(scores, key=lambda n: float(scores[n] or 0.0))
        except (TypeError, ValueError):
            return None
    return None


def _build_trend_context(report: dict[str, Any] | None, content_lang: str) -> str:
    if not report:
        return ""
    selected_niche = _resolve_selected_niche(report)
    patterns = report.get("patterns") or {}
    videos = report.get("videos") or []
    titles = [str(t).strip() for t in (report.get("winning_titles") or []) if str(t).strip()]
    hooks = [str(h).strip() for h in (report.get("winning_hooks") or []) if str(h).strip()]
    if not titles:
        titles = [str(t).strip() for t in (patterns.get("titles") or []) if str(t).strip()]
    if not hooks:
        hooks = [str(h).strip() for h in (patterns.get("hooks") or []) if str(h).strip()]
    topics = [str(t).strip() for t in (patterns.get("topic_patterns") or []) if str(t).strip()]
    tags = [str(t).strip() for t in (patterns.get("tags") or []) if str(t).strip()]
    if not titles and videos:
        titles = [str(v.get("title", "")).strip() for v in videos if v.get("title")]
    if not selected_niche and not titles and not hooks and not topics and not tags:
        return ""

    lang_label = LANGUAGE_LABELS.get(content_lang, "English")
    lines = [
        "YouTube Shorts trend context (top-performing videos from the last 14 days):",
    ]
    if selected_niche:
        brief = NICHE_BRIEFS.get(
            selected_niche, "an original video in the selected winning niche"
        )
        lines.append(f"Selected winning niche: {selected_niche} — {brief}.")
    if titles:
        lines.append("Top 5 winning titles in this niche:")
        lines.extend(f"- {t}" for t in titles[:5])
    if hooks:
        lines.append("Top 5 winning hooks / opening lines:")
        lines.extend(f"- {h}" for h in hooks[:5])
    if topics:
        lines.append("Recurring topic patterns: " + ", ".join(topics[:10]))
    if tags:
        lines.append("Trending tags: " + ", ".join(tags[:12]))
    niche_instruction = (
        f"The entire Short MUST be an original {selected_niche} video matching this niche's format, "
        "title style, description, tags, and visual scene cues. "
        if selected_niche
        else ""
    )
    lines.append(
        "Use the above ONLY as inspiration for hook structure, pacing, themes, and metadata. "
        f"Write a completely ORIGINAL {lang_label} story with fresh characters, events, and wording; "
        "never copy any trend title, story, or script verbatim. "
        f"{niche_instruction}"
        "Align youtube_title, youtube_description, and youtube_tags with the winning niche and patterns "
        "while keeping the story original, and make every visual_prompt_2d include concrete visual cues for the niche."
    )
    return "\n".join(lines)


def generate_story_script(
    api_key: str,
    topic: str | None = None,
    content_lang: str = "en",
    trend_report_path: str | Path | None = None,
) -> StoryScript:
    """Generate a structured Shorts story script in the configured language."""
    lang = (content_lang or "en").strip().lower()
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported content_lang={content_lang!r}. Supported: {SUPPORTED_LANGS}")

    if "gemini-4-neon" in MODEL_CHAIN:
        raise RuntimeError("Forbidden model gemini-4-neon detected in MODEL_CHAIN.")

    report_path = (
        Path(trend_report_path)
        if trend_report_path is not None
        else Path(__file__).resolve().parent.parent / "output" / "trend_report.json"
    )
    trend_report = _load_trend_report(report_path)
    selected_niche = _resolve_selected_niche(trend_report)
    trend_context = _build_trend_context(trend_report, lang)
    if trend_context:
        logger.info(
            "Loaded trend context from %s (selected_niche=%s)",
            report_path,
            selected_niche or "none",
        )
    else:
        logger.info("No usable trend report at %s; generating without trend context.", report_path)

    system_instruction = _build_system_instruction(lang, selected_niche)
    client = genai.Client(api_key=api_key)
    if topic and topic.strip():
        topic_prompt = f"Topic / Theme: {topic.strip()}."
    elif selected_niche:
        brief = NICHE_BRIEFS.get(
            selected_niche, "an original video in the selected winning niche"
        )
        topic_prompt = (
            f"Winning niche: {selected_niche}. Create an original, high-retention "
            f"{selected_niche} Short: {brief}."
        )
    else:
        topic_prompt = (
            "Choose an original, high-retention suspense, mystery, comedy, karma, or emotional twist "
            "theme suited for short-form vertical video viewers."
        )
    user_prompt = (
        f"{topic_prompt}\n"
        f"Content language: {LANGUAGE_LABELS[lang]}.\n"
        "Generate a complete 30-60 second 1080x1920 2D animated vertical-short story script with a powerful 3-second hook in Scene 1, "
        "escalating tension in the middle scenes, and an unforgettable twist ending in the last scene. "
        "Include narration and a delivery cue for every scene, plus speaker and voice override fields when needed, "
        "and keep every on-screen caption to 2-4 punchy words."
    )
    if trend_context:
        user_prompt += f"\n\n{trend_context}"

    last_error: Exception | None = None
    for idx, model_name in enumerate(MODEL_CHAIN):
        for attempt in range(1, ATTEMPTS_PER_MODEL + 1):
            logger.info(
                "Requesting %s story script from model: %s (attempt %d/%d)",
                lang,
                model_name,
                attempt,
                ATTEMPTS_PER_MODEL,
            )
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.85,
                        response_mime_type="application/json",
                        response_schema=RESPONSE_SCHEMA,
                        http_options=types.HttpOptions(
                            timeout=20000,
                            retry_options=types.HttpRetryOptions(attempts=1),
                        ),
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError(f"Model {model_name} returned an empty response.")
                script = _parse_story_payload(raw_text, model_used=model_name, content_lang=lang)
                logger.info(
                    "Script generated successfully using %s (%s, %d scenes, ~%.1fs).",
                    model_name,
                    lang,
                    len(script.scenes),
                    script.total_estimated_duration_sec,
                )
                return script
            except Exception as exc:
                last_error = exc
                if not _is_retryable_status_error(exc):
                    raise
                if attempt < ATTEMPTS_PER_MODEL:
                    delay = RETRY_BACKOFF_SEC * attempt
                    logger.warning(
                        "Model %s transient error (%s). Retrying in %.1fs.",
                        model_name,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                if idx < len(MODEL_CHAIN) - 1:
                    logger.warning(
                        "Model %s failed after %d attempts (%s). Falling back to %s.",
                        model_name,
                        ATTEMPTS_PER_MODEL,
                        type(exc).__name__,
                        MODEL_CHAIN[idx + 1],
                    )
                    break
                raise

    raise RuntimeError(f"All Gemini models failed: {last_error}")
