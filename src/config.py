"""Configuration loading and fail-fast secret validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional at runtime
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
OUTPUT_DIR = ROOT_DIR / "output"

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30
MIN_DURATION_SEC = 30
MAX_DURATION_SEC = 60
SCENE_BEAT_PADDING_SEC = 0.35

SUPPORTED_CONTENT_LANGS: tuple[str, ...] = ("en", "hi")
DEFAULT_CONTENT_LANG = "en"
DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_GEMINI_TTS_VOICE = "Aoede"
DEFAULT_EDGE_TTS_VOICES: dict[str, str] = {
    "en": "en-US-AndrewNeural",
    "hi": "hi-IN-MadhurNeural",
}

CANDIDATE_NICHES: dict[str, tuple[str, ...]] = {
    "educational_facts": (
        "did you know facts shorts",
        "amazing facts shorts",
        "science facts shorts",
    ),
    "ai_tech_tips": (
        "ai tools tips shorts",
        "chatgpt tricks shorts",
        "tech tips shorts",
    ),
    "personal_finance": (
        "personal finance tips shorts",
        "money saving tips shorts",
        "investing basics shorts",
    ),
    "comedy_twist_stories": (
        "english comedy shorts",
        "funny storytime shorts",
        "plot twist shorts",
    ),
    "pet_stories": (
        "pet story shorts",
        "funny pet shorts",
        "dog rescue story shorts",
    ),
}
DEFAULT_NICHE_MODE = "auto"
TREND_KEYWORDS: tuple[str, ...] = CANDIDATE_NICHES["comedy_twist_stories"]
TREND_LOOKBACK_DAYS = 14
TREND_SEARCH_MAX_RESULTS = 10
TREND_NICHE_TOP_VIDEOS = 5
TREND_NICHE_ROTATION_RATIO = 0.85
TREND_TOP_N = 10
TREND_MAX_SHORTS_SECONDS = 180
TREND_REPORT_FILENAME = "trend_report.json"

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "YOUTUBE_API_KEY",
    "YOUTUBE_CLIENT_ID",
    "YOUTUBE_CLIENT_SECRET",
    "YOUTUBE_REFRESH_TOKEN",
)


class ConfigError(RuntimeError):
    """Raised when required configuration or secrets are missing."""


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration. Secret fields are excluded from repr."""

    gemini_api_key: str = field(repr=False)
    youtube_api_key: str = field(repr=False)
    youtube_client_id: str = field(repr=False)
    youtube_client_secret: str = field(repr=False)
    youtube_refresh_token: str = field(repr=False)
    root_dir: Path = ROOT_DIR
    assets_dir: Path = ASSETS_DIR
    output_dir: Path = OUTPUT_DIR
    video_width: int = VIDEO_WIDTH
    video_height: int = VIDEO_HEIGHT
    fps: int = VIDEO_FPS
    content_lang: str = DEFAULT_CONTENT_LANG
    gemini_tts_model: str = DEFAULT_GEMINI_TTS_MODEL
    gemini_tts_voice: str = DEFAULT_GEMINI_TTS_VOICE
    edge_tts_voice: str = DEFAULT_EDGE_TTS_VOICES[DEFAULT_CONTENT_LANG]
    candidate_niches: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(CANDIDATE_NICHES)
    )
    niche_mode: str = DEFAULT_NICHE_MODE
    trend_keywords: tuple[str, ...] = TREND_KEYWORDS
    trend_lookback_days: int = TREND_LOOKBACK_DAYS
    trend_search_max_results: int = TREND_SEARCH_MAX_RESULTS
    trend_niche_top_videos: int = TREND_NICHE_TOP_VIDEOS
    trend_niche_rotation_ratio: float = TREND_NICHE_ROTATION_RATIO
    trend_top_n: int = TREND_TOP_N
    trend_max_shorts_seconds: int = TREND_MAX_SHORTS_SECONDS

    def __str__(self) -> str:
        return (
            "AppConfig("
            f"root_dir={self.root_dir}, "
            f"output_dir={self.output_dir}, "
            f"content_lang={self.content_lang}, "
            f"niche_mode={self.niche_mode}, "
            f"resolution={self.video_width}x{self.video_height}@{self.fps}fps, "
            "secrets=***REDACTED***)"
        )


def _env_or_default(name: str, default: str) -> str:
    raw = os.getenv(name)
    cleaned = raw.strip() if raw is not None else ""
    return cleaned or default


def load_config(env_file: Path | None = None) -> AppConfig:
    """Load environment variables (with optional .env fallback) and fail fast if any are missing."""
    if load_dotenv is not None:
        dotenv_path = env_file or (ROOT_DIR / ".env")
        if dotenv_path.is_file():
            load_dotenv(dotenv_path=dotenv_path, override=False)

    values: dict[str, str] = {}
    missing: list[str] = []

    for name in REQUIRED_ENV_VARS:
        raw = os.getenv(name)
        cleaned = raw.strip() if raw is not None else ""
        if not cleaned:
            missing.append(name)
        else:
            values[name] = cleaned

    if missing:
        raise ConfigError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ". Set them in the environment or a local .env file."
        )

    content_lang = _env_or_default("CONTENT_LANG", DEFAULT_CONTENT_LANG).lower()
    if content_lang not in SUPPORTED_CONTENT_LANGS:
        raise ConfigError(
            f"Unsupported CONTENT_LANG={content_lang!r}. "
            f"Supported values: {', '.join(SUPPORTED_CONTENT_LANGS)}."
        )

    gemini_tts_model = _env_or_default("GEMINI_TTS_MODEL", DEFAULT_GEMINI_TTS_MODEL)
    gemini_tts_voice = _env_or_default("GEMINI_TTS_VOICE", DEFAULT_GEMINI_TTS_VOICE)
    edge_tts_voice = _env_or_default("EDGE_TTS_VOICE", DEFAULT_EDGE_TTS_VOICES[content_lang])

    niche_mode = _env_or_default("NICHE_MODE", DEFAULT_NICHE_MODE).strip().lower()
    if niche_mode != "auto" and niche_mode not in CANDIDATE_NICHES:
        valid = ", ".join(("auto", *CANDIDATE_NICHES))
        raise ConfigError(
            f"Unsupported NICHE_MODE={niche_mode!r}. Supported values: {valid}."
        )

    raw_keywords = os.getenv("TREND_KEYWORDS")
    trend_keywords = (
        tuple(k.strip() for k in raw_keywords.split(",") if k.strip())
        if raw_keywords and raw_keywords.strip()
        else TREND_KEYWORDS
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        gemini_api_key=values["GEMINI_API_KEY"],
        youtube_api_key=values["YOUTUBE_API_KEY"],
        youtube_client_id=values["YOUTUBE_CLIENT_ID"],
        youtube_client_secret=values["YOUTUBE_CLIENT_SECRET"],
        youtube_refresh_token=values["YOUTUBE_REFRESH_TOKEN"],
        content_lang=content_lang,
        gemini_tts_model=gemini_tts_model,
        gemini_tts_voice=gemini_tts_voice,
        edge_tts_voice=edge_tts_voice,
        candidate_niches=dict(CANDIDATE_NICHES),
        niche_mode=niche_mode,
        trend_keywords=trend_keywords,
        trend_lookback_days=TREND_LOOKBACK_DAYS,
        trend_search_max_results=TREND_SEARCH_MAX_RESULTS,
        trend_top_n=TREND_TOP_N,
        trend_max_shorts_seconds=TREND_MAX_SHORTS_SECONDS,
    )
