"""YouTube Shorts trend analysis with niche scoring and same-day caching (never logs secrets)."""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import (
    AppConfig,
    TREND_MAX_SHORTS_SECONDS,
    TREND_REPORT_FILENAME,
)

logger = logging.getLogger(__name__)

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
VIDEOS_LIST_BATCH_SIZE = 50

ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$"
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "you", "your", "are", "was", "were",
    "have", "has", "had", "but", "not", "all", "can", "her", "his", "she", "him",
    "they", "them", "from", "what", "when", "who", "how", "why", "will", "would",
    "there", "their", "about", "into", "just", "like", "get", "got", "out", "one",
    "shorts", "short", "video", "viral", "ytshorts", "youtube", "subscribe", "new",
}


def _parse_iso_duration(duration: str) -> float:
    match = ISO_DURATION_RE.match(duration or "")
    if not match:
        return 0.0
    parts = match.groupdict()
    days = float(parts.get("days") or 0)
    hours = float(parts.get("hours") or 0)
    minutes = float(parts.get("minutes") or 0)
    seconds = float(parts.get("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _parse_published_at(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _extract_hook(title: str, description: str) -> str:
    cleaned = re.sub(r"\s+", " ", (description or "")).strip()
    if cleaned:
        first_line = cleaned.split(" http")[0].strip()
        sentence = re.split(r"(?<=[.!?])\s+", first_line)[0].strip()
        candidate = sentence or first_line
        if 12 <= len(candidate) <= 160 and not candidate.lower().startswith("#"):
            return candidate
    return (title or "").strip()[:160]


def _extract_topic_patterns(titles: list[str], tags: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    for text in [*titles, *tags]:
        words = [w for w in re.findall(r"[a-zA-Z']+", (text or "").lower()) if len(w) >= 3 and w not in STOPWORDS]
        for w in words:
            counts[w] += 1
        for a, b in zip(words, words[1:]):
            counts[f"{a} {b}"] += 1
    return [phrase for phrase, _ in counts.most_common(10)]


def _trend_report_path(config: AppConfig) -> Path:
    return Path(config.output_dir) / TREND_REPORT_FILENAME


def _http_get_json(url: str, params: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"YouTube trend request failed ({type(exc).__name__})") from None
    if response.status_code != 200:
        raise RuntimeError(f"YouTube trend request returned HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise RuntimeError("YouTube trend response was not valid JSON") from None


def _active_niches(config: AppConfig) -> dict[str, tuple[str, ...]]:
    niches = dict(config.candidate_niches)
    if config.niche_mode != "auto":
        if config.niche_mode not in niches:
            raise RuntimeError(f"Unknown NICHE_MODE niche: {config.niche_mode}")
        return {config.niche_mode: niches[config.niche_mode]}
    return niches


def _search_niche_video_ids(
    config: AppConfig,
    niches: dict[str, tuple[str, ...]],
    published_after: str,
) -> dict[str, list[str]]:
    niche_ids: dict[str, list[str]] = {niche: [] for niche in niches}
    niche_seen: dict[str, set[str]] = {niche: set() for niche in niches}
    errors: list[str] = []

    for niche, keywords in niches.items():
        for keyword in keywords:
            params: dict[str, Any] = {
                "part": "snippet",
                "type": "video",
                "videoDuration": "short",
                "order": "viewCount",
                "publishedAfter": published_after,
                "maxResults": config.trend_search_max_results,
                "q": keyword,
                "key": config.youtube_api_key,
            }
            if config.content_lang == "en":
                params["relevanceLanguage"] = "en"
            elif config.content_lang == "hi":
                params["relevanceLanguage"] = "hi"
            try:
                data = _http_get_json(YOUTUBE_SEARCH_URL, params)
            except RuntimeError as exc:
                errors.append(f"{niche}: {exc}")
                logger.warning("Trend search failed for niche %r keyword %r (%s).", niche, keyword, exc)
                continue
            for item in data.get("items") or []:
                vid = (item.get("id") or {}).get("videoId")
                if vid and vid not in niche_seen[niche]:
                    niche_seen[niche].add(vid)
                    niche_ids[niche].append(vid)

    if errors and not any(niche_ids.values()):
        raise RuntimeError("All YouTube trend search requests failed: " + " | ".join(errors))
    return niche_ids


def _fetch_video_details(config: AppConfig, video_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not video_ids:
        return {}
    details: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for start in range(0, len(video_ids), VIDEOS_LIST_BATCH_SIZE):
        batch = video_ids[start : start + VIDEOS_LIST_BATCH_SIZE]
        params = {
            "part": "snippet,statistics,contentDetails",
            "id": ",".join(batch),
            "key": config.youtube_api_key,
        }
        try:
            data = _http_get_json(YOUTUBE_VIDEOS_URL, params)
        except RuntimeError as exc:
            errors.append(str(exc))
            logger.warning("Trend details batch failed (%s).", exc)
            continue
        for item in data.get("items") or []:
            vid = str(item.get("id") or "")
            if vid:
                details[vid] = item
    if errors and not details:
        raise RuntimeError("All YouTube trend videos.list requests failed: " + " | ".join(errors))
    return details


def _score_niche_videos(
    raw_items: list[dict[str, Any]],
    config: AppConfig,
    now: datetime,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    for item in raw_items:
        vid = str(item.get("id") or "")
        snippet = item.get("snippet") or {}
        stats = item.get("statistics") or {}
        details = item.get("contentDetails") or {}
        duration_sec = _parse_iso_duration(str(details.get("duration") or ""))
        if duration_sec <= 0 or duration_sec > config.trend_max_shorts_seconds:
            continue

        published_at_text = str(snippet.get("publishedAt") or "")
        published_dt = _parse_published_at(published_at_text) or now
        age_days = max((now - published_dt).total_seconds() / 86400.0, 0.0)
        views = int(stats.get("viewCount") or 0)
        likes = int(stats.get("likeCount") or 0)
        comments = int(stats.get("commentCount") or 0)
        title = str(snippet.get("title") or "").strip()
        description = str(snippet.get("description") or "").strip()

        view_velocity = views / max(age_days, 1.0)
        engagement_ratio = (likes + comments) / max(views, 1)
        momentum_score = math.log1p(view_velocity) * (1.0 + 5.0 * min(engagement_ratio, 1.0))

        candidates.append(
            {
                "video_id": vid,
                "title": title,
                "channel_title": str(snippet.get("channelTitle") or ""),
                "published_at": published_at_text,
                "duration_sec": round(duration_sec, 1),
                "views": views,
                "likes": likes,
                "comments": comments,
                "age_days": round(age_days, 2),
                "view_velocity": round(view_velocity, 2),
                "engagement_ratio": round(engagement_ratio, 4),
                "momentum_score": round(momentum_score, 6),
                "score": round(momentum_score, 6),
                "hook": _extract_hook(title, description),
                "tags": [str(t) for t in (snippet.get("tags") or [])][:20],
                "description": re.sub(r"\s+", " ", description)[:400],
                "url": f"https://www.youtube.com/shorts/{vid}" if vid else "",
            }
        )

    candidates.sort(key=lambda c: (c["score"], c["view_velocity"]), reverse=True)
    return candidates


def _select_niche(
    rankings: list[dict[str, Any]],
    config: AppConfig,
    now: datetime,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not rankings:
        return None, {"applied": False, "pool": [], "reason": "no_candidates"}

    if config.niche_mode != "auto":
        selected = next(r for r in rankings if r["niche"] == config.niche_mode)
        return selected, {
            "applied": False,
            "pool": [selected["niche"]],
            "pick_index": 0,
            "reason": "manual_override",
        }

    top_score = rankings[0]["score"]
    if top_score > 0:
        contenders = [
            r for r in rankings[:3] if r["score"] >= top_score * config.trend_niche_rotation_ratio
        ]
    else:
        contenders = rankings[:3]

    if len(contenders) > 1:
        idx = now.date().toordinal() % len(contenders)
        return contenders[idx], {
            "applied": True,
            "pool": [r["niche"] for r in contenders],
            "pick_index": idx,
            "reason": "rotation_among_top_niches",
        }

    return rankings[0], {
        "applied": False,
        "pool": [rankings[0]["niche"]],
        "pick_index": 0,
        "reason": "clear_winner" if top_score > 0 else "only_candidate",
    }


def _build_patterns(videos: list[dict[str, Any]]) -> dict[str, Any]:
    titles = [v["title"] for v in videos if v.get("title")]
    hooks = [v["hook"] for v in videos if v.get("hook")]
    all_tags: list[str] = []
    for video in videos:
        all_tags.extend(video.get("tags") or [])
    unique_tags = list(dict.fromkeys(all_tags))
    tag_counts = Counter(all_tags)
    return {
        "titles": titles,
        "hooks": hooks,
        "topic_patterns": _extract_topic_patterns(titles, unique_tags),
        "tags": [t for t, _ in tag_counts.most_common(15)],
    }


def fetch_trend_report(config: AppConfig) -> dict[str, Any]:
    """Fetch fresh YouTube Shorts trend data, score each niche, and pick a winner."""
    now = datetime.now(timezone.utc)
    published_after = (now - timedelta(days=config.trend_lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    niches = _active_niches(config)
    niche_ids = _search_niche_video_ids(config, niches, published_after)
    all_ids = list(dict.fromkeys(vid for ids in niche_ids.values() for vid in ids))
    details_by_id = _fetch_video_details(config, all_ids)

    top_videos_count = max(1, config.trend_niche_top_videos)
    top_n = max(config.trend_top_n, top_videos_count)
    scored_by_niche: dict[str, list[dict[str, Any]]] = {}
    rankings: list[dict[str, Any]] = []
    niche_videos: dict[str, list[dict[str, Any]]] = {}

    for niche in niches:
        raw_items = [details_by_id[vid] for vid in niche_ids[niche] if vid in details_by_id]
        scored = _score_niche_videos(raw_items, config, now)
        scored_by_niche[niche] = scored
        top_for_score = scored[:top_videos_count]
        niche_videos[niche] = top_for_score
        median_score = (
            round(statistics.median([v["score"] for v in top_for_score]), 6)
            if top_for_score
            else 0.0
        )
        rankings.append(
            {
                "niche": niche,
                "score": median_score,
                "video_count": len(scored),
                "top_videos": top_for_score,
                "median_view_velocity": (
                    round(statistics.median([v["view_velocity"] for v in top_for_score]), 2)
                    if top_for_score
                    else 0.0
                ),
                "median_engagement_ratio": (
                    round(statistics.median([v["engagement_ratio"] for v in top_for_score]), 4)
                    if top_for_score
                    else 0.0
                ),
            }
        )

    rankings.sort(key=lambda r: (r["score"], r["median_view_velocity"]), reverse=True)
    selected, rotation = _select_niche(rankings, config, now)
    selected_niche = selected["niche"] if selected else next(iter(niches))
    selected_videos = scored_by_niche.get(selected_niche, [])
    winning_videos = selected_videos[:top_videos_count]
    niche_scores = {r["niche"]: r["score"] for r in rankings}

    return {
        "date": now.date().isoformat(),
        "generated_at": now.isoformat(),
        "content_lang": config.content_lang,
        "niche_mode": config.niche_mode,
        "lookback_days": config.trend_lookback_days,
        "candidate_niches": list(niches.keys()),
        "selected_niche": selected_niche,
        "niche_scores": niche_scores,
        "niche_rankings": [
            {
                "niche": r["niche"],
                "score": r["score"],
                "video_count": r["video_count"],
                "median_view_velocity": r["median_view_velocity"],
                "median_engagement_ratio": r["median_engagement_ratio"],
                "top_video_ids": [v["video_id"] for v in r["top_videos"]],
            }
            for r in rankings
        ],
        "rotation": rotation,
        "keywords": list(niches.get(selected_niche, ())),
        "winning_titles": [v["title"] for v in winning_videos if v.get("title")][:5],
        "winning_hooks": [v["hook"] for v in winning_videos if v.get("hook")][:5],
        "winning_videos": winning_videos,
        "niche_videos": niche_videos,
        "videos": selected_videos[:top_n],
        "patterns": _build_patterns(selected_videos[:top_n]),
    }


def _fallback_report(config: AppConfig, today: str, niches: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    selected_niche = (
        config.niche_mode if config.niche_mode != "auto" else next(iter(niches))
    )
    return {
        "date": today,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "content_lang": config.content_lang,
        "niche_mode": config.niche_mode,
        "lookback_days": config.trend_lookback_days,
        "candidate_niches": list(niches.keys()),
        "selected_niche": selected_niche,
        "niche_scores": {niche: 0.0 for niche in niches},
        "niche_rankings": [],
        "rotation": {"applied": False, "pool": [selected_niche], "reason": "fallback"},
        "keywords": list(niches.get(selected_niche, ())),
        "winning_titles": [],
        "winning_hooks": [],
        "winning_videos": [],
        "niche_videos": {niche: [] for niche in niches},
        "videos": [],
        "patterns": {"titles": [], "hooks": [], "topic_patterns": [], "tags": []},
        "fetch_error": True,
    }


def analyze_trends(config: AppConfig, *, refresh: bool = False) -> dict[str, Any]:
    """Return a cached same-day trend report or fetch a fresh one.

    Never logs or exposes API keys or other secrets.
    """
    report_path = _trend_report_path(config)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date().isoformat()

    if not refresh and report_path.is_file():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            cache_matches_mode = cached.get("niche_mode", "auto") == config.niche_mode
            cache_has_niche = bool(cached.get("selected_niche")) and isinstance(
                cached.get("niche_scores"), dict
            )
            if (
                cached.get("date") == today
                and not cached.get("fetch_error")
                and cache_matches_mode
                and cache_has_niche
            ):
                logger.info(
                    "Using cached trend report for %s (niche=%s, %d videos): %s",
                    today,
                    cached.get("selected_niche"),
                    len(cached.get("videos") or []),
                    report_path,
                )
                return cached
        except (OSError, ValueError):
            logger.warning("Cached trend report is unreadable; fetching a fresh one.")

    try:
        report = fetch_trend_report(config)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(
            "Trend analysis complete: niche=%s score=%.3f; %d top Shorts saved to %s",
            report.get("selected_niche"),
            float(report.get("niche_scores", {}).get(report.get("selected_niche"), 0.0)),
            len(report.get("videos") or []),
            report_path,
        )
        return report
    except Exception as exc:
        logger.warning("Trend analysis failed (%s).", type(exc).__name__)
        if report_path.is_file():
            try:
                stale = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(stale, dict) and stale.get("selected_niche"):
                    logger.info("Falling back to existing trend report: %s", report_path)
                    return stale
            except (OSError, ValueError):
                pass
        niches = dict(config.candidate_niches)
        fallback = _fallback_report(config, today, niches)
        report_path.write_text(json.dumps(fallback, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.warning("Saved empty trend report fallback to %s", report_path)
        return fallback
