"""YouTube Data API v3 OAuth token refresh, public API verification, and Shorts uploader."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from src.config import AppConfig
from src.script_generator import StoryScript

logger = logging.getLogger(__name__)

YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
YOUTUBE_UPLOAD_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
YOUTUBE_CATEGORIES_URL = "https://www.googleapis.com/youtube/v3/videoCategories"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"


@dataclass(frozen=True)
class UploadResult:
    """Result returned after uploading a Short to YouTube."""

    video_id: str
    watch_url: str
    shorts_url: str
    title: str
    privacy_status: str


def verify_public_api_access(youtube_api_key: str, region_code: str = "IN") -> bool:
    """Perform a public YouTube Data API v3 check using YOUTUBE_API_KEY without exposing secrets."""
    try:
        resp = requests.get(
            YOUTUBE_CATEGORIES_URL,
            params={
                "part": "snippet",
                "regionCode": region_code,
                "key": youtube_api_key,
            },
            timeout=15,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"YouTube public API network check failed ({type(exc).__name__}).") from None

    if resp.status_code != 200:
        raise RuntimeError(f"YouTube public API check returned HTTP {resp.status_code}.")

    data = resp.json()
    items = data.get("items") or []
    logger.info("YouTube public Data API check passed (%d categories returned for %s).", len(items), region_code)
    return True


def verify_uploaded_video_public_status(youtube_api_key: str, video_id: str) -> str | None:
    """Query public video snippet/status via YOUTUBE_API_KEY when available."""
    try:
        resp = requests.get(
            YOUTUBE_VIDEOS_URL,
            params={"part": "status", "id": video_id, "key": youtube_api_key},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        items = resp.json().get("items") or []
        if not items:
            return None
        return str(items[0].get("status", {}).get("uploadStatus", ""))
    except requests.RequestException:
        return None


def refresh_oauth_credentials(config: AppConfig) -> Credentials:
    """Refresh OAuth2 access token using client ID, client secret, and refresh token."""
    creds = Credentials(
        token=None,
        refresh_token=config.youtube_refresh_token,
        token_uri=YOUTUBE_TOKEN_URI,
        client_id=config.youtube_client_id,
        client_secret=config.youtube_client_secret,
        scopes=YOUTUBE_UPLOAD_SCOPES,
    )
    creds.refresh(Request())
    if not creds.token:
        raise RuntimeError("Failed to refresh YouTube OAuth access token.")
    logger.info("YouTube OAuth access token refreshed successfully.")
    return creds


def upload_youtube_short(
    config: AppConfig,
    video_path: Path,
    script: StoryScript,
    privacy_status: str = "public",
    category_id: str = "24",
) -> UploadResult:
    """Validate public API key, refresh OAuth token, and upload the MP4 as a YouTube Short."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Final MP4 not found for upload: {video_path}")

    verify_public_api_access(config.youtube_api_key)
    creds = refresh_oauth_credentials(config)

    title = script.youtube_title.strip()
    if "#shorts" not in title.lower():
        title = f"{title[:88].rstrip()} #Shorts"
    title = title[:100]

    description = script.youtube_description.strip()
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts".strip()

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": script.youtube_tags,
            "categoryId": category_id,
            "defaultLanguage": "hi",
            "defaultAudioLanguage": "hi",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    media = MediaFileUpload(
        str(video_path),
        chunksize=8 * 1024 * 1024,
        resumable=True,
        mimetype="video/mp4",
    )

    logger.info("Uploading YouTube Short (%s, privacy=%s)...", video_path.name, privacy_status)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status is not None:
            logger.info("Upload progress: %.1f%%", status.progress() * 100.0)

    video_id = str(response["id"])
    upload_status = verify_uploaded_video_public_status(config.youtube_api_key, video_id)
    if upload_status:
        logger.info("YouTube public API verified video %s (uploadStatus=%s).", video_id, upload_status)

    return UploadResult(
        video_id=video_id,
        watch_url=f"https://www.youtube.com/watch?v={video_id}",
        shorts_url=f"https://www.youtube.com/shorts/{video_id}",
        title=title,
        privacy_status=privacy_status,
    )
