"""CLI entrypoint for the automated 9:16 2D animated Hindi Shorts pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from src.animator_2d import render_scene_animations
from src.assembler import assemble_final_video
from src.config import ConfigError, load_config
from src.script_generator import generate_story_script
from src.trend_analyzer import analyze_trends
from src.voiceover import generate_scene_voiceovers
from src.youtube_uploader import upload_youtube_short


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai.models"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Automated 30-60s 9:16 2D animated Hindi YouTube Shorts pipeline.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and generate the structured Hindi story script only (no audio/video/upload).",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Build the complete 1080x1920 MP4 locally in output/ without uploading to YouTube.",
    )
    parser.add_argument(
        "--refresh-trends",
        action="store_true",
        help="Force a fresh YouTube Shorts trend fetch even if today's cached trend_report.json exists.",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Optional story theme or topic hint.",
    )
    parser.add_argument(
        "--privacy",
        choices=("public", "unlisted", "private"),
        default="public",
        help="YouTube upload privacy status (default: public).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> int:
    logger = logging.getLogger("src.main")

    try:
        config = load_config()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Configuration loaded: %s", config)

    trend_report = analyze_trends(config, refresh=args.refresh_trends)
    logger.info(
        "Trend analysis stage complete: selected_niche=%s, niche_scores=%s, %d top Shorts in report.",
        trend_report.get("selected_niche"),
        trend_report.get("niche_scores"),
        len(trend_report.get("videos") or []),
    )

    script = generate_story_script(
        api_key=config.gemini_api_key,
        topic=args.topic,
        content_lang=config.content_lang,
        trend_report_path=config.output_dir / "trend_report.json",
    )

    script_out = config.output_dir / "latest_script.json"
    script_out.write_text(json.dumps(script.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved structured script to %s (content_lang=%s)", script_out, config.content_lang)

    if args.dry_run:
        print(json.dumps(script.to_dict(), ensure_ascii=False, indent=2))
        logger.info("Dry run completed successfully (no media rendered or uploaded).")
        return 0

    work_dir = Path(tempfile.mkdtemp(prefix="short_2d_"))
    try:
        scene_audios = generate_scene_voiceovers(
            script.scenes,
            work_dir=work_dir,
            script=script,
            json_path=script_out,
            content_lang=config.content_lang,
            gemini_model=config.gemini_tts_model,
            gemini_voice=config.gemini_tts_voice,
            edge_voice=config.edge_tts_voice,
        )
        scene_videos = render_scene_animations(
            script.scenes,
            scene_audios=scene_audios,
            work_dir=work_dir,
            fps=config.fps,
        )
        final_mp4 = assemble_final_video(
            script=script,
            scene_videos=scene_videos,
            scene_audios=scene_audios,
            assets_dir=config.assets_dir,
            output_dir=config.output_dir,
            work_dir=work_dir,
        )
        logger.info("Final Short MP4 created: %s", final_mp4)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if args.skip_upload:
        logger.info("Skipping YouTube upload (--skip-upload specified).")
        return 0

    result = upload_youtube_short(
        config=config,
        video_path=final_mp4,
        script=script,
        privacy_status=args.privacy,
    )
    logger.info("Uploaded YouTube Short successfully: %s", result.shorts_url)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    _configure_logging(verbose=args.verbose)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
