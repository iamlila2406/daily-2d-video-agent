"""9:16 (1080x1920) 2D cel-shaded vector animation renderer matched to scene audio timing."""

from __future__ import annotations

import logging
import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config import SCENE_BEAT_PADDING_SEC
from src.script_generator import SceneSpec
from src.voiceover import SceneAudio, get_ffmpeg_executable

logger = logging.getLogger(__name__)

OUT_W = 1080
OUT_H = 1920
CANVAS_W = 1296
CANVAS_H = 2304


@dataclass(frozen=True)
class SceneVideo:
    """Rendered 2D animated clip for a single scene."""

    scene_number: int
    video_path: Path
    duration_sec: float
    frame_count: int


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _create_gradient_bg(w: int, h: int, top_rgb: tuple[int, int, int], mid_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    upper = y < 0.55
    t_up = np.clip(y / 0.55, 0.0, 1.0)
    t_low = np.clip((y - 0.55) / 0.45, 0.0, 1.0)

    for ch in range(3):
        up_vals = top_rgb[ch] * (1.0 - t_up) + mid_rgb[ch] * t_up
        low_vals = mid_rgb[ch] * (1.0 - t_low) + bot_rgb[ch] * t_low
        col = np.where(upper, up_vals, low_vals)
        arr[:, :, ch] = np.broadcast_to(col.astype(np.uint8), (h, w))
    return Image.fromarray(arr, mode="RGB")


def _detect_environment(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in ("city", "street", "building", "room", "house", "office", "train", "station", "school", "शहर", "कमरा")):
        return "urban"
    if any(k in p for k in ("forest", "jungle", "tree", "woods", "village", "temple", "जंगल", "गाँव")):
        return "forest"
    return "mountains"


def _build_static_backdrop(scene: SceneSpec) -> Image.Image:
    """Create oversized 2D cel-shaded multi-layer background."""
    c_top = _hex_to_rgb(scene.color_palette[0])
    c_mid = _hex_to_rgb(scene.color_palette[1])
    c_acc = _hex_to_rgb(scene.color_palette[2])
    c_bot = _lerp_color(c_mid, (12, 14, 24), 0.55)

    img = _create_gradient_bg(CANVAS_W, CANVAS_H, c_top, c_mid, c_bot).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    rng = random.Random(scene.scene_number * 997)

    # Stars for night/mysterious/tense scenes
    if scene.mood in ("mysterious", "tense", "shocking", "dramatic"):
        for _ in range(55):
            sx = rng.randint(40, CANVAS_W - 40)
            sy = rng.randint(50, int(CANVAS_H * 0.52))
            sr = rng.choice([2, 2, 3, 4])
            alpha = rng.randint(90, 210)
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 250, 230, alpha))

    # Stylized 2D Sun or Moon with flat cel halo
    cel_x = int(CANVAS_W * (0.72 if scene.scene_number % 2 == 0 else 0.28))
    cel_y = int(CANVAS_H * 0.22)
    cel_r = 95
    draw.ellipse([cel_x - cel_r - 45, cel_y - cel_r - 45, cel_x + cel_r + 45, cel_y + cel_r + 45], fill=(*c_acc, 45))
    draw.ellipse([cel_x - cel_r - 18, cel_y - cel_r - 18, cel_x + cel_r + 18, cel_y + cel_r + 18], fill=(*c_acc, 85))
    sun_fill = (255, 242, 200, 245) if scene.mood in ("mysterious", "calm", "tense") else (*c_acc, 245)
    draw.ellipse([cel_x - cel_r, cel_y - cel_r, cel_x + cel_r, cel_y + cel_r], fill=sun_fill, outline=(25, 20, 35, 220), width=5)

    # Distant mountain ridge (2D layered vector shapes)
    horizon_y = int(CANVAS_H * 0.64)
    ridge_far = [
        (0, horizon_y + 120),
        (0, horizon_y - 60),
        (220, horizon_y - 190),
        (480, horizon_y - 75),
        (760, horizon_y - 240),
        (1020, horizon_y - 110),
        (CANVAS_W, horizon_y - 170),
        (CANVAS_W, horizon_y + 120),
    ]
    draw.polygon(ridge_far, fill=(*_lerp_color(c_mid, (18, 22, 38), 0.45), 255))

    env_kind = _detect_environment(scene.visual_prompt_2d)
    silhouette_col = _lerp_color(c_top, (15, 16, 26), 0.72)
    outline_col = (10, 10, 18, 255)

    if env_kind == "urban":
        x = -20
        while x < CANVAS_W + 40:
            bw = rng.randint(110, 190)
            bh = rng.randint(220, 520)
            top_y = horizon_y + 60 - bh
            draw.rectangle([x, top_y, x + bw, horizon_y + 90], fill=(*silhouette_col, 255), outline=outline_col, width=5)
            # Lit 2D windows
            for wy in range(top_y + 28, horizon_y + 20, 44):
                for wx in range(x + 20, x + bw - 26, 36):
                    if rng.random() < 0.45:
                        draw.rectangle([wx, wy, wx + 18, wy + 24], fill=(*c_acc, 210))
            x += bw - 10
    elif env_kind == "forest":
        for tx in range(30, CANVAS_W, 115):
            th = rng.randint(240, 430)
            ty = horizon_y + 70
            # Trunk
            draw.rectangle([tx - 14, ty - th // 2, tx + 14, ty + 40], fill=(28, 20, 24, 255), outline=outline_col, width=4)
            # Layered 2D triangle canopy
            for k in range(3):
                kw = 95 - k * 18
                ky = ty - th // 2 - k * 70
                draw.polygon(
                    [(tx, ky - 110), (tx - kw, ky + 30), (tx + kw, ky + 30)],
                    fill=(*silhouette_col, 255),
                    outline=outline_col,
                    width=5,
                )
    else:
        ridge_near = [
            (0, horizon_y + 160),
            (0, horizon_y + 20),
            (310, horizon_y - 120),
            (640, horizon_y + 10),
            (940, horizon_y - 150),
            (CANVAS_W, horizon_y - 20),
            (CANVAS_W, horizon_y + 160),
        ]
        draw.polygon(ridge_near, fill=(*silhouette_col, 255), outline=outline_col, width=5)

    # Foreground ground plane with crisp 2D horizon line
    ground_col = _lerp_color(silhouette_col, (8, 8, 14), 0.55)
    draw.rectangle([0, horizon_y + 60, CANVAS_W, CANVAS_H], fill=(*ground_col, 255))
    draw.line([(0, horizon_y + 60), (CANVAS_W, horizon_y + 60)], fill=outline_col, width=6)

    # Perspective road / path lines in foreground
    mid_x = CANVAS_W // 2
    draw.polygon(
        [(mid_x - 70, horizon_y + 60), (mid_x + 70, horizon_y + 60), (mid_x + 360, CANVAS_H), (mid_x - 360, CANVAS_H)],
        fill=(*_lerp_color(ground_col, c_mid, 0.28), 255),
        outline=outline_col,
        width=5,
    )
    return img


def _is_twist_beat(scene: SceneSpec, total_scenes: int) -> bool:
    """Twist beats get punch-zoom camera moves and heightened expressions."""
    if scene.mood in ("shocking", "dramatic"):
        return True
    return scene.scene_number >= max(1, total_scenes - 1)


def _pick_expression(scene: SceneSpec, t: float, twist_beat: bool) -> int:
    """Cycle character expressions over time: 0=neutral, 1=surprised/wide, 2=determined/tense."""
    cycle = int(t / 1.25)
    if twist_beat or scene.mood == "shocking" or scene.character_action == "surprised":
        return 1 if cycle % 2 == 0 else 2
    if scene.mood in ("hopeful", "calm"):
        return 0 if cycle % 3 else 1
    if scene.mood in ("tense", "mysterious", "dramatic"):
        return 2 if cycle % 2 == 0 else 0
    return cycle % 3


def _draw_2d_character(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    scale: float,
    t: float,
    scene: SceneSpec,
    accent_rgb: tuple[int, int, int],
    twist_beat: bool = False,
) -> None:
    """Draw a bold-outlined 2D cel-shaded animated character with idle motion and expression swaps."""
    action = scene.character_action
    mood = scene.mood
    outline = (16, 16, 26, 255)
    skin = (236, 190, 152, 255)
    skin_shadow = (212, 160, 122, 255)
    hair = (28, 24, 34, 255)
    jacket = (*_lerp_color(accent_rgb, (45, 70, 120), 0.35), 255)
    pants = (32, 36, 52, 255)

    bob = math.sin(t * (7.0 if action in ("walking", "running") else 2.6)) * (14 if action == "running" else 6)
    stride = math.sin(t * (8.5 if action == "running" else 5.0)) if action in ("walking", "running") else 0.0

    y0 = cy + bob * scale
    w = max(3, int(6 * scale))

    # Idle sway and breathing so standing scenes stay alive
    sway = math.sin(t * 1.9) * 6.0 * scale
    breathe = math.sin(t * 2.6 + 0.5) * 3.5 * scale
    bx = cx + sway

    # Drop shadow on ground
    shadow_y = int(cy + 295 * scale)
    draw.ellipse([cx - int(95 * scale), shadow_y - int(22 * scale), cx + int(95 * scale), shadow_y + int(22 * scale)], fill=(0, 0, 0, 105))

    # Legs
    hip_y = y0 + 95 * scale
    leg_len = 185 * scale
    left_dx = stride * 48 * scale
    right_dx = -stride * 48 * scale
    draw.line([(cx - 26 * scale, hip_y), (cx - 32 * scale + left_dx, hip_y + leg_len)], fill=pants, width=int(34 * scale))
    draw.line([(cx + 26 * scale, hip_y), (cx + 32 * scale + right_dx, hip_y + leg_len)], fill=pants, width=int(34 * scale))
    # Shoes
    for lx in (cx - 32 * scale + left_dx, cx + 32 * scale + right_dx):
        draw.ellipse([lx - 26 * scale, hip_y + leg_len - 12 * scale, lx + 28 * scale, hip_y + leg_len + 18 * scale], fill=(22, 22, 30, 255), outline=outline, width=w)

    # Torso (2D cel-shaded coat)
    torso_top = y0 - 45 * scale + breathe
    torso_bot = hip_y + 18 * scale
    draw.rounded_rectangle(
        [bx - 64 * scale, torso_top, bx + 64 * scale, torso_bot],
        radius=int(26 * scale),
        fill=jacket,
        outline=outline,
        width=w,
    )
    # Cel collar accent
    draw.polygon(
        [(bx - 28 * scale, torso_top), (bx, torso_top + 48 * scale), (bx + 28 * scale, torso_top)],
        fill=(242, 244, 248, 255),
        outline=outline,
        width=max(2, w - 1),
    )

    # Arms
    sh_y = torso_top + 22 * scale
    idle_arm = math.sin(t * 2.1) * 10 * scale
    if action == "pointing":
        draw.line([(bx - 58 * scale, sh_y), (bx - 95 * scale, sh_y + 105 * scale)], fill=jacket, width=int(28 * scale))
        draw.line([(bx + 58 * scale, sh_y), (bx + 165 * scale, sh_y - 28 * scale)], fill=jacket, width=int(28 * scale))
        draw.ellipse([bx + 150 * scale, sh_y - 44 * scale, bx + 182 * scale, sh_y - 12 * scale], fill=skin, outline=outline, width=w)
    elif action == "surprised":
        draw.line([(bx - 58 * scale, sh_y), (bx - 108 * scale, sh_y - 52 * scale + idle_arm * 0.4)], fill=jacket, width=int(28 * scale))
        draw.line([(bx + 58 * scale, sh_y), (bx + 108 * scale, sh_y - 52 * scale - idle_arm * 0.4)], fill=jacket, width=int(28 * scale))
    elif action == "thinking":
        draw.line([(bx - 58 * scale, sh_y), (bx - 88 * scale, sh_y + 105 * scale)], fill=jacket, width=int(28 * scale))
        draw.line([(bx + 58 * scale, sh_y), (bx + 24 * scale, torso_top - 10 * scale)], fill=jacket, width=int(28 * scale))
    else:
        arm_swing = stride * 45 * scale + idle_arm
        draw.line([(bx - 58 * scale, sh_y), (bx - 85 * scale - arm_swing, sh_y + 115 * scale)], fill=jacket, width=int(28 * scale))
        draw.line([(bx + 58 * scale, sh_y), (bx + 85 * scale + arm_swing, sh_y + 115 * scale)], fill=jacket, width=int(28 * scale))

    # Neck & Head with subtle idle tilt
    hx = bx + math.sin(t * 1.9 + 0.4) * 2.5 * scale
    head_cy = torso_top - 72 * scale + math.sin(t * 2.6) * 2.0 * scale
    head_r = 68 * scale
    draw.rectangle([bx - 18 * scale, torso_top - 22 * scale, bx + 18 * scale, torso_top + 8 * scale], fill=skin_shadow, outline=outline, width=w)
    draw.ellipse([hx - head_r, head_cy - head_r, hx + head_r, head_cy + head_r], fill=skin, outline=outline, width=w)

    # Hair silhouette
    draw.chord([hx - head_r - 4 * scale, head_cy - head_r - 12 * scale, hx + head_r + 4 * scale, head_cy + 16 * scale], start=185, end=355, fill=hair, outline=outline, width=w)

    expression = _pick_expression(scene, t, twist_beat)

    # Blinking eyes + expression swaps
    blink = (int(t * 10) % 37) == 0
    eye_y = head_cy - 4 * scale
    eye_dx = 26 * scale
    if blink:
        eye_h = 3 * scale
    elif expression == 1:
        eye_h = 17 * scale
    elif expression == 2:
        eye_h = 8 * scale
    else:
        eye_h = 12 * scale
    for ex in (hx - eye_dx, hx + eye_dx):
        draw.ellipse([ex - 11 * scale, eye_y - eye_h, ex + 11 * scale, eye_y + eye_h], fill=(255, 255, 255, 255), outline=outline, width=max(2, w - 2))
        if not blink:
            pupil_r = 4.5 * scale if expression == 2 else 5 * scale
            draw.ellipse([ex - pupil_r, eye_y - pupil_r, ex + pupil_r, eye_y + pupil_r], fill=(22, 22, 34, 255))

    # Eyebrows
    mood_tilt = 8 * scale if mood in ("tense", "dramatic", "shocking") else (-5 * scale if mood == "hopeful" else 0)
    if expression == 1:
        tilt = -8 * scale
        brow_y = eye_y - 26 * scale
    elif expression == 2:
        tilt = 10 * scale
        brow_y = eye_y - 18 * scale
    else:
        tilt = mood_tilt
        brow_y = eye_y - 22 * scale
    draw.line([(hx - eye_dx - 14 * scale, brow_y - tilt), (hx - eye_dx + 14 * scale, brow_y + tilt)], fill=hair, width=max(3, int(6 * scale)))
    draw.line([(hx + eye_dx - 14 * scale, brow_y + tilt), (hx + eye_dx + 14 * scale, brow_y - tilt)], fill=hair, width=max(3, int(6 * scale)))

    # Animated speaking mouth synced with speech cadence
    mouth_y = head_cy + 30 * scale
    talk_amp = 12 if expression != 2 else 6
    talk_open = abs(math.sin(t * 11.5)) * talk_amp * scale
    if expression == 1:
        draw.ellipse([hx - 14 * scale, mouth_y - 12 * scale, hx + 14 * scale, mouth_y + 14 * scale], fill=(120, 30, 40, 255), outline=outline, width=max(2, w - 2))
    else:
        mouth_w = (12 if expression == 2 else 16) * scale
        draw.rounded_rectangle(
            [hx - mouth_w, mouth_y - 3 * scale, hx + mouth_w, mouth_y + 4 * scale + talk_open],
            radius=int(6 * scale),
            fill=(135, 42, 52, 255),
            outline=outline,
            width=max(2, w - 2),
        )


def _apply_camera_motion(
    frame: Image.Image,
    progress: float,
    motion: str,
    frame_idx: int,
    twist_beat: bool = False,
) -> Image.Image:
    """Crop and resize oversized 2D canvas to 1080x1920 with smooth 2D camera motion."""
    max_dx = CANVAS_W - OUT_W
    max_dy = CANVAS_H - OUT_H
    cx_base = max_dx / 2.0
    cy_base = max_dy / 2.0

    if motion == "zoom_in":
        zoom = 1.0 + 0.16 * progress
    elif motion == "zoom_out":
        zoom = 1.16 - 0.16 * progress
    else:
        zoom = 1.06

    if twist_beat:
        # Punch-zoom pulses on twist beats plus a steady push-in.
        for center, amplitude in ((0.16, 0.10), (0.52, 0.17), (0.86, 0.11)):
            pulse = math.exp(-((progress - center) / 0.055) ** 2)
            zoom += amplitude * pulse
        zoom += 0.05 * progress

    crop_w = OUT_W / zoom * (CANVAS_W / OUT_W * 0.92)
    crop_h = crop_w * (OUT_H / OUT_W)
    crop_w = min(float(CANVAS_W), max(float(OUT_W) * 0.72, crop_w))
    crop_h = min(float(CANVAS_H), crop_w * (OUT_H / OUT_W))

    x0 = (CANVAS_W - crop_w) / 2.0
    y0 = (CANVAS_H - crop_h) / 2.0

    if motion == "pan_left":
        x0 += (0.5 - progress) * (CANVAS_W - crop_w) * 0.85
    elif motion == "pan_right":
        x0 += (progress - 0.5) * (CANVAS_W - crop_w) * 0.85
    elif motion == "tilt_up":
        y0 += (0.5 - progress) * (CANVAS_H - crop_h) * 0.75
    elif motion == "shake":
        x0 += math.sin(frame_idx * 1.9) * 18.0
        y0 += math.cos(frame_idx * 2.3) * 14.0
    else:
        x0 = cx_base * (CANVAS_W - crop_w) / max(1.0, max_dx)
        y0 = cy_base * (CANVAS_H - crop_h) / max(1.0, max_dy)

    if twist_beat:
        impact = math.exp(-((progress - 0.52) / 0.04) ** 2)
        x0 += math.sin(frame_idx * 2.7) * 12.0 * impact
        y0 += math.cos(frame_idx * 3.1) * 9.0 * impact

    x0 = max(0.0, min(CANVAS_W - crop_w, x0))
    y0 = max(0.0, min(CANVAS_H - crop_h, y0))

    cropped = frame.crop((int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h)))
    return cropped.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR)


def render_scene_animations(
    scenes: list[SceneSpec],
    scene_audios: list[SceneAudio],
    work_dir: Path,
    fps: int = 30,
) -> list[SceneVideo]:
    """Render 1080x1920 2D animated MP4 clips matching exact scene audio durations."""
    video_dir = work_dir / "scenes"
    video_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_executable()

    audio_by_num = {a.scene_number: a for a in scene_audios}
    total_scenes = len(scenes)
    outputs: list[SceneVideo] = []

    for scene in scenes:
        audio = audio_by_num[scene.scene_number]
        twist_beat = _is_twist_beat(scene, total_scenes)
        duration_sec = audio.duration_sec + SCENE_BEAT_PADDING_SEC
        frame_count = max(1, int(round(duration_sec * fps)))
        out_mp4 = video_dir / f"scene_{scene.scene_number:02d}.mp4"

        logger.info(
            "Rendering 2D animation for Scene %d (%d frames, %.2fs audio + %.2fs beat = %.2fs, motion=%s, twist_beat=%s)...",
            scene.scene_number,
            frame_count,
            audio.duration_sec,
            SCENE_BEAT_PADDING_SEC,
            duration_sec,
            scene.camera_motion,
            twist_beat,
        )

        backdrop = _build_static_backdrop(scene)
        accent_rgb = _hex_to_rgb(scene.color_palette[2])
        rng = random.Random(scene.scene_number * 131)
        clouds = [(rng.randint(0, CANVAS_W), rng.randint(150, 720), rng.randint(90, 170), rng.uniform(0.6, 1.4)) for _ in range(5)]
        particles = [(rng.randint(40, CANVAS_W - 40), rng.randint(250, CANVAS_H - 350), rng.uniform(2.5, 6.0)) for _ in range(28)]

        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{OUT_W}x{OUT_H}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        try:
            for idx in range(frame_count):
                t = idx / float(fps)
                progress = idx / float(max(1, frame_count - 1))
                canvas = backdrop.copy()
                draw = ImageDraw.Draw(canvas, "RGBA")

                # Drifting stylized 2D clouds
                for cx0, cy0, cw, spd in clouds:
                    cx = int((cx0 + t * 28.0 * spd) % (CANVAS_W + 300) - 150)
                    draw.rounded_rectangle([cx - cw, cy0 - 30, cx + cw, cy0 + 30], radius=28, fill=(255, 255, 255, 38))
                    draw.ellipse([cx - cw // 2, cy0 - 55, cx + cw // 2, cy0 + 25], fill=(255, 255, 255, 42))

                # Animated 2D character
                char_x = int(CANVAS_W * 0.5)
                if scene.character_action in ("walking", "running"):
                    char_x += int((progress - 0.5) * 140)
                char_y = int(CANVAS_H * 0.65)
                _draw_2d_character(
                    draw,
                    char_x,
                    char_y,
                    scale=1.55,
                    t=t,
                    scene=scene,
                    accent_rgb=accent_rgb,
                    twist_beat=twist_beat,
                )

                # Atmospheric particles / rain / dramatic flash
                if scene.mood in ("tense", "shocking"):
                    for px, py, pspd in particles:
                        rx = int((px - t * 140 * pspd) % CANVAS_W)
                        ry = int((py + t * 420 * pspd) % CANVAS_H)
                        draw.line([(rx, ry), (rx - 10, ry + 34)], fill=(210, 225, 255, 110), width=3)
                    if scene.mood == "shocking" and idx in (4, 5, 18, 19):
                        draw.rectangle([0, 0, CANVAS_W, CANVAS_H], fill=(255, 255, 255, 115))
                else:
                    for px, py, pspd in particles[:18]:
                        fx = int((px + math.sin(t * 1.8 + py) * 24) % CANVAS_W)
                        fy = int((py - t * 36 * pspd) % CANVAS_H)
                        draw.ellipse([fx - 4, fy - 4, fx + 4, fy + 4], fill=(*accent_rgb, 130))

                final_img = _apply_camera_motion(
                    canvas.convert("RGB"),
                    progress,
                    scene.camera_motion,
                    idx,
                    twist_beat=twist_beat,
                )
                proc.stdin.write(final_img.tobytes())
        finally:
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg scene render failed (exit {ret}): {stderr_bytes.decode(errors='replace')}")

        outputs.append(
            SceneVideo(
                scene_number=scene.scene_number,
                video_path=out_mp4,
                duration_sec=duration_sec,
                frame_count=frame_count,
            )
        )

    return outputs
