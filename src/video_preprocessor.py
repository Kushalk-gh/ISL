"""On-demand video validation and progressive normalization before RTMPose.

Original source files are never modified. Known-good progressive videos are used
as-is. Interlaced, uncertain, or incompatible videos are normalized into a
separate cache as progressive H.264 / yuv420p at 25 FPS.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "output" / "processed_video_cache"
TARGET_FPS = 25.0
SAMPLE_POSITIONS = (0.0, 0.25, 0.50, 0.75, 0.95)


def _run_probe(path: Path) -> Optional[Dict[str, object]]:
    """Read video-stream metadata. Return None if FFprobe cannot inspect it."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None

    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,field_order,r_frame_rate,avg_frame_rate",
        "-of", "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=False
        )
        if result.returncode != 0:
            return None
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") or []
        return streams[0] if streams else None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None


def _parse_fps(value: object) -> Optional[float]:
    try:
        rate = Fraction(str(value))
        fps = float(rate)
        return fps if fps > 0 else None
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _sample_video(path: Path) -> Dict[str, object]:
    """Read representative frames; do not mistake legitimate dark scenes for errors."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False, "readable": 0, "sampled": len(SAMPLE_POSITIONS)}

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    readable = 0
    sampled = 0
    try:
        for fraction in SAMPLE_POSITIONS:
            if frame_count > 0:
                frame_index = min(
                    frame_count - 1,
                    max(0, round((frame_count - 1) * fraction)),
                )
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            sampled += 1
            if ok and frame is not None and frame.size:
                readable += 1
    finally:
        cap.release()

    return {
        "opened": True,
        "readable": readable,
        "sampled": sampled,
        "frame_count": frame_count,
    }


def _is_readable(stats: Dict[str, object]) -> bool:
    return bool(stats.get("opened")) and int(stats.get("readable", 0)) >= 3


def _is_known_compatible(metadata: Optional[Dict[str, object]]) -> bool:
    """Only skip conversion when metadata positively confirms a safe format."""
    if not metadata:
        return False

    codec = str(metadata.get("codec_name") or "").lower()
    pixel_format = str(metadata.get("pix_fmt") or "").lower()
    field_order = str(metadata.get("field_order") or "").lower()
    fps = _parse_fps(metadata.get("avg_frame_rate"))
    if fps is None:
        fps = _parse_fps(metadata.get("r_frame_rate"))

    return (
        codec == "h264"
        and pixel_format == "yuv420p"
        and field_order == "progressive"
        and fps is not None
        and abs(fps - TARGET_FPS) < 0.05
    )


def _cache_path(source: Path, cache_dir: Path) -> Path:
    stat = source.stat()
    identity = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    safe_stem = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in source.stem
    )[:48]
    return cache_dir / f"{safe_stem}_{digest}_progressive_25fps.mp4"


def _valid_cached_video(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    metadata = _run_probe(path)
    if not _is_known_compatible(metadata):
        return False
    return _is_readable(_sample_video(path))


def prepare_video_for_pose(
    source_path: str | Path,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    timeout: int = 900,
) -> Tuple[Path, str]:
    """Return a known-good original or a validated normalized cache file.

    Returns (path, action), where action is 'original', 'cache', or 'normalized'.
    """
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise RuntimeError("The selected video source does not exist.")

    metadata = _run_probe(source)
    source_stats = _sample_video(source)

    # Unknown field order is deliberately treated as suspect. This is important
    # for clips like Myself.mp4, which decoded in OpenCV but emitted interlacing
    # conversion warnings and failed RTMPose until yadif normalization.
    if _is_known_compatible(metadata) and _is_readable(source_stats):
        return source, "original"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "This video needs normalization, but FFmpeg is not installed. "
            "Install FFmpeg and restart the application."
        )

    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = _cache_path(source, cache)

    if _valid_cached_video(destination):
        return destination, "cache"
    destination.unlink(missing_ok=True)

    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    temporary.unlink(missing_ok=True)

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-map", "0:v:0",
        "-vf",
        "yadif=mode=send_frame:parity=auto:deint=all,"
        "format=yuv420p,setfield=prog",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-r", str(int(TARGET_FPS)),
        "-fps_mode", "cfr",
        "-movflags", "+faststart",
        "-an",
        str(temporary),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg video normalization timed out.") from None
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not start FFmpeg ({type(exc).__name__})."
        ) from None

    if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        # Do not expose arbitrary FFmpeg diagnostics or source URLs.
        raise RuntimeError(
            "FFmpeg could not normalize this video. Check that the source file "
            "contains a readable video stream."
        )

    if not _valid_cached_video(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "The normalized video failed validation. Please inspect the source "
            "clip or choose another recording."
        )

    temporary.replace(destination)
    return destination, "normalized"
