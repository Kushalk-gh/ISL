"""On-demand video validation and normalization before RTMPose processing.

Original source files are never modified. Videos that decode correctly are used
as-is. Suspect videos are normalized to progressive H.264 in a separate cache.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "output" / "processed_video_cache"

# Sample multiple points in the clip. A single black frame is not considered a
# decoding failure because legitimate clips can begin/end with a fade or blank.
SAMPLE_POSITIONS = (0.0, 0.25, 0.50, 0.75, 0.95)
BLACK_MEAN_MAX = 0.5
BLACK_STD_MAX = 0.5


def _sample_video(path: Path) -> Dict[str, object]:
    """Read representative frames and detect decode failures/black-frame output."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False, "readable": 0, "black": 0, "frames": 0}

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    readable = 0
    black = 0
    sampled = 0
    try:
        for fraction in SAMPLE_POSITIONS:
            if frame_count > 0:
                frame_index = min(frame_count - 1, max(0, round((frame_count - 1) * fraction)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            sampled += 1
            if not ok or frame is None or frame.size == 0:
                continue
            readable += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean = float(gray.mean())
            std = float(gray.std())
            # Treat a frame as decoder-black only when virtually every pixel is
            # black and there is no image variation. Dark scenes remain valid.
            if mean <= BLACK_MEAN_MAX and std <= BLACK_STD_MAX:
                black += 1
    finally:
        cap.release()

    return {
        "opened": True,
        "readable": readable,
        "black": black,
        "frames": sampled,
        "frame_count": frame_count,
    }


def _needs_normalization(stats: Dict[str, object]) -> bool:
    if not stats.get("opened"):
        return True
    readable = int(stats.get("readable", 0))
    black = int(stats.get("black", 0))
    sampled = int(stats.get("frames", len(SAMPLE_POSITIONS)))
    # Require a strong signal: at least four of five samples are black/unreadable,
    # or fewer than three samples can be decoded.
    return readable < 3 or (black + (sampled - readable)) >= 4


def _cache_path(source: Path, cache_dir: Path) -> Path:
    stat = source.stat()
    identity = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.stem)[:48]
    return cache_dir / f"{safe_stem}_{digest}_progressive.mp4"


def prepare_video_for_pose(
    source_path: str | Path,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    timeout: int = 900,
) -> Tuple[Path, str]:
    """Return an OpenCV-readable source or a normalized cached MP4.

    Returns (path, action), where action is 'original', 'cache', or 'normalized'.
    Raises RuntimeError with a safe, actionable message if conversion/validation
    cannot produce readable frames.
    """
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise RuntimeError(f"Video source does not exist: {source}")

    original_stats = _sample_video(source)
    if not _needs_normalization(original_stats):
        return source, "original"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "This video cannot be decoded reliably by OpenCV, and FFmpeg is not installed. "
            "Install FFmpeg, then restart the application."
        )

    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = _cache_path(source, cache)

    if destination.is_file() and destination.stat().st_size > 0:
        cached_stats = _sample_video(destination)
        if not _needs_normalization(cached_stats):
            return destination, "cache"
        destination.unlink(missing_ok=True)

    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    temporary.unlink(missing_ok=True)

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        "yadif=deint=interlaced,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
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
        raise RuntimeError(f"Could not start FFmpeg ({type(exc).__name__}).") from None

    if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        # Do not include arbitrary source URLs/credentials or full command lines.
        detail = (result.stderr or "").strip().splitlines()
        safe_detail = detail[-1][:240] if detail else "No FFmpeg diagnostic was provided."
        raise RuntimeError(f"FFmpeg could not normalize this video: {safe_detail}")

    converted_stats = _sample_video(temporary)
    if _needs_normalization(converted_stats):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "The video remained unreadable after FFmpeg normalization. "
            "Please inspect the source clip or choose another recording."
        )

    temporary.replace(destination)
    return destination, "normalized"