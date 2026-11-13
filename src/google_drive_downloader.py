
import os
import re
import requests

from pathlib import Path
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
CACHE_DIR = PROJECT_ROOT / "output" / "drive_cache"

DRIVE_API_URL = "https://www.googleapis.com/drive/v3/files"

DEFAULT_PROXY = "http://192.168.101.19:3128"


def load_api_key():
    """Load Google Drive API key without exposing it."""

    api_key = os.environ.get("GOOGLE_DRIVE_API_KEY")

    if api_key:
        return api_key.strip()

    if not ENV_FILE.exists():
        raise RuntimeError("Google Drive configuration is missing.")

    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()

        if line.startswith("GOOGLE_DRIVE_API_KEY="):
            value = line.split("=", 1)[1].strip()
            value = value.strip('"').strip("'")

            if value:
                return value

    raise RuntimeError("Google Drive API key is not configured.")


def get_proxy_config():
    """Get optional proxy configuration."""

    proxy = (
        os.environ.get("ISL_GOOGLE_DRIVE_PROXY")
        or DEFAULT_PROXY
    )

    return {
        "http": proxy,
        "https": proxy,
    }


def safe_filename(filename):
    """Prevent directory traversal and unsafe filenames."""

    filename = Path(filename).name
    filename = re.sub(r"[^A-Za-z0-9._() -]", "_", filename)

    if not filename or filename in (".", ".."):
        raise ValueError("Invalid video filename.")

    return filename


def download_drive_video(
    file_id,
    filename,
    expected_size=None,
    cache_dir=CACHE_DIR,
    timeout=60,
):
    """
    Download one Google Drive video using streamed requests.

    Existing valid cached files are reused.
    """

    if not file_id or not isinstance(file_id, str):
        raise ValueError("A valid Google Drive file ID is required.")

    filename = safe_filename(filename)

    if expected_size is not None:
        expected_size = int(expected_size)

        if expected_size < 0:
            raise ValueError("Invalid expected file size.")

    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Use Drive ID in filename to prevent duplicate-name collisions.
    destination = cache_dir / f"{file_id}_{filename}"

    if destination.exists():
        if (
            expected_size is None
            or destination.stat().st_size == expected_size
        ):
            if destination.stat().st_size > 0:
                return destination

    temporary_file = destination.with_name(
        destination.name + ".part"
    )

    api_key = load_api_key()

    url = f"{DRIVE_API_URL}/{quote(file_id, safe='')}"

    
    try:
        with requests.get(
            url,
            params={"alt": "media", "key": api_key},
            proxies=get_proxy_config(),
            stream=True,
            timeout=timeout,
        ) as response:

            if response.status_code != 200:
                raise RuntimeError(
                    f"Google Drive request failed (HTTP {response.status_code})."
                )

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if not (
                content_type.startswith("video/")
                or content_type == "application/octet-stream"
            ):
                raise RuntimeError(
                    "Google Drive did not return video content."
                )

            downloaded_size = 0

            with temporary_file.open("wb") as output:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if not chunk:
                        continue

                    output.write(chunk)
                    downloaded_size += len(chunk)

            if downloaded_size == 0:
                raise RuntimeError("Downloaded video is empty.")

            if (
                expected_size is not None
                and downloaded_size != expected_size
            ):
                raise RuntimeError(
                    "Downloaded file size does not match inventory."
                )

        # Atomic rename after successful validation.
        temporary_file.replace(destination)

        return destination

    except requests.RequestException as exc:
        if temporary_file.exists():
            temporary_file.unlink()

        raise RuntimeError(
            f"Google Drive download failed ({type(exc).__name__})."
        ) from None

    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()

        raise
