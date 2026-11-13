"""Review and selectively download Google Drive videos for ISL vocabulary.

Run from the project root with:
    streamlit run tools/isl_vocabulary_review.py --server.port 8502

This tool reads Google Drive metadata from the existing SQLite catalogue and
uses the existing downloader. It does not modify the catalogue or app.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.catalogue import get_drive_video_records  # noqa: E402
from src.google_drive_downloader import download_drive_video  # noqa: E402


DEFAULT_TERMS = [
    "hello",
    "hi",
    "how",
    "me",
    "want",
    "learn",
    "learning",
    "make",
    "our",
    "we",
    "life",
    "alive",
    "easy",
    "easier",
    "technology",
    "you",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def normalise_words(value: str) -> list[str]:
    """Convert filename/term into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", (value or "").lower())


def matches_term(filename: str, term: str) -> bool:
    """Match complete filename tokens, not unsafe substrings (me != make)."""
    name_tokens = normalise_words(Path(filename).stem)
    term_tokens = normalise_words(term)
    if not name_tokens or not term_tokens or len(term_tokens) > len(name_tokens):
        return False
    width = len(term_tokens)
    return any(name_tokens[i : i + width] == term_tokens for i in range(len(name_tokens) - width + 1))


def format_size(size: int | None) -> str:
    if size is None:
        return "Unknown size"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return "Unknown size"


@st.cache_data(ttl=30, show_spinner="Loading Google Drive catalogue...")
def load_drive_records() -> list[dict]:
    return get_drive_video_records()


def main() -> None:
    st.set_page_config(page_title="ISL Vocabulary Video Review", page_icon="🤟", layout="wide")
    st.title("🤟 ISL Vocabulary Video Review")
    st.caption("Find, selectively download and visually verify Google Drive sign videos.")

    st.info(
        "This is a review-only tool. It reads the existing Drive catalogue and downloads "
        "only the videos you select. It does not change app.py, local videos, or database mappings."
    )

    try:
        records = load_drive_records()
    except Exception as exc:
        st.error(f"Could not load the Drive catalogue ({type(exc).__name__}). Check the project database and try again.")
        st.stop()

    records = [
        record for record in records
        if (record.get("file_extension") or Path(record.get("filename", "")).suffix).lower() in VIDEO_EXTENSIONS
    ]
    st.write(f"Google Drive video records available: **{len(records):,}**")

    left, right = st.columns([2, 1])
    with left:
        term_text = st.text_area(
            "Vocabulary terms (one per line)",
            value="\n".join(DEFAULT_TERMS),
            height=190,
            help="Edit this list to search other vocabulary. Matching uses complete filename words.",
        )
    with right:
        st.markdown("**Search behaviour**")
        st.write("• Exact word-token matching")
        st.write("• Multi-word phrases supported")
        st.write("• `me` will not match `make`")
        st.write("• No videos are downloaded during search")
        max_per_term = st.number_input("Maximum candidates per term", min_value=10, max_value=500, value=100, step=10)

    terms = list(dict.fromkeys(line.strip() for line in term_text.splitlines() if line.strip()))
    if not terms:
        st.warning("Enter at least one vocabulary term.")
        st.stop()

    candidate_groups: dict[str, list[dict]] = {}
    for term in terms:
        matches = [r for r in records if matches_term(r.get("filename", ""), term)]
        matches.sort(key=lambda r: ((r.get("filename") or "").lower(), (r.get("drive_path") or "").lower()))
        candidate_groups[term] = matches[: int(max_per_term)]

    total_candidates = sum(len(items) for items in candidate_groups.values())
    terms_with_matches = sum(bool(items) for items in candidate_groups.values())
    st.subheader("Candidate videos")
    st.write(f"Found **{total_candidates:,}** candidate rows across **{terms_with_matches}** matching terms.")

    selected: dict[str, dict] = {}
    for term, candidates in candidate_groups.items():
        with st.expander(f"{term.upper()} — {len(candidates)} candidate(s)", expanded=bool(candidates and len(candidates) <= 8)):
            if not candidates:
                st.caption("No filename-token match found in the Drive catalogue.")
                continue
            if len(candidates) == int(max_per_term):
                st.warning("Candidate list reached the display limit. Increase the limit if you need to inspect more.")
            for record in candidates:
                file_id = record.get("drive_file_id")
                filename = record.get("filename") or "Unnamed video"
                path = record.get("drive_path") or record.get("relative_path") or "Drive path unavailable"
                size = record.get("file_size_bytes")
                key = f"pick_{term}_{file_id}"
                label = f"{filename}  |  {format_size(size)}"
                if st.checkbox(label, key=key):
                    if file_id:
                        selected[file_id] = record
                st.caption(path)

    st.divider()
    st.subheader("Selected downloads")
    st.write(f"Selected unique videos: **{len(selected)}**")

    if st.button("Download selected videos", type="primary", disabled=not selected):
        completed: list[tuple[dict, Path]] = []
        failures: list[tuple[str, str]] = []
        progress = st.progress(0)
        status = st.empty()
        selected_items = list(selected.values())

        for index, record in enumerate(selected_items, start=1):
            filename = record.get("filename") or "video.mp4"
            file_id = record.get("drive_file_id")
            expected_size = record.get("file_size_bytes")
            status.write(f"Downloading {index}/{len(selected_items)}: {filename}")
            try:
                local_path = download_drive_video(
                    file_id=file_id,
                    filename=filename,
                    expected_size=expected_size,
                )
                completed.append((record, Path(local_path)))
            except Exception as exc:
                # Exception text is intentionally not rendered: it may contain sensitive request details.
                failures.append((filename, type(exc).__name__))
            progress.progress(index / len(selected_items))

        status.empty()
        st.session_state["isl_review_downloads"] = [str(path) for _, path in completed]
        if completed:
            st.success(f"Ready: {len(completed)} video(s). Cached files were reused when already valid.")
        if failures:
            st.error(f"{len(failures)} download(s) failed. Sensitive request details were hidden.")
            for filename, error_type in failures:
                st.write(f"• {filename} — {error_type}")

    downloaded_paths = st.session_state.get("isl_review_downloads", [])
    existing_paths = [Path(value) for value in downloaded_paths if Path(value).is_file()]
    if existing_paths:
        st.divider()
        st.subheader("Video verification")
        st.caption("Watch each clip and decide whether its sign actually represents the vocabulary term. Filename similarity alone is not verification.")
        for video_path in existing_paths:
            st.markdown(f"**{video_path.name}**")
            st.video(str(video_path))
            st.caption(str(video_path))


if __name__ == "__main__":
    main()
