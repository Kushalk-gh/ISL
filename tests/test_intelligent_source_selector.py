from pathlib import Path

from src.intelligent_source_selector import (
    classify_candidate,
    select_best_source,
)


def test_exact_filename_is_eligible():
    result = classify_candidate("Green.mp4", "GREEN")

    assert result is not None
    assert result["match_type"] == "exact"
    assert result["match_rank"] == 0


def test_compound_filename_is_not_eligible():
    assert classify_candidate("Green_Bean.mp4", "GREEN") is None


def test_unrelated_compound_filename_is_not_eligible():
    assert classify_candidate("Green_Room.mp4", "GREEN") is None


def test_approved_alias_is_eligible():
    result = classify_candidate(
        "Color.mp4",
        "COLOUR",
        aliases=["COLOR"],
    )

    assert result is not None
    assert result["match_type"] == "approved_alias"


def test_unapproved_alias_is_rejected():
    assert classify_candidate(
        "Myself.mp4",
        "ME",
        aliases=[],
    ) is None


def test_exact_drive_candidate_beats_local_compound():
    local = [Path("dataset/sentence_signs/Green_Bean.mp4")]
    drive = [{
        "filename": "Green.mp4",
        "drive_file_id": "green-file-id",
        "gloss_status": "needs_review",
    }]

    result = select_best_source("GREEN", local, drive)

    assert result is not None
    assert result["source"] == "Google Drive"
    assert result["candidate"]["filename"] == "Green.mp4"
    assert result["match_type"] == "exact"


def test_exact_match_beats_approved_alias():
    local = [Path("dataset/Color.mp4")]
    drive = [{
        "filename": "Colour.mp4",
        "gloss_status": "verified",
    }]

    result = select_best_source(
        "COLOUR",
        local,
        drive,
        aliases=["COLOR"],
    )

    assert result["candidate"]["filename"] == "Colour.mp4"
    assert result["source"] == "Google Drive"


def test_verified_candidate_wins_with_same_match_quality():
    local = [Path("dataset/Green.mp4")]
    drive = [{
        "filename": "Green.mp4",
        "gloss_status": "verified",
    }]

    result = select_best_source("GREEN", local, drive)

    assert result["source"] == "Google Drive"


def test_local_wins_when_quality_and_verification_are_equal():
    local = [Path("dataset/Green.mp4")]
    drive = [{
        "filename": "Green.mp4",
        "gloss_status": "needs_review",
    }]

    result = select_best_source("GREEN", local, drive)

    assert result["source"] == "Local dataset"


def test_no_candidates_returns_none():
    result = select_best_source("GREEN", [], [])

    assert result is None