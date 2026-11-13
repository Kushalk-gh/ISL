"""Intelligent source selection for local and Google Drive ISL videos.

Only exact filenames and explicitly approved aliases are eligible for
automatic selection. Compound/partial filename matches are deliberately
excluded to prevent incorrect standalone sign selection.
"""

from pathlib import Path


def normalize_filename(name: str) -> str:
    """Normalize a filename or gloss for comparison."""
    import re

    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def classify_candidate(filename: str, gloss: str, aliases=None):
    """Return match metadata, or None if the candidate is unsafe.

    Match ranks:
        0 = exact filename
        1 = explicitly approved alias

    Partial token and compound matches are not eligible.
    """
    wanted = normalize_filename(gloss)
    stem = normalize_filename(Path(filename).stem)

    normalized_aliases = [
        normalize_filename(alias)
        for alias in (aliases or [])
    ]

    if stem == wanted:
        return {
            "match_type": "exact",
            "match_rank": 0,
            "alias_priority": 0,
        }

    if stem in normalized_aliases:
        return {
            "match_type": "approved_alias",
            "match_rank": 1,
            "alias_priority": normalized_aliases.index(stem),
        }

    return None


def _verification_rank(record) -> int:
    """Verified records rank ahead of records needing review."""
    if isinstance(record, dict):
        return 0 if record.get("gloss_status") == "verified" else 1

    return 1


def select_best_source(gloss, local_candidates, drive_candidates, aliases=None):
    """Choose the best eligible candidate across local and Drive sources.

    Exactness is prioritized before verification status.
    Local wins only when match quality and verification status are equal.

    Returns:
        dict containing source, candidate, match_type and reason,
        or None when no safe candidate exists.
    """
    eligible = []

    for path in local_candidates or []:
        path = Path(path)
        match = classify_candidate(path.name, gloss, aliases)

        if match is None:
            continue

        eligible.append({
            "source": "Local dataset",
            "candidate": path,
            "match_type": match["match_type"],
            "match_rank": match["match_rank"],
            "verification_rank": 1,
            "source_rank": 0,
            "alias_priority": match["alias_priority"],
        })

    for record in drive_candidates or []:
        filename = record.get("filename", "")
        match = classify_candidate(filename, gloss, aliases)

        if match is None:
            continue

        eligible.append({
            "source": "Google Drive",
            "candidate": record,
            "match_type": match["match_type"],
            "match_rank": match["match_rank"],
            "verification_rank": _verification_rank(record),
            "source_rank": 1,
            "alias_priority": match["alias_priority"],
        })

    if not eligible:
        return None

    eligible.sort(
        key=lambda item: (
            item["match_rank"],
            item["verification_rank"],
            item["alias_priority"],
            item["source_rank"],
        )
    )

    selected = eligible[0]

    if selected["match_type"] == "exact":
        reason = "Exact filename match"
    else:
        reason = "Explicitly approved filename alias"

    if selected["source"] == "Google Drive":
        reason += "; selected from Google Drive catalogue"
    else:
        reason += "; selected from local catalogue"

    return {
        "source": selected["source"],
        "candidate": selected["candidate"],
        "match_type": selected["match_type"],
        "reason": reason,
    }