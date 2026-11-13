
import json
import shutil
from pathlib import Path

manifest_path = Path("data/alphabet_extraction_manifest_candidate.json")
backup_path = Path("data/alphabet_extraction_manifest_candidate_before_pdf_corrections.json")

with manifest_path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

# Preserve the current candidate before making changes.
shutil.copy2(manifest_path, backup_path)

clips = {clip["filename"]: clip for clip in manifest["clips"]}

# End-exclusive boundaries, based on the PDF review.
corrections = {
    "G.mp4": 703,
    "H.mp4": 775,
    "N.mp4": 1391,
    "T.mp4": 1783,
    "U.mp4": 1839,
    "Z.mp4": 2192,
}

# Update both sides of every transition.
pairs = [
    ("G.mp4", "H.mp4", 703),
    ("H.mp4", "I.mp4", 775),
    ("N.mp4", "O.mp4", 1391),
    ("T.mp4", "U.mp4", 1783),
    ("U.mp4", "V.mp4", 1839),
    ("Z.mp4", "Z_variant_2.mp4", 2192),
]

for previous, following, boundary in pairs:
    clips[previous]["end_frame_exclusive"] = boundary
    clips[following]["start_frame"] = boundary

# Verify all clip boundaries remain contiguous.
ordered = manifest["clips"]

for previous, following in zip(ordered, ordered[1:]):
    if previous["end_frame_exclusive"] != following["start_frame"]:
        raise ValueError(
            f"Gap/overlap between {previous['filename']} "
            f"and {following['filename']}"
        )

with manifest_path.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

print("Corrected candidate manifest saved.")
print("Backup:", backup_path)
print("\nUpdated boundaries:")

for previous, following, boundary in pairs:
    print(f"{previous} -> {following}: {boundary}")

print("\nAll clip boundaries are contiguous.")
print("Original draft manifest unchanged.")
print("No videos extracted. Database unchanged.")
