
import json
import cv2
from pathlib import Path

manifest_path = Path("data/alphabet_extraction_manifest_candidate.json")

with manifest_path.open(encoding="utf-8") as f:
    manifest = json.load(f)

source = Path(manifest["source_video"])

if not source.exists():
    raise FileNotFoundError(f"Source video missing: {source}")

cap = cv2.VideoCapture(str(source))

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

clips = manifest["clips"]
errors = []

if len(clips) != 32:
    errors.append(f"Expected 32 clips, found {len(clips)}")

for i, clip in enumerate(clips):
    start = clip["start_frame"]
    end = clip["end_frame_exclusive"]

    if start < 0 or end <= start or end > total_frames:
        errors.append(f"Invalid range: {clip['filename']}")

    if i > 0:
        previous = clips[i - 1]
        if previous["end_frame_exclusive"] != start:
            errors.append(f"Gap/overlap before {clip['filename']}")

    if clip.get("status") != "needs_review":
        errors.append(f"Unexpected review status: {clip['filename']}")

print("ALPHABET MANIFEST VALIDATION")
print("-" * 50)
print("Source frames:", total_frames)
print("Source FPS:", fps)
print("Total clips:", len(clips))
print("First clip:", clips[0]["filename"])
print("Last clip:", clips[-1]["filename"])

if errors:
    print("\nVALIDATION FAILED")
    for error in errors:
        print("-", error)
    raise SystemExit(1)

print("\nVALIDATION PASSED")
print("All 32 ranges are valid and contiguous.")
print("All clips remain needs_review.")
print("No videos extracted. Database unchanged.")
