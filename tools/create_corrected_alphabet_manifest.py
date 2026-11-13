import json
from pathlib import Path

source = Path("data/alphabet_extraction_manifest_draft.json")
destination = Path("data/alphabet_extraction_manifest_candidate.json")

data = json.loads(source.read_text(encoding="utf-8"))

# First frame of each subsequent alphabet/variant.
boundaries = [
    129, 189, 264, 342, 428, 506, 575, 641,
    704, 776, 842, 920, 968, 1035, 1131, 1195,
    1266, 1331, 1392, 1456, 1530, 1592, 1659,
    1730, 1784, 1840, 1901, 1980, 2038, 2123,
    2193
]

clips = data["clips"]

if len(clips) != 32:
    raise ValueError(f"Expected 32 clips, found {len(clips)}")

if len(boundaries) != len(clips) - 1:
    raise ValueError("Boundary count does not match clip count")

# Preserve the original beginning of A.
clips[0]["start_frame"] = 46

for i, boundary in enumerate(boundaries):
    clips[i]["end_frame_exclusive"] = boundary
    clips[i + 1]["start_frame"] = boundary

# Preserve the existing final endpoint.
clips[-1]["end_frame_exclusive"] = 2245

# Keep semantic verification pending.
for clip in clips:
    clip["status"] = "needs_review"
    clip["boundary_status"] = (
        "label_transition_aligned_pending_gesture_review"
    )

# Validate all frame ranges.
for clip in clips:
    start = clip["start_frame"]
    end = clip["end_frame_exclusive"]

    if start >= end:
        raise ValueError(f"Invalid range: {clip['filename']}")

# Validate continuity.
for i in range(len(clips) - 1):
    if clips[i]["end_frame_exclusive"] != clips[i + 1]["start_frame"]:
        raise ValueError("Gap or overlap detected")

data["extraction_status"] = "candidate_only"

destination.write_text(
    json.dumps(data, indent=2),
    encoding="utf-8"
)

print("Corrected candidate created:", destination)
print("Total clips:", len(clips))
print("First clip:", clips[0]["filename"],
      clips[0]["start_frame"], clips[0]["end_frame_exclusive"])
print("Last clip:", clips[-1]["filename"],
      clips[-1]["start_frame"], clips[-1]["end_frame_exclusive"])

print("\nUPDATED CLIP BOUNDARIES")
for clip in clips:
    print(
        f'{clip["filename"]:20} '
        f'{clip["start_frame"]:4} - '
        f'{clip["end_frame_exclusive"]:4}'
    )

print("\nAll ranges are contiguous.")
print("Original draft manifest unchanged.")
print("No videos extracted. Database unchanged.")