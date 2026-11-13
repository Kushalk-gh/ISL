
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "output/alphabet_segmentation_review/boundary_candidates.json"
OUTPUT = ROOT / "output/alphabet_segmentation_review/alphabet_anchor_manifest.json"

# Chronological gesture-anchor order, based on visual review.
names = (
    list("ABCDE") +
    ["E_variant_2", "E_variant_3"] +
    list("FGHI") +
    ["I_variant_2"] +
    ["J", "J_variant_2", "J_variant_3"] +
    list("KLMNOPQRSTUVWXYZ") +
    ["Z_variant_2"]
)

# 1-based candidate numbers selected for the 32 stable gesture holds.
selected = (
    list(range(2, 19)) +
    list(range(20, 29)) +
    [30, 31, 33, 35, 36, 37]
)

data = json.loads(SOURCE.read_text())
fps = data["fps"]
candidates = data["candidate_boundaries"]

assert len(names) == 32
assert len(selected) == 32

anchors = []

for name, number in zip(names, selected):
    item = candidates[number - 1]

    start_frame = round(item["quiet_start"] * fps)
    end_frame = round(item["quiet_end"] * fps)

    anchors.append({
        "name": name,
        "candidate_number": number,
        "anchor_start_frame": start_frame,
        "anchor_end_frame_exclusive": end_frame,
        "anchor_start_time": round(item["quiet_start"], 3),
        "anchor_end_time": round(item["quiet_end"], 3),
        "status": "gesture_anchor_pending_boundary_review"
    })

manifest = {
    "source": data["source"],
    "fps": fps,
    "total_frames": data["total_frames"],
    "anchor_count": len(anchors),
    "boundary_status": "provisional",
    "warning": (
        "These are stable gesture anchors, not complete clip boundaries. "
        "Expand each anchor to include gesture formation and release "
        "after frame-level review."
    ),
    "anchors": anchors
}

OUTPUT.write_text(json.dumps(manifest, indent=2))

print(f"Created: {OUTPUT}")
print(f"Total gesture anchors: {len(anchors)}")
for item in anchors:
    print(
        f'{item["name"]:15} '
        f'{item["anchor_start_time"]:7.3f}s - '
        f'{item["anchor_end_time"]:7.3f}s'
    )
