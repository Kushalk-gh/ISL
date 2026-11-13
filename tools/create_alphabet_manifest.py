import json
from pathlib import Path

starts = [
    ("A", 35, 1), ("B", 133, 1), ("C", 189, 1),
    ("D", 264, 1), ("E", 344, 1), ("E", 425, 2),
    ("E", 510, 3), ("F", 580, 1), ("G", 640, 1),
    ("H", 705, 1), ("I", 778, 1), ("I", 836, 2),
    ("J", 920, 1), ("J", 971, 2), ("J", 1036, 3),
    ("K", 1131, 1), ("L", 1197, 1), ("M", 1274, 1),
    ("N", 1334, 1), ("O", 1393, 1), ("P", 1456, 1),
    ("Q", 1532, 1), ("R", 1604, 1), ("S", 1652, 1),
    ("T", 1730, 1), ("U", 1786, 1), ("V", 1840, 1),
    ("W", 1906, 1), ("X", 1981, 1), ("Y", 2031, 1),
    ("Z", 2130, 1), ("Z", 2193, 2),
]

# Provisional ending frame for the final Z(2) clip.
final_end_frame = 2245

clips = []

for index, (letter, start, variant) in enumerate(starts):
    end = (
        starts[index + 1][1]
        if index + 1 < len(starts)
        else final_end_frame
    )

    filename = (
        f"{letter}.mp4"
        if variant == 1
        else f"{letter}_variant_{variant}.mp4"
    )

    clips.append({
        "gloss": letter,
        "variant": variant,
        "filename": filename,
        "start_frame": start,
        "end_frame_exclusive": end,
        "is_primary": variant == 1,
        "status": "needs_review",
        "boundary_status": "provisional"
    })

manifest = {
    "source_video": (
        "dataset/Alphabets A to Z in one video/"
        "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
    ),
    "fps": 29.97002997,
    "total_clips": len(clips),
    "opening_z2_included": False,
    "extraction_status": "draft_only",
    "clips": clips
}

output = Path("data/alphabet_extraction_manifest_draft.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print(f"Created: {output}")
print(f"Total clips: {len(clips)}")
print("Status: DRAFT ONLY — no videos extracted.")