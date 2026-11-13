import json
from pathlib import Path

manifest_path = Path("data/alphabet_extraction_manifest_draft.json")
data = json.loads(manifest_path.read_text(encoding="utf-8"))

print("ALPHABET CLIP BOUNDARY REPORT")
print("=" * 90)

for i, clip in enumerate(data["clips"]):
    start = clip["start_frame"]
    end = clip["end_frame_exclusive"]

    previous_end = (
        data["clips"][i - 1]["end_frame_exclusive"]
        if i > 0 else None
    )

    next_start = (
        data["clips"][i + 1]["start_frame"]
        if i < len(data["clips"]) - 1 else None
    )

    print(
        f'{clip["filename"]:20} '
        f'Start={start:4} '
        f'End={end:4} '
        f'Duration={end-start:3} '
        f'PreviousEnd={str(previous_end):>4} '
        f'NextStart={str(next_start):>4}'
    )

print("\nReport only. No manifest changes.")
print("No videos extracted. Database unchanged.")