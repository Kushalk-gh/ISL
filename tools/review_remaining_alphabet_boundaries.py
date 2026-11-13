import json
import cv2
from pathlib import Path
from PIL import Image, ImageDraw

manifest_path = Path("data/alphabet_extraction_manifest_draft.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

source = manifest["source_video"]
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open source video: {source}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Boundaries already reviewed in the one-frame audit.
reviewed = {129, 428, 505, 641, 775, 842, 968, 2192}

# All remaining clip-start boundaries.
boundaries = [
    clip["start_frame"]
    for clip in manifest["clips"][1:]
    if clip["start_frame"] not in reviewed
]

output = Path(
    "output/alphabet_review/remaining_boundary_audit"
)
output.mkdir(parents=True, exist_ok=True)

columns = 7
cell_w, cell_h = 220, 155
frames_per_boundary = 7
batch_size = 3

for batch_start in range(0, len(boundaries), batch_size):
    batch = boundaries[batch_start:batch_start + batch_size]

    sheet = Image.new(
        "RGB",
        (columns * cell_w, len(batch) * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for row, boundary in enumerate(batch):
        frame_numbers = range(
            max(0, boundary - 3),
            min(total_frames, boundary + 4)
        )

        for col, frame_no in enumerate(frame_numbers):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()

            if not ok:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            image.thumbnail((cell_w, cell_h - 24))

            x = col * cell_w
            y = row * cell_h

            draw.text(
                (x + 3, y + 3),
                f"Boundary {boundary} | F{frame_no}",
                fill="black"
            )

            sheet.paste(image, (x, y + 23))

    number = batch_start // batch_size + 1
    path = output / f"remaining_audit_{number:02d}.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()

print("\nRemaining boundaries:", len(boundaries))
print("No clips extracted. Database unchanged.")