import json
import cv2
from pathlib import Path
from PIL import Image, ImageDraw

manifest_path = Path("data/alphabet_extraction_manifest_draft.json")

with manifest_path.open(encoding="utf-8") as f:
    manifest = json.load(f)

cap = cv2.VideoCapture(manifest["source_video"])
if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

fps = cap.get(cv2.CAP_PROP_FPS)

out = Path("output/alphabet_review/manifest_preview")
out.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 240, 165
columns = 3

for batch in range(0, len(manifest["clips"]), 4):
    clips = manifest["clips"][batch:batch + 4]

    sheet = Image.new(
        "RGB",
        (columns * cell_w, len(clips) * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for row, clip in enumerate(clips):
        start = clip["start_frame"]
        end = clip["end_frame_exclusive"]

        sample_frames = [
            start,
            (start + end - 1) // 2,
            end - 1
        ]

        for col, frame_no in enumerate(sample_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()

            if not ok:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame).resize((cell_w, 135))

            x = col * cell_w
            y = row * cell_h

            sheet.paste(image, (x, y + 30))

            draw.text(
                (x + 4, y + 5),
                f'{clip["filename"]} | F{frame_no}',
                fill="black"
            )

    path = out / f"manifest_preview_{batch // 4 + 1:02d}.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()
print("Preview completed. No video clips extracted.")