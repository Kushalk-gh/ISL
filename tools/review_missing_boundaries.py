import cv2
from PIL import Image, ImageDraw
from pathlib import Path
import math

video = (
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)

out = Path("output/alphabet_review/missing_boundary_audit")
out.mkdir(parents=True, exist_ok=True)

checks = [("A-B", 125), ("B-C", 195)]

for name, center in checks:
    frames = list(range(center - 12, center + 13))
    cell_w, cell_h = 320, 220
    cols = 5
    rows = math.ceil(len(frames) / cols)

    sheet = Image.new(
        "RGB",
        (cols * cell_w, rows * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, frame_no in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()

        if not ok:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image.thumbnail((cell_w - 10, cell_h - 40))

        x = (i % cols) * cell_w
        y = (i // cols) * cell_h

        sheet.paste(image, (x, y + 35))
        draw.text(
            (x + 5, y + 5),
            f"{name} | Frame {frame_no} | {frame_no/fps:.3f}s",
            fill="black"
        )

    path = out / f"{name}_audit_readable.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()