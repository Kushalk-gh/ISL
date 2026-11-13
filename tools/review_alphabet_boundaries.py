
import cv2
import re
import math
from pathlib import Path
from PIL import Image, ImageDraw

VIDEO = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

OUTPUT = Path("output/alphabet_review/boundaries")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Preliminary transition times from the contact sheets.
BOUNDARIES = [
    4.50, 5.75, 8.25, 11.50, 14.00, 16.75,
    19.25, 21.25, 23.25, 26.00, 28.25, 30.75,
    32.50, 34.75, 37.50, 40.00, 42.50, 44.50,
    46.50, 48.75, 51.00, 53.25, 55.50, 58.00,
    59.50, 61.25, 63.00, 66.50, 68.00, 71.00,
    73.00, 75.50, 76.50,
]

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

thumb_w = 320
thumb_h = 180
label_h = 28
columns = 5

for boundary_index, boundary in enumerate(BOUNDARIES, start=1):
    timestamps = [
        round(boundary + offset / 10, 2)
        for offset in range(-5, 6)
    ]

    frames = []

    for timestamp in timestamps:
        if timestamp < 0 or timestamp >= duration:
            continue

        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = cap.read()

        if not ok:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image.thumbnail((thumb_w, thumb_h))
        frames.append((timestamp, image))

    rows = math.ceil(len(frames) / columns)

    sheet = Image.new(
        "RGB",
        (columns * thumb_w, rows * (thumb_h + label_h)),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, (timestamp, image) in enumerate(frames):
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + label_h)

        sheet.paste(image, (x, y))
        draw.text(
            (x + 5, y + thumb_h + 5),
            f"{timestamp:.2f} sec",
            fill="black",
        )

    output_file = OUTPUT / f"boundary_{boundary_index:02d}_{boundary:.2f}s.jpg"
    sheet.save(output_file, quality=90)

    print("Created:", output_file)

cap.release()

print("\nBoundary review completed.")
print("Video duration:", round(duration, 2), "seconds")
print("Review images:", len(list(OUTPUT.glob("*.jpg"))))
