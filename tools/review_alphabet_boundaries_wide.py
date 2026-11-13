
import cv2
import math
from pathlib import Path
from PIL import Image, ImageDraw

VIDEO = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

OUTPUT = Path("output/alphabet_review/wide_boundaries")
OUTPUT.mkdir(parents=True, exist_ok=True)

BOUNDARIES = [
    4.50, 5.75, 8.25, 11.50, 14.00, 16.75,
    19.25, 21.25, 23.25, 26.00, 28.25, 30.75,
    32.50, 34.75, 37.50, 40.00, 42.50, 44.50,
    46.50, 48.75, 51.00, 53.25, 55.50, 58.00,
    59.50, 61.25, 63.00, 66.50, 68.00, 71.00,
    73.00, 75.50, 76.50,
]

WINDOW = 1.5
INTERVAL = 0.25

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
duration = frame_count / fps

thumb_w = 320
thumb_h = 180
label_h = 28
columns = 5

for index, boundary in enumerate(BOUNDARIES, start=1):
    timestamps = []
    current = -WINDOW

    while current <= WINDOW + 0.001:
        timestamps.append(round(boundary + current, 2))
        current += INTERVAL

    frames = []

    for timestamp in timestamps:
        if not 0 <= timestamp < duration:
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

    for frame_index, (timestamp, image) in enumerate(frames):
        x = (frame_index % columns) * thumb_w
        y = (frame_index // columns) * (thumb_h + label_h)

        sheet.paste(image, (x, y))

        label = f"{timestamp:.2f}s"
        if abs(timestamp - boundary) < 0.001:
            label += "  <-- BOUNDARY"

        draw.text(
            (x + 5, y + thumb_h + 5),
            label,
            fill="red" if abs(timestamp - boundary) < 0.001 else "black",
        )

    output_file = OUTPUT / f"wide_{index:02d}_{boundary:.2f}s.jpg"
    sheet.save(output_file, quality=90)

    print("Created:", output_file)

cap.release()

print("\nWide boundary review completed.")
print("Video duration:", round(duration, 2), "seconds")
print("Review sheets:", len(list(OUTPUT.glob("wide_*.jpg"))))
