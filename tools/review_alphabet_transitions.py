from pathlib import Path
import cv2
import math
from PIL import Image, ImageDraw, ImageFont

VIDEO = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

OUTPUT = Path("output/alphabet_review/transition_details")
OUTPUT.mkdir(parents=True, exist_ok=True)

BOUNDARIES = [
    4.50, 5.75, 8.25, 11.50, 14.00, 16.75,
    19.25, 21.25, 23.25, 26.00, 28.25, 30.75,
    32.50, 34.75, 37.50, 40.00, 42.50, 44.50,
    46.50, 48.75, 51.00, 53.25, 55.50, 58.00,
    59.50, 61.25, 63.00, 66.50, 68.00, 71.00,
    73.00, 75.50, 76.50
]

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

print(f"FPS: {fps:.5f}")
print(f"Duration: {duration:.2f}s")

thumb_w, thumb_h = 240, 135
columns = 4
group_size = 3

offsets = [round(x * 0.15, 2) for x in range(-5, 6)]

def extract_frame(timestamp):
    frame_number = round(timestamp * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()

    if not ok:
        return None

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame)
    image.thumbnail((thumb_w, thumb_h))
    return image

font = ImageFont.load_default()

for group_start in range(0, len(BOUNDARIES), group_size):
    group = BOUNDARIES[group_start:group_start + group_size]
    tiles = []

    for boundary in group:
        for offset in offsets:
            timestamp = boundary + offset

            if timestamp < 0 or timestamp >= duration:
                continue

            frame = extract_frame(timestamp)
            if frame is None:
                continue

            tile = Image.new("RGB", (thumb_w, thumb_h + 25), "white")
            tile.paste(frame, (0, 25))

            draw = ImageDraw.Draw(tile)
            label = f"{timestamp:.2f}s  (boundary {boundary:.2f}s)"
            draw.text((4, 5), label, fill="black", font=font)

            tiles.append(tile)

    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new(
        "RGB",
        (columns * thumb_w, rows * (thumb_h + 25)),
        "white"
    )

    for index, tile in enumerate(tiles):
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + 25)
        sheet.paste(tile, (x, y))

    group_number = group_start // group_size + 1
    destination = OUTPUT / f"transition_group_{group_number:02d}.jpg"
    sheet.save(destination, quality=92)

    print(f"Created: {destination}")

cap.release()
print(f"\nCompleted. Total boundaries: {len(BOUNDARIES)}")
print(f"Review folder: {OUTPUT}")
