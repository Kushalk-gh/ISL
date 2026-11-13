import cv2
from pathlib import Path
from PIL import Image, ImageDraw

SOURCE = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

# Each number is the approximate boundary to inspect.
BOUNDARIES = {
    "A_start": 35,
    "A_to_B": 132,
    "E1_to_E2": 425,
    "E2_to_E3": 509,
    "G_start": 640,
    "H_to_I1": 777,
    "I1_to_I2": 836,
    "J1_to_J2": 970,
    "Z1_to_Z2": 2192,
}

cap = cv2.VideoCapture(str(SOURCE))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open source video: {SOURCE}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
output_dir = Path("output/alphabet_review/manifest_boundary_details")
output_dir.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 320, 210
columns = 4

for name, boundary in BOUNDARIES.items():
    if name == "A_start":
        frame_numbers = list(range(30, 62, 2))
    else:
        frame_numbers = list(range(boundary - 12, boundary + 13, 2))

    frame_numbers = [
        n for n in frame_numbers if 0 <= n < total_frames
    ]

    rows = (len(frame_numbers) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for index, frame_no in enumerate(frame_numbers):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()

        if not ok:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image.thumbnail((cell_w, cell_h - 30))

        col = index % columns
        row = index // columns
        x = col * cell_w
        y = row * cell_h

        draw.text(
            (x + 5, y + 5),
            f"{name} | Frame {frame_no}",
            fill="black"
        )

        sheet.paste(image, (x, y + 28))

    output_path = output_dir / f"{name}.jpg"
    sheet.save(output_path, quality=95)
    print("Created:", output_path)

cap.release()
print("\nBoundary review sheets created. No clips extracted.")