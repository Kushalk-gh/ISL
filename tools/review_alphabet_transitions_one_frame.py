import cv2
from pathlib import Path
from PIL import Image, ImageDraw

SOURCE = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

BOUNDARIES = {
    "A_start": (42, 56),
    "A_to_B": (126, 134),
    "E1_to_E2": (423, 433),
    "E2_to_E3": (499, 509),
    "F_to_G": (636, 646),
    "H_to_I1": (769, 779),
    "I1_to_I2": (836, 846),
    "J1_to_J2": (962, 972),
    "Z1_to_Z2": (2186, 2196),
}

cap = cv2.VideoCapture(str(SOURCE))
if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

out = Path("output/alphabet_review/one_frame_transition_check")
out.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 256, 175
columns = 5

for name, (first, last) in BOUNDARIES.items():
    frames = list(range(first, last + 1))
    rows = (len(frames) + columns - 1) // columns

    sheet = Image.new(
        "RGB", (columns * cell_w, rows * cell_h), "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, frame_no in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image.thumbnail((cell_w, cell_h - 25))

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        draw.text(
            (x + 4, y + 4),
            f"{name} | F{frame_no}",
            fill="black"
        )
        sheet.paste(image, (x, y + 24))

    path = out / f"{name}.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()
print("One-frame review completed. No clips extracted.")