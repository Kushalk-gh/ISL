import cv2
from pathlib import Path
from PIL import Image, ImageDraw

SOURCE = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

# Narrow regions requiring closer inspection.
REGIONS = {
    "F_start": (570, 585),
    "M_start": (1260, 1280),
    "N_start": (1320, 1345),
    "O_start": (1380, 1400),
    "R_start": (1590, 1610),
    "S_start": (1640, 1665),
    "T_start": (1718, 1738),
    "U_start": (1775, 1795),
    "W_start": (1895, 1915),
    "X_start": (1970, 1990),
    "Y_start": (2020, 2040),
    "Z_start": (2118, 2140),
}

cap = cv2.VideoCapture(str(SOURCE))
if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

output = Path(
    "output/alphabet_review/uncertain_boundary_audit"
)
output.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 230, 165
columns = 5

for name, (start, end) in REGIONS.items():
    frames = list(range(start, end + 1))
    rows = (len(frames) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows * cell_h),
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
        image.thumbnail((cell_w, cell_h - 24))

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        draw.text(
            (x + 3, y + 3),
            f"{name} | F{frame_no}",
            fill="black"
        )
        sheet.paste(image, (x, y + 23))

    path = output / f"{name}.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()
print("\nNo clips extracted. Database unchanged.")