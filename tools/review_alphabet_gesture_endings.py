import cv2
from pathlib import Path
from PIL import Image, ImageDraw

SOURCE = Path(
    "dataset/Alphabets A to Z in one video/"
    "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)

# Confirmed label-change frames from our visual audits.
BOUNDARIES = {
    "A_to_B": 129,
    "B_to_C": 189,
    "C_to_D": 264,
    "D_to_E1": 342,
    "E1_to_E2": 428,
    "E2_to_E3": 506,
    "E3_to_F": 575,
    "F_to_G": 641,
    "G_to_H": 704,
    "H_to_I1": 776,
    "I1_to_I2": 842,
    "J1_to_J2": 968,
    "J2_to_J3": 1035,
    "J3_to_K": 1131,
    "K_to_L": 1195,
    "L_to_M": 1266,
    "M_to_N": 1331,
    "N_to_O": 1393,
    "O_to_P": 1456,
    "P_to_Q": 1530,
    "Q_to_R": 1592,
    "R_to_S": 1659,
    "S_to_T": 1730,
    "T_to_U": 1784,
    "U_to_V": 1840,
    "V_to_W": 1901,
    "W_to_X": 1980,
    "X_to_Y": 2038,
    "Y_to_Z1": 2123,
    "Z1_to_Z2": 2193,
}

cap = cv2.VideoCapture(str(SOURCE))
if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

output = Path("output/alphabet_review/gesture_ending_audit")
output.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 220, 150
columns = 5

for name, boundary in BOUNDARIES.items():
    # Inspect 30 frames before and 5 frames after the label change.
    frames = list(range(max(0, boundary - 30), boundary + 6))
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
        image.thumbnail((cell_w, cell_h - 22))

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        label = "NEW LABEL" if frame_no == boundary else ""
        draw.text(
            (x + 3, y + 3),
            f"{name} | F{frame_no} {label}",
            fill="red" if label else "black"
        )
        sheet.paste(image, (x, y + 22))

    path = output / f"{name}.jpg"
    sheet.save(path, quality=95)
    print("Created:", path)

cap.release()
print("\nReview images created. No clips extracted. Database unchanged.")