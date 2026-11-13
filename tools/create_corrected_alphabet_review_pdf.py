import json
import cv2
from pathlib import Path
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
import tempfile

manifest_path = Path(
    "data/alphabet_extraction_manifest_candidate.json"
)

with manifest_path.open(encoding="utf-8") as f:
    manifest = json.load(f)

source = manifest["source_video"]
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

output_dir = Path("output/alphabet_review/corrected_candidate")
output_dir.mkdir(parents=True, exist_ok=True)

pdf_path = output_dir / "corrected_alphabet_gesture_review.pdf"

page_w, page_h = A4
margin = 25
columns = 4
rows = 3
cell_w = (page_w - 2 * margin) / columns
cell_h = (page_h - 2 * margin - 35) / rows

with tempfile.TemporaryDirectory() as temp:
    pdf = canvas.Canvas(str(pdf_path), pagesize=A4)

    for clip in manifest["clips"]:
        start = clip["start_frame"]
        end = clip["end_frame_exclusive"]

        # 12 evenly spaced frames, including both endpoints.
        samples = sorted(set(
            round(start + i * (end - 1 - start) / 11)
            for i in range(12)
        ))

        sheet = Image.new(
            "RGB",
            (int(cell_w * columns), int(cell_h * rows)),
            "white"
        )
        draw = ImageDraw.Draw(sheet)

        for index, frame_no in enumerate(samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()

            if not ok:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)

            image.thumbnail((int(cell_w - 8), int(cell_h - 25)))

            col = index % columns
            row = index // columns

            x = int(col * cell_w)
            y = int(row * cell_h)

            draw.text(
                (x + 4, y + 3),
                f"Frame {frame_no}",
                fill="black"
            )

            sheet.paste(image, (x + 4, y + 20))

        image_path = Path(temp) / f"{clip['filename']}.jpg"
        sheet.save(image_path, quality=90)

        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(
            margin,
            page_h - margin,
            f"{clip['filename']} | Frames {start}-{end - 1}"
        )

        pdf.drawImage(
            ImageReader(str(image_path)),
            margin,
            margin,
            width=page_w - 2 * margin,
            height=page_h - 2 * margin - 35,
            preserveAspectRatio=True,
            anchor="c"
        )

        pdf.showPage()

    pdf.save()

cap.release()

print("PDF created:", pdf_path)
print("Pages:", len(manifest["clips"]))
print("12 sampled frames per clip.")
print("No videos extracted. Database unchanged.")