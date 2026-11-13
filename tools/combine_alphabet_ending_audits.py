from pathlib import Path
from PIL import Image

source_dir = Path("output/alphabet_review/gesture_ending_audit")
output_dir = Path("output/alphabet_review")

images = sorted(source_dir.glob("*.jpg"))

if not images:
    raise RuntimeError("No ending audit images found.")

pdf_pages = []

for path in images:
    image = Image.open(path).convert("RGB")
    pdf_pages.append(image)

output_path = output_dir / "alphabet_gesture_ending_audits.pdf"

pdf_pages[0].save(
    output_path,
    save_all=True,
    append_images=pdf_pages[1:],
    resolution=100
)

print("PDF created:", output_path)
print("Total audit pages:", len(pdf_pages))
print("No videos extracted.")
print("Database unchanged.")
