
import json
import cv2
from pathlib import Path

folder = Path("output/alphabet_extracted_candidate")
report_path = folder / "extraction_report.json"

report = json.loads(report_path.read_text(encoding="utf-8"))

passed = []
failed = []

print("EXTRACTED ALPHABET VIDEO QUALITY CHECK")
print("=" * 65)

for item in report["clips"]:
    path = folder / item["filename"]
    issues = []

    if not path.exists():
        failed.append((item["filename"], ["File missing"]))
        continue

    if path.stat().st_size == 0:
        failed.append((item["filename"], ["Empty file"]))
        continue

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        failed.append((item["filename"], ["Cannot open video"]))
        continue

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    first_ok, first_frame = cap.read()

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames - 1))
    last_ok, last_frame = cap.read()

    cap.release()

    if frames != item["expected_frames"]:
        issues.append(
            f"Frame count {frames}, expected {item['expected_frames']}"
        )

    if abs(fps - report["fps"]) > 0.1:
        issues.append(f"Unexpected FPS: {fps:.3f}")

    if (width, height) != tuple(report["resolution"]):
        issues.append(f"Unexpected resolution: {width}x{height}")

    if not first_ok or first_frame is None:
        issues.append("First frame unreadable")

    if not last_ok or last_frame is None:
        issues.append("Last frame unreadable")

    if issues:
        failed.append((item["filename"], issues))
        print("FAIL:", item["filename"], "|", "; ".join(issues))
    else:
        passed.append(item["filename"])
        print(
            f"PASS: {item['filename']:<22} "
            f"{frames:>3} frames | {fps:.2f} FPS | "
            f"{width}x{height}"
        )

print("\n" + "=" * 65)
print("QUALITY VALIDATION SUMMARY")
print("Passed:", len(passed))
print("Failed:", len(failed))

if failed:
    print("\nFILES REQUIRING ATTENTION:")
    for filename, issues in failed:
        print(filename, ":", ", ".join(issues))
    raise SystemExit(1)

if len(passed) != 32:
    raise SystemExit("Expected 32 successfully validated clips.")

print("\nALL 32 VIDEOS PASSED BASIC TECHNICAL VALIDATION.")
print("Database unchanged.")
