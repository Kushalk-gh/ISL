
import json
import cv2
from pathlib import Path

MANIFEST = Path("data/alphabet_extraction_manifest_candidate.json")
OUTPUT_DIR = Path("output/alphabet_extracted_candidate")

if not MANIFEST.exists():
    raise FileNotFoundError(MANIFEST)

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
source = Path(manifest["source_video"])

if not source.exists():
    raise FileNotFoundError(source)

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise RuntimeError(
        f"Output directory is not empty: {OUTPUT_DIR}\n"
        "Do not overwrite existing extracted files."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(source))

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

clips = manifest["clips"]

for clip in clips:
    start = clip["start_frame"]
    end = clip["end_frame_exclusive"]

    if start < 0 or end <= start or end > total_frames:
        raise ValueError(f"Invalid range: {clip['filename']}")

if len(clips) != 32:
    raise ValueError(f"Expected 32 clips, got {len(clips)}")

results = []
writer = None
current_clip = None
written_frames = 0
clip_index = 0
frame_number = 0

try:
    while clip_index < len(clips):
        clip = clips[clip_index]
        start = clip["start_frame"]
        end = clip["end_frame_exclusive"]

        if frame_number == start:
            output_path = OUTPUT_DIR / clip["filename"]

            if output_path.exists():
                raise FileExistsError(output_path)

            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    f"Cannot create video: {output_path}"
                )

            current_clip = clip
            written_frames = 0

        if start <= frame_number < end:
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError(
                    f"Could not read source frame {frame_number}"
                )

            writer.write(frame)
            written_frames += 1

            if frame_number == end - 1:
                writer.release()
                writer = None

                expected = end - start

                results.append({
                    "filename": clip["filename"],
                    "gloss": clip["gloss"],
                    "variant": clip["variant"],
                    "is_primary": clip["is_primary"],
                    "expected_frames": expected,
                    "written_frames": written_frames,
                    "status": "extracted" if written_frames == expected
                              else "frame_count_mismatch"
                })

                print(
                    f"{clip['filename']}: "
                    f"{written_frames}/{expected} frames"
                )

                clip_index += 1
                current_clip = None

        else:
            ok = cap.grab()

            if not ok:
                raise RuntimeError(
                    f"Could not advance to frame {frame_number}"
                )

        frame_number += 1

finally:
    if writer is not None:
        writer.release()

    cap.release()

report = {
    "source_video": str(source),
    "fps": fps,
    "resolution": [width, height],
    "total_source_frames": total_frames,
    "total_clips": len(results),
    "clips": results
}

report_path = OUTPUT_DIR / "extraction_report.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

failed = [
    item for item in results
    if item["status"] != "extracted"
]

print("\nEXTRACTION SUMMARY")
print("-" * 50)
print("Extracted:", len(results))
print("Failed:", len(failed))
print("Output:", OUTPUT_DIR)
print("Report:", report_path)

if failed:
    raise RuntimeError("Some clips have incorrect frame counts.")

if len(results) != 32:
    raise RuntimeError("Extraction did not produce all 32 clips.")

print("\nALL 32 CLIPS EXTRACTED SUCCESSFULLY.")
print("Original source video untouched.")
print("Database unchanged.")
