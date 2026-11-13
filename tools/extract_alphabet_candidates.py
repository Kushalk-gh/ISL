
import csv
import json
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REVIEW_DIR = ROOT / "output" / "alphabet_segmentation_review"
MANIFEST = REVIEW_DIR / "alphabet_anchor_manifest.json"

OUTPUT_DIR = REVIEW_DIR / "candidate_clips"
REPORT = REVIEW_DIR / "candidate_extraction_report.csv"

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    data = json.loads(MANIFEST.read_text())
    anchors = data["anchors"]

    if len(anchors) != 32:
        raise ValueError(f"Expected 32 anchors, found {len(anchors)}")

    source = Path(data["source"])

    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {source}")

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        raise RuntimeError("Could not open original video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Determine provisional boundaries halfway between
    # adjacent stable gesture anchors.
    boundaries = []

    for i in range(len(anchors) - 1):
        current_end = anchors[i]["anchor_end_frame_exclusive"]
        next_start = anchors[i + 1]["anchor_start_frame"]

        boundary = (current_end + next_start) // 2
        boundaries.append(boundary)

    # Include a small amount of context around first and last holds.
    first_start = max(
        0, anchors[0]["anchor_start_frame"] - round(0.20 * fps)
    )
    last_end = min(
        total_frames,
        anchors[-1]["anchor_end_frame_exclusive"] + round(0.20 * fps)
    )

    rows = []

    for i, anchor in enumerate(anchors):
        start = first_start if i == 0 else boundaries[i - 1]
        end = last_end if i == len(anchors) - 1 else boundaries[i]

        if start >= end:
            raise ValueError(f"Invalid boundaries for {anchor['name']}")

        name = anchor["name"]
        output = OUTPUT_DIR / f"{name}.mp4"

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(f"Cannot create {output}")

        written = 0

        for frame_no in range(start, end):
            ok, frame = cap.read()

            if not ok:
                break

            writer.write(frame)
            written += 1

        writer.release()

        if written != end - start:
            raise RuntimeError(
                f"{name}: expected {end-start} frames, wrote {written}"
            )

        rows.append({
            "clip": name,
            "start_frame": start,
            "end_frame_exclusive": end,
            "start_time": round(start / fps, 3),
            "end_time": round(end / fps, 3),
            "duration_seconds": round(written / fps, 3),
            "frames": written,
            "file": str(output.relative_to(ROOT)),
            "status": "provisional_needs_gesture_review"
        })

        print(
            f"{name:15} "
            f"{start/fps:7.3f}s - {end/fps:7.3f}s "
            f"| {written} frames"
        )

    cap.release()

    with REPORT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nExtraction completed.")
    print(f"Clips generated: {len(rows)}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Report: {REPORT}")
    print("NOTE: All boundaries are provisional, not gesture-verified.")

if __name__ == "__main__":
    main()
