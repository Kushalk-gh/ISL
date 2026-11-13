
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from rtmlib import Wholebody


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = (
    PROJECT / "dataset" / "Alphabets A to Z in one video"
    / "Alphabets A to Z , all in one video (Indian Sign Language).mp4"
)
OUTPUT = PROJECT / "output" / "alphabet_segmentation_review"


def create_model():
    return Wholebody(
        mode="lightweight",
        backend="onnxruntime",
        device="cpu"
    )


def extract_features(video_path, sample_every):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    model = create_model()

    records = []
    frame_no = 0
    previous_wrists = None

    print(f"Video: {video_path}")
    print(f"FPS: {fps:.3f} | Frames: {total}")
    print("Extracting RTMPose features...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_no % sample_every == 0:
            keypoints, scores = model(frame)
            kp = np.asarray(keypoints)
            sc = np.asarray(scores)

            if kp.ndim == 3:
                kp = kp[0]
            if sc.ndim == 2:
                sc = sc[0]

            # RTMW Wholebody: left hand 91-111,
            # right hand 112-132, body wrists 9 and 10.
            wrists = kp[[9, 10], :2].astype(float)
            wrist_scores = sc[[9, 10]]

            hands = kp[91:133, :2].astype(float)
            hand_scores = sc[91:133]

            valid_wrists = wrist_scores > 0.30
            valid_hands = hand_scores > 0.30

            movement = 0.0
            if previous_wrists is not None:
                valid = valid_wrists
                if np.any(valid):
                    movement = float(
                        np.mean(
                            np.linalg.norm(
                                wrists[valid] -
                                previous_wrists[valid], axis=1
                            )
                        )
                    )

            previous_wrists = wrists.copy()

            hand_center = (
                np.mean(hands[valid_hands], axis=0).tolist()
                if np.any(valid_hands) else [None, None]
            )

            records.append({
                "frame": frame_no,
                "time": frame_no / fps,
                "wrist_movement_px": movement,
                "valid_hand_points": int(np.sum(valid_hands)),
                "left_wrist_confidence": float(wrist_scores[0]),
                "right_wrist_confidence": float(wrist_scores[1]),
                "hand_center_x": hand_center[0],
                "hand_center_y": hand_center[1]
            })

            if len(records) % 50 == 0:
                print(f"Processed {frame_no}/{total} frames")

        frame_no += 1

    cap.release()
    return records, fps, total


def detect_candidates(records, fps, sample_every):
    if len(records) < 3:
        return []

    movement = np.array([
        r["wrist_movement_px"] for r in records
    ], dtype=float)

    # Smooth movement signal.
    smooth = np.convolve(
        movement,
        np.ones(5) / 5,
        mode="same"
    )

    # Candidate low-motion regions; not assumed to be
    # true sign boundaries.
    threshold = max(1.5, float(np.percentile(smooth, 30)))
    quiet = smooth <= threshold

    candidates = []
    start = None

    for i, value in enumerate(quiet):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= max(2, int(0.25 * fps / sample_every)):
                mid = (start + i - 1) // 2
                candidates.append({
                    "frame": records[mid]["frame"],
                    "time": records[mid]["time"],
                    "quiet_start": records[start]["time"],
                    "quiet_end": records[i - 1]["time"],
                    "movement_threshold": threshold
                })
            start = None

    return candidates


def save_review_video(video_path, records, output_dir):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    csv_path = output_dir / "pose_features.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    cap.release()
    print(f"Saved pose features: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="RTMPose-based ISL alphabet boundary analysis"
    )
    parser.add_argument(
        "--video", type=Path, default=DEFAULT_VIDEO
    )
    parser.add_argument(
        "--sample-every", type=int, default=1,
        help="Run pose estimation every N frames (default: every frame)"
    )
    args = parser.parse_args()

    if args.sample_every < 1:
        parser.error("--sample-every must be at least 1")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    records, fps, total = extract_features(
        args.video, args.sample_every
    )

    candidates = detect_candidates(
        records, fps, args.sample_every
    )

    save_review_video(args.video, records, OUTPUT)

    report = {
        "source": str(args.video),
        "fps": fps,
        "total_frames": total,
        "processed_frames": len(records),
        "sampling_interval": args.sample_every,
        "candidate_boundaries": candidates,
        "warning": (
            "Low-motion points are suggestions, not verified "
            "ISL sign boundaries. Review handshapes and gestures."
        )
    }

    report_path = OUTPUT / "boundary_candidates.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\nAnalysis complete.")
    print(f"Candidate boundaries: {len(candidates)}")
    print(f"Output folder: {OUTPUT}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()