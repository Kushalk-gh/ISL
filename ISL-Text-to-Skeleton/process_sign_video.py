
import cv2
import json
import numpy as np
from pathlib import Path
from rtmlib import Wholebody

# --------------------------------------------------
# Configuration
# --------------------------------------------------

VIDEO_PATH = Path("dataset/videos/Accelerated.mp4")
OUTPUT_DIR = Path("output")
OUTPUT_VIDEO = OUTPUT_DIR / "Accelerated_rtmpose_only.mp4"
OUTPUT_JSON = OUTPUT_DIR / "Accelerated_keypoints.json"

INFERENCE_WIDTH = 960
PLAYBACK_SPEED = 0.8
KEYPOINT_THRESHOLD = 0.25
SMOOTHING_ALPHA = 0.65

# RTMW whole-body keypoint indices:
# 0-16: body
# 17-22: feet
# 23-90: face
# 91-111: left hand
# 112-132: right hand

# Body: shoulders, arms, torso, hips and legs.
BODY_CONNECTIONS = [
    (5, 6),                 # Shoulders
    (5, 7), (7, 9),         # Left shoulder-elbow-wrist
    (6, 8), (8, 10),        # Right shoulder-elbow-wrist
    (5, 11), (6, 12),       # Shoulders to hips
    (11, 12),               # Hip connection
    (11, 13), (13, 15),     # Left hip-knee-ankle
    (12, 14), (14, 16),     # Right hip-knee-ankle
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

BODY_COLOR = (255, 190, 60)
LEFT_HAND_COLOR = (80, 230, 120)
RIGHT_HAND_COLOR = (80, 150, 255)
HEAD_COLOR = (235, 235, 235)
NECK_COLOR = (220, 220, 220)


# --------------------------------------------------
# Drawing helpers
# --------------------------------------------------

def draw_line(canvas, p1, p2, color, thickness=4):
    p1 = tuple(np.round(p1).astype(int))
    p2 = tuple(np.round(p2).astype(int))

    cv2.line(
        canvas,
        p1,
        p2,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_joint(canvas, point, color, radius=4):
    x, y = np.round(point).astype(int)

    cv2.circle(
        canvas,
        (int(x), int(y)),
        radius,
        color,
        -1,
        cv2.LINE_AA,
    )


def draw_hand(canvas, points, confidence, color):
    # Track which joints are connected to another valid joint.
    connected = set()

    for a, b in HAND_CONNECTIONS:
        if (
            confidence[a] >= KEYPOINT_THRESHOLD
            and confidence[b] >= KEYPOINT_THRESHOLD
        ):
            draw_line(
                canvas,
                points[a],
                points[b],
                color,
                3,
            )
            connected.add(a)
            connected.add(b)

    # Draw only connected joints. This avoids isolated floating dots.
    for index in connected:
        draw_joint(
            canvas,
            points[index],
            color,
            radius=5 if index == 0 else 3,
        )


# --------------------------------------------------
# Skeleton renderer
# --------------------------------------------------

def draw_skeleton(canvas, keypoints, scores):
    if len(keypoints) == 0:
        return canvas

    points = keypoints[0]
    confidence = scores[0]

    # Draw complete body connections.
    # Do not apply a distance cutoff: it can hide valid limbs.
    for a, b in BODY_CONNECTIONS:
        if (
            confidence[a] >= KEYPOINT_THRESHOLD
            and confidence[b] >= KEYPOINT_THRESHOLD
        ):
            draw_line(
                canvas,
                points[a],
                points[b],
                BODY_COLOR,
                4,
            )

    # Draw body joints, excluding face landmarks.
    # Indices 5-16 include shoulders, arms, hips and legs.
    for index in range(5, 17):
        if confidence[index] >= KEYPOINT_THRESHOLD:
            draw_joint(
                canvas,
                points[index],
                BODY_COLOR,
                4,
            )

    # Create a clean head oval from face coordinates.
    # Facial landmarks are used only to calculate its size.
    # No eyes, nose, ears or face dots are drawn.
    face_points = points[23:91]
    face_scores = confidence[23:91]

    valid_face = face_points[
        face_scores >= KEYPOINT_THRESHOLD
    ]

    head_center = None
    head_rx = 0
    head_ry = 0

    if len(valid_face) >= 5:
        x_min, y_min = np.min(valid_face, axis=0)
        x_max, y_max = np.max(valid_face, axis=0)

        face_width = max(1.0, x_max - x_min)
        face_height = max(1.0, y_max - y_min)

        head_center = (
            int((x_min + x_max) / 2),
            int((y_min + y_max) / 2),
        )

        head_rx = max(12, int(face_width * 0.65))
        head_ry = max(16, int(face_height * 0.65))

        cv2.ellipse(
            canvas,
            head_center,
            (head_rx, head_ry),
            0,
            0,
            360,
            HEAD_COLOR,
            3,
            cv2.LINE_AA,
        )

    # Connect the head to the shoulder midpoint.
    if (
        head_center is not None
        and confidence[5] >= KEYPOINT_THRESHOLD
        and confidence[6] >= KEYPOINT_THRESHOLD
    ):
        shoulder_mid = (points[5] + points[6]) / 2

        neck_start = (
            head_center[0],
            head_center[1] + head_ry,
        )

        draw_line(
            canvas,
            neck_start,
            shoulder_mid,
            NECK_COLOR,
            4,
        )

    # Draw hands separately.
    # No wrist-to-hand bridge is added until correspondence
    # has been checked, preventing incorrect long connections.
    draw_hand(
        canvas,
        points[91:112],
        confidence[91:112],
        LEFT_HAND_COLOR,
    )

    draw_hand(
        canvas,
        points[112:133],
        confidence[112:133],
        RIGHT_HAND_COLOR,
    )

    return canvas


# --------------------------------------------------
# Video processing
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Input video not found: {VIDEO_PATH}"
        )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {VIDEO_PATH}"
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0:
        source_fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    original_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    original_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    output_height = round(
        original_height * INFERENCE_WIDTH / original_width
    )

    output_fps = source_fps * PLAYBACK_SPEED

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (INFERENCE_WIDTH, output_height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create output video."
        )

    print("Loading whole-body RTMPose model...")

    model = Wholebody(
        mode="lightweight",
        backend="onnxruntime",
        device="cpu",
    )

    records = []
    previous_points = None
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.resize(
                frame,
                (INFERENCE_WIDTH, output_height),
            )

            keypoints, scores = model(frame)
            raw_points = keypoints.copy()

            # Smooth coordinates to reduce frame-to-frame jitter.
            if previous_points is None:
                smooth_points = keypoints.copy()
            else:
                smooth_points = (
                    SMOOTHING_ALPHA * keypoints
                    + (1.0 - SMOOTHING_ALPHA)
                    * previous_points
                )

            previous_points = smooth_points.copy()

            # Skeleton-only output on a black background.
            canvas = np.zeros_like(frame)

            canvas = draw_skeleton(
                canvas,
                smooth_points,
                scores,
            )

            writer.write(canvas)

            records.append({
                "frame": frame_index,
                "source_timestamp_seconds": round(
                    frame_index / source_fps, 4
                ),
                "playback_timestamp_seconds": round(
                    frame_index / output_fps, 4
                ),
                "playback_speed": PLAYBACK_SPEED,
                "keypoints_raw": raw_points.tolist(),
                "keypoints_smoothed": smooth_points.tolist(),
                "scores": scores.tolist(),
            })

            frame_index += 1

            if frame_index % 25 == 0:
                print(
                    f"Processed {frame_index}/{total_frames} frames"
                )

    finally:
        cap.release()
        writer.release()

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(records, file)

    print("\nProcessing complete!")
    print(f"Frames processed: {frame_index}")
    print(f"Playback speed: {PLAYBACK_SPEED}x")
    print(f"Output video: {OUTPUT_VIDEO}")
    print(f"Keypoint data: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
