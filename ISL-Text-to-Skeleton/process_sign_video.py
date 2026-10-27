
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
OUTPUT_HEIGHT = 540
TARGET_SHOULDER_WIDTH = 105.0
ANCHOR_Y = 215.0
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




def stabilize_pose(keypoints, scores):
    """Normalize pose without magnifying or deforming the source arm/hand geometry."""
    points = np.asarray(keypoints, dtype=np.float32).copy()
    confidence = np.asarray(scores, dtype=np.float32).copy()
    if points.ndim != 3 or points.shape[0] == 0 or points.shape[1] < 133:
        return points, confidence

    p = points[0]
    s = confidence[0]
    if s[5] < KEYPOINT_THRESHOLD or s[6] < KEYPOINT_THRESHOLD:
        return points, confidence

    shoulder_vec = p[6] - p[5]
    shoulder_width = float(np.linalg.norm(shoulder_vec))
    if not np.isfinite(shoulder_width) or shoulder_width < 10:
        return points, confidence

    angle = float(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
    c, sn = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[c, -sn], [sn, c]], dtype=np.float32)
    midpoint = (p[5] + p[6]) / 2.0

    # Never enlarge a source pose. Uniform scaling keeps the hand and arm shape.
    scale = min(TARGET_SHOULDER_WIDTH / shoulder_width, 1.0)
    p = ((p - midpoint) @ rotation.T) * scale
    p[:, 0] += INFERENCE_WIDTH / 2.0
    p[:, 1] += ANCHOR_Y + 10.0

    # Align each entire arm/hand chain to the fixed shoulder with translation only.
    # Translation preserves joint angles and distances; no per-arm scaling/mirroring.
    left_anchor = np.array([INFERENCE_WIDTH / 2.0 - 52.5, 225.0], dtype=np.float32)
    right_anchor = np.array([INFERENCE_WIDTH / 2.0 + 52.5, 225.0], dtype=np.float32)
    p[[7, 9] + list(range(91, 112))] += left_anchor - p[5]
    p[[8, 10] + list(range(112, 133))] += right_anchor - p[6]
    p[5], p[6] = left_anchor, right_anchor

    finite = np.isfinite(p).all(axis=1)
    outside = (
        (p[:, 0] < 0) | (p[:, 0] >= INFERENCE_WIDTH) |
        (p[:, 1] < 0) | (p[:, 1] >= OUTPUT_HEIGHT)
    )
    s[~finite | outside] = 0.0
    p[~finite] = np.array([INFERENCE_WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)
    points[0], confidence[0] = p, s
    return points, confidence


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

    palm_span = 0.0
    if confidence[5] >= KEYPOINT_THRESHOLD and confidence[17] >= KEYPOINT_THRESHOLD:
        palm_span = float(np.linalg.norm(points[5] - points[17]))
    finger_limit = float(np.clip(palm_span * 1.55, 22.0, 42.0))
    palm_limit = float(np.clip(palm_span * 2.0, 34.0, 52.0))

    for a, b in HAND_CONNECTIONS:
        if confidence[a] < KEYPOINT_THRESHOLD or confidence[b] < KEYPOINT_THRESHOLD:
            continue
        length = float(np.linalg.norm(points[a] - points[b]))
        max_length = palm_limit if a == 0 else finger_limit
        if not np.isfinite(length) or length < 1.0 or length > max_length:
            continue
        p1, p2 = points[a], points[b]
        if not all(-5 <= p[0] < INFERENCE_WIDTH + 5 and -5 <= p[1] < OUTPUT_HEIGHT + 5 for p in (p1, p2)):
            continue
        draw_line(canvas, p1, p2, color, 2)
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

    points = keypoints[0].copy()
    confidence = scores[0].copy()

    # Fixed shoulders and hip line. Arms were transformed around the shoulder
    # midpoint before these anchors are applied, so arm roots stay aligned.
    points[5] = [INFERENCE_WIDTH / 2.0 - 52.5, 225.0]
    points[6] = [INFERENCE_WIDTH / 2.0 + 52.5, 225.0]
    points[11] = [INFERENCE_WIDTH / 2.0 - 36.0, 350.0]
    points[12] = [INFERENCE_WIDTH / 2.0 + 36.0, 350.0]

    # Draw complete upper-body connections.
    # Do not apply a distance cutoff: it can hide valid limbs.
    for a, b in BODY_CONNECTIONS:
        if (
            confidence[a] >= KEYPOINT_THRESHOLD
            and confidence[b] >= KEYPOINT_THRESHOLD
            and float(np.linalg.norm(points[a] - points[b])) <= 175.0
        ):
            draw_line(
                canvas,
                points[a],
                points[b],
                BODY_COLOR,
                4,
            )

    # Draw only upper-body joints; knees, ankles and feet are intentionally omitted.
    for index in (5, 6, 7, 8, 9, 10, 11, 12):
        if confidence[index] >= KEYPOINT_THRESHOLD:
            draw_joint(
                canvas,
                points[index],
                BODY_COLOR,
                4,
            )

    # Keep a simple fixed head circle and neck; ignore face landmarks entirely.
    shoulder_mid = (points[5] + points[6]) / 2.0
    head_center = (int(shoulder_mid[0]), 174)
    head_radius = 27
    cv2.circle(
        canvas, head_center, head_radius, HEAD_COLOR, 3, cv2.LINE_AA
    )
    draw_line(
        canvas,
        (head_center[0], head_center[1] + head_radius),
        shoulder_mid,
        NECK_COLOR,
        3,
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

    output_height = OUTPUT_HEIGHT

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
    previous_scores = None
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
            keypoints, scores = stabilize_pose(keypoints, scores)
            raw_points = keypoints.copy()

            # Smooth only landmarks that are confident in consecutive frames.
            # Blending low-confidence points previously produced long stray lines.
            if previous_points is None:
                smooth_points = keypoints.copy()
            else:
                smooth_points = keypoints.copy()
                valid_now = scores >= KEYPOINT_THRESHOLD
                valid_before = previous_scores >= KEYPOINT_THRESHOLD
                stable = valid_now & valid_before
                smooth_points[stable] = (
                    SMOOTHING_ALPHA * keypoints[stable]
                    + (1.0 - SMOOTHING_ALPHA) * previous_points[stable]
                )

            previous_points = smooth_points.copy()
            previous_scores = scores.copy()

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
