import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from rtmlib import Wholebody


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "generated_skeleton.mp4"
OUTPUT_JSON = OUTPUT_DIR / "generated_keypoints.json"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
WIDTH, HEIGHT = 960, 540
TARGET_SHOULDER_WIDTH = 150.0
# Fixed shoulder anchor keeps the torso from jumping/resizing between frames.
ANCHOR_X, ANCHOR_Y = WIDTH / 2, 195.0
PLAYBACK_SPEED = 1.0

# Sign-action boundary detection:
# trim only trailing idle/resting frames after sustained low hand motion.
# These are conservative defaults and should be tuned against actual ISL clips.
ACTION_BOUNDARY_ENABLED = True
ACTION_MOTION_THRESHOLD = 2.2       # mean wrist/palm movement in pixels per frame
ACTION_MIN_ACTIVE_FRAMES = 8        # avoid treating tiny jitters as a sign action
ACTION_IDLE_CONFIRM_FRAMES = 10     # confirm a sustained resting pose
ACTION_END_HOLD_FRAMES = 5          # retain a short natural ending pause
ACTION_MIN_CLIP_FRAMES = 12         # never trim a clip below this length
REST_WRIST_BELOW_HIP = 8.0         # both wrists below hip line indicates a likely rest pose
BODY_THRESHOLD = 0.30
HAND_THRESHOLD = 0.30
HAND_MAX_LINE_LENGTH = 40.0
BODY_MAX_LINE_LENGTH = 145.0
WRIST_BRIDGE_MAX_LENGTH = 48.0


# ------------------------------------------------------------
# Initial phrase mappings. Validate ISL grammar with an ISL signer.
# ------------------------------------------------------------
SENTENCE_MAPPINGS = {
    "what is your name": ["YOUR", "NAME", "WHAT"],
    "my name is priya": ["MY", "NAME", "P", "R", "I", "Y", "A"],
    "how are you": ["YOU", "HOW"],
    "i am fine": ["ME", "FINE"],
    "where is your house": ["HOUSE", "WHERE"],
    "my house is at ulloor": ["MY", "HOUSE", "U", "L", "L", "O", "O", "R"],
    "which colour do you like": ["COLOUR", "WHICH", "YOU", "LIKE"],
    "i like green": ["ME", "GREEN", "LIKE"],
    "i don't understand": ["UNDERSTAND", "NO"],
    "can you sign slowly": ["SIGN", "SLOW", "PLEASE"],
}
STOP_WORDS = {"IS", "AM", "ARE", "THE", "A", "AN", "AT", "DO", "DOES", "CAN"}


def normalize_text(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sentence_to_gloss(text):
    normalized = normalize_text(text)
    if normalized in SENTENCE_MAPPINGS:
        return SENTENCE_MAPPINGS[normalized].copy()

    match = re.fullmatch(r"my name is ([a-z]+)", normalized)
    if match:
        return ["MY", "NAME", *list(match.group(1).upper())]

    match = re.fullmatch(r"my house is at ([a-z]+)", normalized)
    if match:
        return ["MY", "HOUSE", *list(match.group(1).upper())]

    words = re.findall(r"[a-z]+", normalized)
    return [word.upper() for word in words if word.upper() not in STOP_WORDS]


# Verified filename aliases. Add aliases here only when they genuinely refer
# to the same sign; broad token matching is ranked below exact/verified matches.
GLOSS_FILENAME_ALIASES = {
    "HOUSE": ["HOUSE_HOME", "HOME"],
    "MOTHER": ["MOTHER_MOM", "MOM"],
    "FATHER": ["FATHER_DAD", "DAD"],
    "ME": ["I_ME", "MYSELF"],
    "COLOUR": ["COLOR"],
}


def normalize_filename(name):
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def filename_tokens(name):
    return [token for token in re.split(r"[^A-Z0-9]+", name.upper()) if token]


def find_video_candidates_for_gloss(gloss):
    """Return ranked local video candidates without renaming any source files."""
    wanted = normalize_filename(gloss)
    if not DATASET_DIR.exists():
        return []

    aliases = {
        normalize_filename(alias)
        for alias in GLOSS_FILENAME_ALIASES.get(gloss.upper(), [])
    }
    candidates = []

    for path in DATASET_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        stem_norm = normalize_filename(path.stem)
        tokens = filename_tokens(path.stem)
        tokens_norm = [normalize_filename(token) for token in tokens]

        if stem_norm == wanted:
            rank = 0                       # Exact filename: HOUSE.mp4
        elif stem_norm in aliases:
            rank = 1                       # Verified alias filename: HOME.mp4
        elif any(
            normalize_filename(alias) == stem_norm
            for alias in GLOSS_FILENAME_ALIASES.get(gloss.upper(), [])
        ):
            rank = 1
        elif wanted in tokens_norm:
            rank = 2                       # Token match: House_Home.mp4
        elif any(alias in tokens_norm for alias in aliases):
            rank = 3                       # Alias token in descriptive filename
        else:
            # Avoid fuzzy substring matches that can select a semantically wrong sign.
            continue

        # Prefer more specific candidates, then shorter paths; do not rename files.
        candidates.append((rank, len(tokens), len(str(path)), path))

    candidates.sort(key=lambda item: (
        item[0],
        item[1],
        "sentence_signs" not in str(item[3]).lower(),
        item[2],
    ))
    return [item[3] for item in candidates]


def find_video_for_gloss(gloss):
    """Compatibility wrapper: select the highest-ranked candidate, if any."""
    candidates = find_video_candidates_for_gloss(gloss)
    return candidates[0] if candidates else None


def draw_caption(canvas, gloss):
    """Draw the current gloss in a dedicated bottom band."""
    caption = str(gloss).replace("_", " ").strip().upper()
    band_top = HEIGHT - 72
    cv2.rectangle(canvas, (0, band_top), (WIDTH, HEIGHT), (24, 24, 24), -1)
    cv2.line(canvas, (0, band_top), (WIDTH, band_top), (90, 90, 90), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    max_width = WIDTH - 60
    while font_scale > 0.55:
        text_size = cv2.getTextSize(caption, font, font_scale, thickness)[0]
        if text_size[0] <= max_width:
            break
        font_scale -= 0.05

    text_size = cv2.getTextSize(caption, font, font_scale, thickness)[0]
    x = max(20, (WIDTH - text_size[0]) // 2)
    y = band_top + (72 + text_size[1]) // 2
    cv2.putText(canvas, caption, (x, y), font, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


@st.cache_resource
def load_pose_model():
    return Wholebody(mode="lightweight", backend="onnxruntime", device="cpu")


# RTMW whole-body layout: body 0-16, feet 17-22, face 23-90,
# left hand 91-111, right hand 112-132.
# Upper-body connections: shoulders, arms, torso sides, and hip line.
# Leg, knee, ankle, and foot connections remain excluded.
BODY_CONNECTIONS = [
    (5, 6),                 # Shoulder line
    (5, 7), (7, 9),         # Left shoulder -> elbow -> wrist
    (6, 8), (8, 10),        # Right shoulder -> elbow -> wrist
    (5, 11), (6, 12),       # Shoulder -> hip / torso sides
    (11, 12),               # Hip line
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def stabilize_keypoints(keypoints, scores):
    """
    Normalize the pose to a fixed shoulder anchor while preserving source joint
    geometry. Only apply one shared uniform fit to both arm chains when needed;
    never independently clamp elbows, wrists, or fingers into artificial poses.
    """
    if keypoints is None or scores is None or len(keypoints) == 0:
        return None

    points = np.asarray(keypoints[0], dtype=np.float32).copy()
    conf = np.asarray(scores[0], dtype=np.float32).copy()
    if points.ndim != 2 or points.shape[0] < 133 or conf.shape[0] < 133:
        return None
    if conf[5] < BODY_THRESHOLD or conf[6] < BODY_THRESHOLD:
        return None
    if not np.isfinite(points[[5, 6]]).all():
        return None

    shoulder_vec = points[6] - points[5]
    shoulder_width = float(np.linalg.norm(shoulder_vec))
    if not np.isfinite(shoulder_width) or shoulder_width < 10.0:
        return None

    # Rotate the complete pose so the shoulders stay level.
    angle = float(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
    c, sn = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[c, -sn], [sn, c]], dtype=np.float32)
    shoulder_mid = (points[5] + points[6]) / 2.0
    base_scale = min(TARGET_SHOULDER_WIDTH / shoulder_width, 1.0)
    points = ((points - shoulder_mid) @ rotation.T) * base_scale
    points[:, 0] += WIDTH / 2.0
    points[:, 1] += ANCHOR_Y

    left_anchor = np.array([WIDTH / 2.0 - TARGET_SHOULDER_WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)
    right_anchor = np.array([WIDTH / 2.0 + TARGET_SHOULDER_WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)

    # Both arms share one fit factor. The source hand/elbow angles are preserved.
    arm_ids = (
        [7, 9] + list(range(91, 112)) +
        [8, 10] + list(range(112, 133))
    )
    valid_ids = [i for i in arm_ids if conf[i] >= 0.10 and np.isfinite(points[i]).all()]
    fit_scale = 1.0
    if valid_ids:
        source_shoulders = {5: points[5].copy(), 6: points[6].copy()}
        # Calculate a single conservative scale around the relevant shoulder.
        for shoulder_idx, anchor, ids in (
            (5, left_anchor, [7, 9] + list(range(91, 112))),
            (6, right_anchor, [8, 10] + list(range(112, 133))),
        ):
            origin = source_shoulders[shoulder_idx]
            for idx in ids:
                if conf[idx] < 0.10 or not np.isfinite(points[idx]).all():
                    continue
                delta = points[idx] - origin
                x, y = float(anchor[0] + delta[0]), float(anchor[1] + delta[1])
                # Keep the pose on the canvas, including a small margin for hand tips.
                for value, d, lo, hi in (
                    (x, float(delta[0]), 28.0, WIDTH - 28.0),
                    (y, float(delta[1]), 90.0, HEIGHT - 88.0),
                ):
                    if value < lo and d < 0:
                        fit_scale = min(fit_scale, (float(anchor[0] if lo == 28.0 else anchor[1]) - lo) / max(-d, 1e-6))
                    elif value > hi and d > 0:
                        origin_axis = float(anchor[0] if hi == WIDTH - 28.0 else anchor[1])
                        fit_scale = min(fit_scale, (hi - origin_axis) / max(d, 1e-6))

    fit_scale = float(np.clip(fit_scale, 0.45, 1.0))
    for shoulder_idx, anchor, ids in (
        (5, left_anchor, [7, 9] + list(range(91, 112))),
        (6, right_anchor, [8, 10] + list(range(112, 133))),
    ):
        origin = points[shoulder_idx].copy()
        points[ids] = anchor + (points[ids] - origin) * fit_scale

    points[5], points[6] = left_anchor, right_anchor
    # Fixed torso/hip geometry is rendered separately; retain facial/hand scores.
    finite = np.isfinite(points).all(axis=1)
    conf[~finite] = 0.0
    points[~finite] = np.array([WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)
    return points, conf


def draw_valid_line(canvas, points, scores, a, b, color, max_length,
                    threshold=BODY_THRESHOLD):
    if scores[a] < threshold or scores[b] < threshold:
        return False

    p1, p2 = points[a], points[b]
    distance = float(np.linalg.norm(p1 - p2))
    if not np.isfinite(distance) or distance < 1.0 or distance > max_length:
        return False

    x1, y1 = np.round(p1).astype(int)
    x2, y2 = np.round(p2).astype(int)
    margin = 40
    if not (-margin <= x1 < WIDTH + margin and -margin <= y1 < HEIGHT + margin):
        return False
    if not (-margin <= x2 < WIDTH + margin and -margin <= y2 < HEIGHT + margin):
        return False

    cv2.line(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    return True


def draw_skeleton(canvas, points, scores):
    """Render a fixed upper-body frame with guarded arm and hand connections."""
    points = points.copy()
    scores = scores.copy()

    # Static torso anchors: head/neck, shoulders and hip line do not drift.
    left_shoulder = np.array([WIDTH / 2.0 - 75.0, 205.0], dtype=np.float32)
    right_shoulder = np.array([WIDTH / 2.0 + 75.0, 205.0], dtype=np.float32)
    left_hip = np.array([WIDTH / 2.0 - 50.0, 330.0], dtype=np.float32)
    right_hip = np.array([WIDTH / 2.0 + 50.0, 330.0], dtype=np.float32)
    points[5], points[6], points[11], points[12] = left_shoulder, right_shoulder, left_hip, right_hip

    torso_color = (235, 190, 90)
    # Draw the torso as a clean, fixed outline rather than using noisy pose joints.
    for a, b in ((5, 6), (5, 11), (6, 12), (11, 12)):
        p1, p2 = tuple(np.round(points[a]).astype(int)), tuple(np.round(points[b]).astype(int))
        cv2.line(canvas, p1, p2, torso_color, 2, cv2.LINE_AA)

    # Arms use confidence and segment-length checks; this rejects common RTMPose
    # outliers that used to create long lines through the torso.
    for a, b in ((5, 7), (7, 9), (6, 8), (8, 10)):
        if scores[a] < BODY_THRESHOLD or scores[b] < BODY_THRESHOLD:
            continue
        pa, pb = points[a], points[b]
        length = float(np.linalg.norm(pb - pa))
        if not np.isfinite(length) or length < 3.0 or length > 135.0:
            continue
        cv2.line(canvas, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)), torso_color, 2, cv2.LINE_AA)

    # Keep the simple head circle and neck unchanged, as requested.
    shoulder_mid = (points[5] + points[6]) / 2.0
    shoulder_width = float(np.linalg.norm(points[5] - points[6]))
    radius = int(np.clip(shoulder_width * 0.20, 26, 34))
    neck_len = float(np.clip(shoulder_width * 0.065, 8, 13))
    cx = int(np.clip(shoulder_mid[0], radius + 3, WIDTH - radius - 3))
    cy = int(np.clip(shoulder_mid[1] - neck_len - radius, radius + 3, HEIGHT - 100 - radius))
    cv2.circle(canvas, (cx, cy), radius, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy + radius), tuple(np.round(shoulder_mid).astype(int)), (235, 235, 235), 2, cv2.LINE_AA)

    # Hand topology contains exactly the 20 standard palm/finger bones per hand.
    # Adaptive limits scale with the rendered hand; confidence gates suppress noise.
    for start, body_wrist, color in ((91, 9, (80, 220, 125)), (112, 10, (80, 155, 255))):
        hp = points[start:start + 21]
        hs = scores[start:start + 21]
        if len(hp) != 21:
            continue
        palm_span = float(np.linalg.norm(hp[5] - hp[17])) if hs[5] >= HAND_THRESHOLD and hs[17] >= HAND_THRESHOLD else 0.0
        finger_limit = float(np.clip(palm_span * 1.45, 30.0, 46.0))
        palm_limit = float(np.clip(palm_span * 2.0, 42.0, 58.0))
        for a, b in HAND_CONNECTIONS:
            if hs[a] < HAND_THRESHOLD or hs[b] < HAND_THRESHOLD:
                continue
            distance = float(np.linalg.norm(hp[a] - hp[b]))
            max_len = palm_limit if a == 0 else finger_limit
            if not np.isfinite(distance) or distance < 1.5 or distance > max_len:
                continue
            p1, p2 = tuple(np.round(hp[a]).astype(int)), tuple(np.round(hp[b]).astype(int))
            if all(-10 <= v[0] < WIDTH + 10 and -10 <= v[1] < HEIGHT + 10 for v in (p1, p2)):
                cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)

        # Connect wrist to palm root only when close enough to be anatomically plausible.
        if hs[0] >= HAND_THRESHOLD and scores[body_wrist] >= BODY_THRESHOLD:
            wrist, root = points[body_wrist], hp[0]
            bridge_len = float(np.linalg.norm(root - wrist))
            if 3.0 <= bridge_len <= WRIST_BRIDGE_MAX_LENGTH:
                cv2.line(canvas, tuple(np.round(wrist).astype(int)), tuple(np.round(root).astype(int)), color, 2, cv2.LINE_AA)
    return canvas



def _mean_hand_motion(prev_points, curr_points, prev_scores, curr_scores):
    """Return mean movement for visible wrists/palms; None if too few points are valid."""
    # Body wrist indices 9 and 10, plus each hand's root/palm region.
    pairs = [(9, 9), (10, 10)]
    hand_indices = list(range(91, 112)) + list(range(112, 133))
    valid_displacements = []

    for idx in (9, 10):
        if prev_scores[idx] >= HAND_THRESHOLD and curr_scores[idx] >= HAND_THRESHOLD:
            valid_displacements.append(float(np.linalg.norm(curr_points[idx] - prev_points[idx])))

    for base in (91, 112):
        # Use palm/root and proximal finger joints; fingertip jitter alone shouldn't
        # define the entire sign boundary.
        for local_idx in (0, 1, 2, 5, 9, 13, 17):
            idx = base + local_idx
            if prev_scores[idx] >= HAND_THRESHOLD and curr_scores[idx] >= HAND_THRESHOLD:
                valid_displacements.append(
                    float(np.linalg.norm(curr_points[idx] - prev_points[idx]))
                )

    if len(valid_displacements) < 3:
        return None
    return float(np.mean(valid_displacements))


def _trim_sustained_rest(rest_flags, min_run=6, hold_frames=2):
    """Return start/end bounds after removing sustained hands-down rest runs at clip edges."""
    n = len(rest_flags)
    if n == 0:
        return 0, 0

    start, end = 0, n

    # Skip a sustained resting lead-in but retain a couple of transition frames.
    run = 0
    while start < n and rest_flags[start]:
        run += 1
        start += 1
    if run >= min_run:
        start = max(0, start - hold_frames)
    else:
        start = 0

    # Remove a sustained resting tail; keep a short finish only.
    run = 0
    idx = n - 1
    while idx >= start and rest_flags[idx]:
        run += 1
        idx -= 1
    if run >= min_run:
        end = min(n, idx + 1 + hold_frames)

    return start, max(start, end)


def find_action_bounds(motion_values, total_frames, rest_flags=None):
    """Trim only sustained hands-down lead-in/tail; keep active gesture frames."""
    if not ACTION_BOUNDARY_ENABLED or total_frames <= ACTION_MIN_CLIP_FRAMES:
        return 0, total_frames

    # First use sustained resting poses, which are more reliable than noisy
    # frame-to-frame hand motion for identifying a neutral start/end.
    if rest_flags and len(rest_flags) == total_frames:
        rest_start, rest_end = _trim_sustained_rest(rest_flags, min_run=6, hold_frames=2)
    else:
        rest_start, rest_end = 0, total_frames

    active = [
        i for i, value in enumerate(motion_values)
        if value is not None and value >= ACTION_MOTION_THRESHOLD
    ]
    if len(active) < ACTION_MIN_ACTIVE_FRAMES:
        start_frame, end_frame = rest_start, rest_end
    else:
        first_active, last_active = active[0], active[-1]
        motion_start = max(0, first_active - ACTION_END_HOLD_FRAMES)
        motion_end = min(total_frames, last_active + 1 + ACTION_END_HOLD_FRAMES)
        start_frame = max(rest_start, motion_start)
        end_frame = min(rest_end, motion_end)

    if end_frame - start_frame < ACTION_MIN_CLIP_FRAMES:
        # Preserve a short/static sign rather than deleting it entirely.
        return 0, total_frames
    return start_frame, end_frame


def scan_clip_motion(path, model, status, label):
    """Estimate motion and detect only a sustained hands-down resting tail."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for {label}: {path}")

    motion_values, rest_flags = [], []
    total_frames = 0
    prev_points = prev_scores = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            keypoints, scores = model(frame)
            if keypoints is None or scores is None or len(keypoints) == 0:
                motion_values.append(None)
                rest_flags.append(False)
                prev_points = prev_scores = None
            else:
                points = keypoints[0].astype(np.float32)
                conf = scores[0]
                if prev_points is None:
                    motion_values.append(None)
                else:
                    motion_values.append(_mean_hand_motion(prev_points, points, prev_scores, conf))
                # Detect neutral hands-down pose conservatively: both wrists
                # near/below the hip line AND close to the body's side corridor.
                hips_valid = conf[11] >= BODY_THRESHOLD and conf[12] >= BODY_THRESHOLD
                wrists_valid = conf[9] >= BODY_THRESHOLD and conf[10] >= BODY_THRESHOLD
                shoulders_valid = conf[5] >= BODY_THRESHOLD and conf[6] >= BODY_THRESHOLD
                if hips_valid and wrists_valid and shoulders_valid:
                    hip_mid = (points[11] + points[12]) / 2.0
                    shoulder_mid = (points[5] + points[6]) / 2.0
                    shoulder_width = max(1.0, float(np.linalg.norm(points[5] - points[6])))
                    torso_half = max(25.0, shoulder_width * 0.72)
                    wrists_low = (
                        points[9, 1] > hip_mid[1] - REST_WRIST_BELOW_HIP
                        and points[10, 1] > hip_mid[1] - REST_WRIST_BELOW_HIP
                    )
                    wrists_near_sides = (
                        abs(float(points[9, 0] - hip_mid[0])) < torso_half + 45.0
                        and abs(float(points[10, 0] - hip_mid[0])) < torso_half + 45.0
                    )
                    elbows_low = (
                        conf[7] >= BODY_THRESHOLD and conf[8] >= BODY_THRESHOLD
                        and points[7, 1] > shoulder_mid[1] + 10.0
                        and points[8, 1] > shoulder_mid[1] + 10.0
                    )
                    rest_flags.append(bool(wrists_low and wrists_near_sides and elbows_low))
                else:
                    rest_flags.append(False)
                prev_points, prev_scores = points, conf
            total_frames += 1
    finally:
        cap.release()

    start_frame, end_frame = find_action_bounds(motion_values, total_frames, rest_flags)
    return total_frames, start_frame, end_frame, rest_flags



def _smooth_pose_sequence(pose_frames, alpha=0.78):
    """Light confidence-aware smoothing within a gloss, preserving fast movement."""
    if not pose_frames:
        return pose_frames
    output = []
    previous_points = previous_scores = previous_gloss = None
    indices = list(range(7, 11)) + list(range(91, 133))
    for points, scores, gloss, is_transition in pose_frames:
        points = points.copy()
        if gloss != previous_gloss or is_transition:
            previous_points = previous_scores = None
        if previous_points is not None:
            for idx in indices:
                if scores[idx] >= HAND_THRESHOLD and previous_scores[idx] >= HAND_THRESHOLD:
                    distance = float(np.linalg.norm(points[idx] - previous_points[idx]))
                    # Smooth normal jitter only; do not drag rapid sign actions behind.
                    if np.isfinite(distance) and distance <= 65.0:
                        points[idx] = alpha * points[idx] + (1.0 - alpha) * previous_points[idx]
        output.append((points, scores, gloss, is_transition))
        previous_points, previous_scores, previous_gloss = points.copy(), scores.copy(), gloss
    return output


def _trim_rest_edges(frames, rest_flags, start_index, end_index, min_rest=5, hold=2):
    """Trim only sustained hands-down runs at clip edges; preserve sign motion."""
    start, end = start_index, end_index

    run = 0
    while start + run < end and start + run < len(rest_flags) and rest_flags[start + run]:
        run += 1
    if run >= min_rest:
        start = min(end, start + run - hold)

    run = 0
    idx = end - 1
    while idx >= start and idx < len(rest_flags) and rest_flags[idx]:
        run += 1
        idx -= 1
    if run >= min_rest:
        end = max(start, idx + 1 + hold)

    # Never allow a trimming heuristic to erase a whole clip.
    if end - start < ACTION_MIN_CLIP_FRAMES:
        return start_index, end_index
    return start, end


def _interpolate_pose_frames(left, right, count=2):
    """Bridge only compatible clip boundaries; never invent a large gesture."""
    if left is None or right is None or count <= 0:
        return []
    left_points, left_scores, left_gloss = left
    right_points, right_scores, right_gloss = right
    if left_points.shape != right_points.shape:
        return []

    motion_ids = [7, 8, 9, 10, 91, 96, 100, 104, 108, 112, 117, 121, 125, 129]
    valid = [i for i in motion_ids
             if left_scores[i] >= HAND_THRESHOLD and right_scores[i] >= HAND_THRESHOLD]
    if len(valid) < 4:
        return []
    distances = np.linalg.norm(left_points[valid] - right_points[valid], axis=1)
    if not np.isfinite(distances).all() or float(np.median(distances)) > 55.0:
        return []

    bridge = []
    blend_ids = list(range(7, 11)) + list(range(91, 133))
    for j in range(1, count + 1):
        t = j / (count + 1)
        alpha = t * t * (3.0 - 2.0 * t)
        points = left_points.copy()
        points[blend_ids] = (1.0 - alpha) * left_points[blend_ids] + alpha * right_points[blend_ids]
        scores = np.minimum(left_scores, right_scores).astype(np.float32)
        gloss = left_gloss if alpha < 0.5 else right_gloss
        bridge.append((points.astype(np.float32), scores, gloss, True))
    return bridge



def _make_neutral_start_pose(first_points, first_scores):
    """Create a readable lowered-arm neutral pose using the first frame's hand shapes."""
    points = first_points.copy()
    scores = first_scores.copy()
    left_shoulder = np.array([WIDTH / 2.0 - 75.0, 205.0], dtype=np.float32)
    right_shoulder = np.array([WIDTH / 2.0 + 75.0, 205.0], dtype=np.float32)
    neutral = {
        5: left_shoulder, 6: right_shoulder,
        7: np.array([390.0, 270.0], dtype=np.float32),
        8: np.array([570.0, 270.0], dtype=np.float32),
        9: np.array([395.0, 345.0], dtype=np.float32),
        10: np.array([565.0, 345.0], dtype=np.float32),
    }
    for idx, xy in neutral.items():
        points[idx] = xy

    # Move each hand as one rigid set so the source handshape is not distorted.
    for base, wrist_idx in ((91, 9), (112, 10)):
        root_idx = base
        if np.isfinite(points[root_idx]).all():
            target_root = points[wrist_idx] + np.array([0.0, 14.0], dtype=np.float32)
            shift = target_root - points[root_idx]
            points[base:base + 21] += shift
        # If the first frame's hand was low-confidence, do not invent confident
        # fingers; the neutral arm still renders and the source hand may appear later.
    points[11] = np.array([430.0, 330.0], dtype=np.float32)
    points[12] = np.array([530.0, 330.0], dtype=np.float32)
    return points, scores


def _add_lowered_arm_lead_in(sequence, neutral_hold=3, transition_frames=14):
    """Prepend a brief lowered-arm neutral and smooth upward transition to the real pose."""
    if not sequence:
        return sequence
    first_points, first_scores, first_gloss, _ = sequence[0]
    neutral_points, neutral_scores = _make_neutral_start_pose(first_points, first_scores)
    output = []
    # A few neutral frames make the required down-start unmistakable.
    for _ in range(neutral_hold):
        output.append((neutral_points.copy(), neutral_scores.copy(), first_gloss, True))
    # Interpolate only the arms and hands. Torso/head/hips remain anchored.
    moving_ids = [7, 8, 9, 10] + list(range(91, 133))
    for step in range(1, transition_frames + 1):
        t = step / (transition_frames + 1)
        eased = t * t * (3.0 - 2.0 * t)
        points = neutral_points.copy()
        points[moving_ids] = (1.0 - eased) * neutral_points[moving_ids] + eased * first_points[moving_ids]
        scores = np.minimum(neutral_scores, first_scores).astype(np.float32)
        # Use source confidence during the transition; do not turn low-confidence
        # finger estimates into fake high-confidence landmarks.
        output.append((points.astype(np.float32), scores, first_gloss, True))
    output.extend(sequence)
    return output

def process_gloss_sequence(gloss_items, clip_paths, progress_bar, status):
    """
    Render all source clips, trim sustained hands-down lead-in/tail, and add
    short pose-space transitions between clips. This avoids a visible reset
    between words when the source clips contain neutral resting frames.
    """
    model = load_pose_model()
    if OUTPUT_VIDEO.exists():
        OUTPUT_VIDEO.unlink()

    records = []
    rendered_clips = []
    total_clips = len(gloss_items)
    output_fps = 20.0

    for clip_index, gloss in enumerate(gloss_items):
        path = clip_paths[gloss]
        total_source_frames, action_start_frame, action_end_frame, rest_flags = scan_clip_motion(
            path, model, status, gloss
        )
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for {gloss}: {path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps <= 0:
            source_fps = 25.0
        if clip_index == 0:
            output_fps = max(5.0, source_fps * PLAYBACK_SPEED)

        # Prefer rest-boundary trimming over raw motion thresholds. It avoids
        # cutting static handshapes and preserves the actual sign itself.
        start_frame, end_frame = _trim_rest_edges(
            [], rest_flags, 0, total_source_frames
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        clip_pose_frames = []
        clip_source_indices = []
        frame_index = start_frame

        status.write(
            f"Extracting sign {clip_index + 1}/{total_clips}: **{gloss}** "
            f"(frames {start_frame + 1}–{end_frame} of {total_source_frames})"
        )

        while frame_index < end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            keypoints, scores = model(frame)

            if keypoints is not None and scores is not None and len(keypoints):
                stabilized = stabilize_keypoints(keypoints, scores)
                if stabilized is not None:
                    points, pose_scores = stabilized
                    clip_pose_frames.append(
                        (points.astype(np.float32), pose_scores.astype(np.float32), gloss, False)
                    )
                    clip_source_indices.append(frame_index)
            frame_index += 1
            progress_bar.progress(
                min((clip_index + (frame_index - start_frame) / max(1, end_frame - start_frame)) / total_clips, 0.92)
            )

        cap.release()
        if not clip_pose_frames:
            raise RuntimeError(f"No valid body poses detected in source clip for {gloss}: {path}")

        # Remove consecutive neutral/rest frames from the beginning/end of a clip.
        # Do not remove interior pauses blindly: they may be part of a valid sign.
        def is_rest_source(idx):
            return 0 <= idx < len(rest_flags) and rest_flags[idx]

        start_i, end_i = 0, len(clip_pose_frames)
        run = 0
        while start_i + run < end_i and is_rest_source(clip_source_indices[start_i + run]):
            run += 1
        if run >= 4:
            start_i = max(0, run - 1)

        run = 0
        j = end_i - 1
        while j >= start_i and is_rest_source(clip_source_indices[j]):
            run += 1
            j -= 1
        if run >= 4:
            end_i = min(end_i, j + 1 + 1)

        if end_i - start_i >= ACTION_MIN_CLIP_FRAMES:
            clip_pose_frames = clip_pose_frames[start_i:end_i]
        clip_pose_frames = _smooth_pose_sequence(clip_pose_frames)
        rendered_clips.append(clip_pose_frames)

    # Build one continuous pose sequence. Keep all sign frames and insert a
    # brief interpolation between the last active pose and next clip's first pose.
    sequence = []
    for clip_index, clip_frames in enumerate(rendered_clips):
        if sequence and clip_frames:
            left_points, left_scores, left_gloss, _ = sequence[-1]
            right_points, right_scores, right_gloss, _ = clip_frames[0]
            sequence.extend(
                _interpolate_pose_frames(
                    (left_points, left_scores, left_gloss),
                    (right_points, right_scores, right_gloss),
                    count=2,
                )
            )
        sequence.extend(clip_frames)

    # Requirement: every generated animation begins with arms lowered, then rises
    # into the first actual sign pose. The short lead-in is synthetic, not source footage.
    sequence = _add_lowered_arm_lead_in(sequence)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4. Check OpenCV codec support.")

    try:
        for i, (points, scores, gloss, is_transition) in enumerate(sequence):
            canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            canvas = draw_skeleton(canvas, points, scores)
            canvas = draw_caption(canvas, gloss)
            writer.write(canvas)

            records.append({
                "gloss": gloss,
                "frame": i,
                "transition_frame": bool(is_transition),
                "keypoints_stabilized": points.tolist(),
                "scores": scores.tolist(),
            })
            progress_bar.progress(0.92 + 0.08 * ((i + 1) / max(1, len(sequence))))
    finally:
        writer.release()

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(records, f)

    progress_bar.progress(1.0)
    return len(sequence)


def make_speed_preview(source_path, speed):
    """
    Convert OpenCV's MP4V video to browser-friendly H.264 MP4.
    Most browsers do not reliably play MP4V files, even when the
    file extension is .mp4. ffmpeg + H.264 + yuv420p is much safer.
    """
    preview_path = OUTPUT_DIR / "preview_speed.mp4"
    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required to prepare a browser-compatible preview. "
            "In Ubuntu, stop the app and run: sudo apt update && sudo apt install ffmpeg. "
            "Then restart Streamlit and click Preview / Play again."
        )

    speed = float(speed)
    if speed <= 0:
        raise ValueError("Playback speed must be greater than zero.")

    # setpts changes video duration; 0.8 means slower playback.
    vf = f"setpts=PTS/{speed:g}"
    command = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source_path),
        "-vf", vf,
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(preview_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0 or not preview_path.exists() or preview_path.stat().st_size == 0:
        detail = result.stderr.strip()[-1500:] if result.stderr else "No FFmpeg error details."
        raise RuntimeError(f"FFmpeg could not prepare the preview. {detail}")

    return preview_path


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------
st.set_page_config(page_title="ISL Text-to-Skeleton", page_icon="🤟", layout="wide")
st.title("🤟 ISL Text-to-Skeleton Generator")
st.write(
    "Enter a sentence, review its ISL gloss sequence, then generate a skeleton video "
    "from matching dictionary sign clips. The renderer keeps the torso and hip line fixed, omits legs, preserves source arm/hand geometry, lets you choose the source clip for each gloss, and starts with a short lowered-arm transition. The opening transition is synthetic; the sign movement itself comes from the selected source clip."
)
st.info(
    "This is a prototype: the ten example sentences use predefined mappings. "
    "Other text uses a simple word fallback, not a complete ISL grammar translator."
)

user_text = st.text_area(
    "Enter text or a sentence",
    value="What is your name?",
    height=100,
    placeholder="Example: I like green",
)

if st.button("Analyse sentence", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter a sentence first.")
    else:
        st.session_state["input_text"] = user_text.strip()
        st.session_state["gloss"] = sentence_to_gloss(user_text)
        st.session_state["analysed"] = True

if st.session_state.get("analysed", False):
    st.subheader("ISL gloss sequence")
    edited = st.text_input(
        "Edit gloss sequence (separate items with spaces)",
        value=" ".join(st.session_state["gloss"]),
    )
    gloss_items = [x.upper().strip() for x in edited.split() if x.strip()]
    st.session_state["gloss"] = gloss_items
    st.write("Sequence: " + " → ".join(gloss_items))

    clip_paths = {}
    missing = []
    unique_glosses = list(dict.fromkeys(gloss_items))

    # Let the user choose the correct source clip for each gloss. This is important:
    # an automatic filename match can pick a different signer/sign variant and make
    # the resulting skeleton look semantically wrong even when RTMPose is working.
    with st.expander("Choose and verify the source video for each sign", expanded=True):
        upload_dir = OUTPUT_DIR / "user_sources"
        upload_dir.mkdir(parents=True, exist_ok=True)

        for gloss in unique_glosses:
            candidates = find_video_candidates_for_gloss(gloss)
            selected_path = None

            if candidates:
                selection_key = f"source_video_{gloss}"
                selected_path = st.selectbox(
                    f"Existing source clip for {gloss}",
                    options=candidates,
                    index=0,
                    format_func=lambda p: str(p.relative_to(PROJECT_DIR)),
                    key=selection_key,
                )
                if len(candidates) > 1:
                    st.caption(
                        f"{len(candidates)} filename-matched clips found. Select the one whose actual gesture matches {gloss}."
                    )

            uploaded = st.file_uploader(
                f"Or upload the correct source clip for {gloss}",
                type=["mp4", "mov", "avi", "mkv"],
                key=f"upload_source_{gloss}",
                help="An uploaded clip overrides the existing selection for this gloss.",
            )
            if uploaded is not None:
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(uploaded.name).name)
                upload_path = upload_dir / f"{gloss}_{safe_name}"
                if not upload_path.exists() or upload_path.stat().st_size != len(uploaded.getvalue()):
                    upload_path.write_bytes(uploaded.getvalue())
                selected_path = upload_path

            if selected_path is None:
                missing.append(gloss)
                st.error(f"No matching clip found for **{gloss}**. Select a dataset clip or upload one.")
            else:
                clip_paths[gloss] = selected_path
                st.video(str(selected_path))

    missing_unique = list(dict.fromkeys(missing))
    if missing_unique:
        st.error("Missing video clips: " + ", ".join(missing_unique))
        st.caption(
            "No suitable local video was found. The matcher supports exact names, verified aliases, and descriptive filenames such as HOUSE_HOME.mp4. "
            "Review candidate filenames or add the correct video to dataset/. Audio files are not accepted."
        )

    if st.button(
        "Generate RTMPose skeleton video",
        type="primary",
        use_container_width=True,
        disabled=(not gloss_items or bool(missing_unique)),
    ):
        progress = st.progress(0.0)
        status = st.empty()
        try:
            frames = process_gloss_sequence(gloss_items, clip_paths, progress, status)
            status.success(f"Generated {frames} frames.")
            st.session_state["video_ready"] = True
        except Exception as exc:
            status.error(f"Video generation failed: {exc}")
            st.exception(exc)
            st.session_state["video_ready"] = False

if st.session_state.get("video_ready", False) and OUTPUT_VIDEO.exists():
    st.subheader("Generated skeleton video")
    st.caption("Watch the preview here; downloading is optional.")

    speed = st.select_slider(
        "Preview playback speed",
        options=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
        value=1.0,
        format_func=lambda x: f"{x:g}×",
    )

    preview_col, download_col = st.columns(2)
    with preview_col:
        if st.button("▶ Preview / Play", use_container_width=True):
            try:
                make_speed_preview(OUTPUT_VIDEO, speed)
                st.session_state["preview_ready"] = True
                st.session_state["preview_speed"] = speed
            except Exception as exc:
                st.error(f"Could not create preview: {exc}")
                st.session_state["preview_ready"] = False

    with download_col:
        st.download_button(
            "⬇ Download MP4",
            data=OUTPUT_VIDEO.read_bytes(),
            file_name="isl_skeleton_animation.mp4",
            mime="video/mp4",
            use_container_width=True,
        )

    if st.session_state.get("preview_ready", False):
        preview_path = OUTPUT_DIR / "preview_speed.mp4"
        if preview_path.exists():
            st.video(preview_path.read_bytes(), format="video/mp4")
            st.caption(
                f"Preview speed: {st.session_state.get('preview_speed', speed):g}×. "
                "The preview is embedded above; no download is required."
            )

    st.caption(f"Keypoint JSON saved at: {OUTPUT_JSON.relative_to(PROJECT_DIR)}")
