import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from rtmlib import Wholebody

# Smart text->clip matching (lemmas, phrases, spelling variants, fingerspelling).
# If the src/ folder is missing, the app falls back to the simple matcher below.
try:
    from src.sign_mapper import ClipIndex, analyse_sentence, load_aliases
    from src.catalogue import (
        get_video_records,
        get_drive_video_records,
    )
    SMART_MATCHING, SMART_IMPORT_ERROR = True, ""

except Exception as _import_error:
    SMART_MATCHING, SMART_IMPORT_ERROR = False, str(_import_error)
    get_video_records = None
    get_drive_video_records = None


try:
    from src.google_drive_downloader import download_drive_video
except ImportError:
    download_drive_video = None

try:
    from src.intelligent_source_selector import select_best_source
except ImportError:
    select_best_source = None

try:
    from src.video_preprocessor import prepare_video_for_pose
except ImportError:
    prepare_video_for_pose = None


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "generated_skeleton.mp4"
OUTPUT_JSON = OUTPUT_DIR / "generated_keypoints.json"

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"
}
WIDTH, HEIGHT = 960, 540
# ---- Body layout: everything is derived from these, in canvas pixels ----------
# Anatomical ratios: torso height ~1.3x shoulder width, hips ~0.67x shoulder width,
# head height ~0.55x shoulder width. Shoulders sit high so the figure uses the
# canvas; hanging wrists land near hip level and fingertips stay above the caption
# band (y = HEIGHT - 72).
TARGET_SHOULDER_WIDTH = 170.0
SHOULDER_Y = 122.0
TORSO_HEIGHT_RATIO = 1.3
HIP_WIDTH_RATIO = 0.67
HEAD_RADIUS_RATIO = 0.27
# Fixed shoulder anchor keeps the torso from jumping/resizing between frames.
# Must equal the shoulder y used by draw_skeleton so arms join the torso.
ANCHOR_X, ANCHOR_Y = WIDTH / 2, SHOULDER_Y
# Uniform up-scaling cap (1.0 = never enlarge). Uniform scaling keeps joint geometry.
MAX_POSE_UPSCALE = 2.0
PLAYBACK_SPEED = 1.0
# Every clip is resampled to this rate (by real time), so signs recorded at 25, 29.97
# or 23.98 fps play at their true speed instead of the first clip's frame rate.
OUTPUT_FPS = 25.0

# Sign-action boundary detection:
# trim only trailing idle/resting frames after sustained low hand motion.
# These are conservative defaults and should be tuned against actual ISL clips.
ACTION_BOUNDARY_ENABLED = True
ACTION_MOTION_THRESHOLD = 2.2       # mean wrist/palm movement in pixels per frame
ACTION_MIN_ACTIVE_FRAMES = 8        # avoid treating tiny jitters as a sign action
ACTION_IDLE_CONFIRM_FRAMES = 10     # confirm a sustained resting pose
ACTION_END_HOLD_FRAMES = 5          # retain a short natural ending pause
ACTION_MIN_CLIP_FRAMES = 12         # never trim a clip below this length
# Rest = no hand is raised: even the HIGHEST wrist hangs this many shoulder-widths
# below the shoulder line (hip line = 1.3). Measured on real data: a hand signing at
# belly level sits at 0.68-0.83; clip lead-in/lead-out frames sit at 0.9-1.1.
# Shoulder-relative (not hip-relative) because clips are often cropped at the waist.
# Raise toward 1.1 if real signs start getting trimmed; lower to trim more.
REST_WRIST_SHOULDER_WIDTHS = 0.9
# Hand drawing gate: a hand is drawn only if enough keypoints are confident and
# their bounding box is plausible. Otherwise only the wrist dot is drawn.
HAND_MIN_CONFIDENT_POINTS = 12      # of 21
HAND_MIN_SPAN, HAND_MAX_SPAN = 25.0, 200.0   # px, diagonal of confident points
ARM_COLOR = (170, 120, 255)         # BGR; distinct from torso (light blue)
FINGER_THICKNESS = 3
FINGER_THICKNESS_SMALL = 2          # used when the hand is small, so short bones don't smear
SMALL_HAND_REF = 50.0               # wrist->finger-base length (px) below which a hand is "small"
# ---- Continuous performance ---------------------------------------------------
# One unbroken sentence: hands never return to rest between signs. All hands-down
# frames at clip edges are trimmed, and signs are joined by a smooth pose blend.
# Only this short join is interpolated; all sign movement comes from the clips.
CONTINUOUS_SIGNING = True
TRANSITION_FRAMES = 10              # MAX blend length between signs
TRANSITION_MIN_FRAMES = 2           # similar poses need only a short join (no dead pause)
TRANSITION_PX_PER_FRAME = 9.0       # blend length ~ arm travel distance / this
# Passive-hand ready pose. One-handed signs leave the other arm hanging in the source
# clips. With this ON, a hanging arm is blended into a fixed raised ready position
# (forearm up in front of the chest) so hands stay raised for the whole sentence.
# This position is NOT from the source clips. Set False to show the true source arm.
PASSIVE_HAND_READY_POSE = False
PASSIVE_HANG_SW = 1.0               # wrist at/below this many shoulder-widths = hanging
READY_BLEND_WINDOW = 9              # frames used to ease into/out of the ready pose
HAND_GAP_FILL_MAX_FRAMES = 4        # bridge dropouts of a hand point up to this many frames
# Pose model speed/accuracy: "lightweight" (current), or try "balanced"/"performance".
POSE_MODE = "balanced"
BODY_THRESHOLD = 0.30
HAND_THRESHOLD = 0.30
HAND_MAX_LINE_LENGTH = 40.0
BODY_MAX_LINE_LENGTH = 200.0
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



def _catalogue_signature():
    """Refresh cached catalogue data whenever the SQLite database changes."""
    db_path = PROJECT_DIR / "database" / "isl_catalog.db"

    try:
        stat = db_path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return 0, 0


@st.cache_resource(show_spinner="Loading video catalogue...")
def _cached_video_records(signature):
    """Load existing local video records from SQLite."""
    if get_video_records is None:
        return []

    return get_video_records(VIDEO_EXTENSIONS)


@st.cache_resource(show_spinner="Loading Google Drive catalogue...")
def _cached_drive_video_records(signature):
    """Load Google Drive video metadata from SQLite."""
    if get_drive_video_records is None:
        return []

    return get_drive_video_records(VIDEO_EXTENSIONS)


def find_drive_video_candidates_for_gloss(gloss):
    """Return ranked Google Drive candidates for a gloss."""

    wanted = normalize_filename(gloss)

    # Keep alias order: the first alias is the preferred source filename.
    aliases = [
        normalize_filename(alias)
        for alias in GLOSS_FILENAME_ALIASES.get(gloss.upper(), [])
    ]

    records = _cached_drive_video_records(_catalogue_signature())
    candidates = []

    for record in records:
        filename = record["filename"]
        stem = Path(filename).stem

        stem_norm = normalize_filename(stem)
        tokens = filename_tokens(stem)
        tokens_norm = [normalize_filename(token) for token in tokens]

        if stem_norm == wanted:
            rank = 0
            alias_priority = 0
        elif stem_norm in aliases:
            rank = 1
            alias_priority = aliases.index(stem_norm)
        elif wanted in tokens_norm:
            rank = 2
            alias_priority = 0
        elif any(alias in tokens_norm for alias in aliases):
            rank = 3
            alias_priority = min(
                aliases.index(alias)
                for alias in aliases
                if alias in tokens_norm
            )
        else:
            continue

        verification_rank = (
            0 if record.get("gloss_status") == "verified" else 1
        )

        candidates.append((
            verification_rank,
            rank,
            alias_priority,
            len(tokens),
            len(record.get("drive_path") or ""),
            record,
        ))

    candidates.sort(key=lambda item: item[:5])

    return [item[5] for item in candidates]



def find_video_candidates_for_gloss(gloss):
    """Return ranked video candidates from the SQLite catalogue."""
    wanted = normalize_filename(gloss)

    # Keep alias order: the first alias is the preferred source filename.
    aliases = [
        normalize_filename(alias)
        for alias in GLOSS_FILENAME_ALIASES.get(gloss.upper(), [])
    ]

    records = _cached_video_records(_catalogue_signature())
    candidates = []

    for record in records:
        path = Path(record["local_path"])
        stem_norm = normalize_filename(path.stem)
        tokens = filename_tokens(path.stem)
        tokens_norm = [normalize_filename(token) for token in tokens]

        if stem_norm == wanted:
            rank = 0
            alias_priority = 0
        elif stem_norm in aliases:
            rank = 1
            alias_priority = aliases.index(stem_norm)
        elif wanted in tokens_norm:
            rank = 2
            alias_priority = 0
        elif any(alias in tokens_norm for alias in aliases):
            rank = 3
            alias_priority = min(
                aliases.index(alias)
                for alias in aliases
                if alias in tokens_norm
            )
        else:
            continue

        verification_rank = (
            0 if record.get("gloss_status") == "verified" else 1
        )

        candidates.append((
            verification_rank,
            rank,
            alias_priority,
            len(tokens),
            "sentence_signs" not in str(path).lower(),
            len(str(path)),
            path,
        ))

    candidates.sort(key=lambda item: item[:6])

    return [item[6] for item in candidates]


@st.cache_resource(show_spinner="Indexing sign clips...")
def _cached_clip_index(signature):
    """Build the smart matching index from SQLite video paths."""
    records = _cached_video_records(signature)

    video_paths = [
        Path(record["local_path"])
        for record in records
    ]

    return ClipIndex(
        DATASET_DIR,
        VIDEO_EXTENSIONS,
        video_paths=video_paths,
    )


def load_verified_drive_vocabulary():
    """Load vocabulary terms whose Google Drive signs were manually verified."""
    mapping_path = PROJECT_DIR / "data" / "verified_drive_vocabulary.json"
    try:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        return {
            str(word).strip().lower(): str(item.get("gloss", "")).strip().upper()
            for word, item in data.get("terms", {}).items()
            if isinstance(item, dict) and item.get("gloss")
        }
    except (OSError, ValueError, TypeError):
        return {}


def apply_verified_drive_vocabulary(glosses, report):
    """Promote only manually verified exact words when local matching has no clip."""
    if not report:
        return glosses, report

    verified = load_verified_drive_vocabulary()
    if not verified:
        return glosses, report

    for row in report:
        word = str(row.get("word", "")).strip().lower()
        if word not in verified:
            continue

        if row.get("gloss") and row.get("how") != "fingerspell":
            continue
        gloss = verified[word]
        row.update({
            "gloss": gloss,
            "how": "verified_drive",
            "confidence": 1.0,
            "clips": 1,
            "note": "user-verified Google Drive sign video",
            "review": False,
        })

    # Rebuild in report order so newly verified words stay in sentence order.
    rebuilt = [
        gloss
        for row in report
        for gloss in str(row.get("gloss", "")).split()
    ]
    return rebuilt, report


def analyse_text(text):
    normalized = normalize_text(text)
    if normalized in SENTENCE_MAPPINGS:
        glosses = SENTENCE_MAPPINGS[normalized].copy()
        return glosses, [{"word": g, "gloss": g, "how": "predefined", "confidence": 1.0,
                          "clips": 0, "note": "curated sentence", "review": False} for g in glosses]
    if SMART_MATCHING and DATASET_DIR.exists():
        index = _cached_clip_index(_catalogue_signature())
        if len(index):
            aliases = load_aliases(PROJECT_DIR / "data" / "gloss_aliases.json")
            glosses, report = analyse_sentence(
                text, index, aliases, fingerspell_unknown=False
            )
            return apply_verified_drive_vocabulary(glosses, report)
    return sentence_to_gloss(text), None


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


def resize_keep_aspect(frame, width=WIDTH, height=HEIGHT):
    """Fit a frame into width x height without stretching; pad with black bars."""
    h, w = frame.shape[:2]
    if w == width and h == height:
        return frame
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0, y0 = (width - new_w) // 2, (height - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas



def load_hand_landmarker():
    """Load MediaPipe HandLandmarker in video tracking mode."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_file = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    if not model_file.exists():
        raise FileNotFoundError(f"MediaPipe model missing: {model_file}")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(model_file),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return vision.HandLandmarker.create_from_options(options)


def _refine_hands_with_mediapipe(
    frame, keypoints, scores, hand_model, timestamp_ms
):
    """Track hands across video frames and anchor them to RTMPose wrists."""
    import mediapipe as mp
    from itertools import permutations

    result_points = np.asarray(keypoints, dtype=np.float32).copy()
    result_scores = np.asarray(scores, dtype=np.float32).copy()

    if result_points.ndim != 3 or result_points.shape[1] < 133:
        return result_points, result_scores

    person = _main_person(result_points, result_scores)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = hand_model.detect_for_video(image, int(timestamp_ms))

    if not result.hand_landmarks:
        return result_points, result_scores

    height, width = frame.shape[:2]
    detections = []

    for landmarks in result.hand_landmarks:
        coords = np.array(
            [[lm.x * width, lm.y * height] for lm in landmarks],
            dtype=np.float32,
        )
        detections.append(coords)

    wrists = result_points[person, [9, 10], :2]
    assignments = None
    best_cost = float("inf")

    for slots in permutations([0, 1], len(detections)):
        distances = [
            float(np.linalg.norm(detections[i][0] - wrists[slot]))
            for i, slot in enumerate(slots)
        ]
        if all(d < 180.0 for d in distances):
            cost = sum(distances)
            if cost < best_cost:
                best_cost = cost
                assignments = slots

    if assignments is None:
        return result_points, result_scores

    for i, slot in enumerate(assignments):
        start = 91 if slot == 0 else 112
        coords = detections[i].copy()

        # Preserve hand shape while aligning its wrist with RTMPose.
        coords += wrists[slot] - coords[0]
        coords[:, 0] = np.clip(coords[:, 0], 0, width - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, height - 1)
        coords[0] = wrists[slot]

        result_points[person, start:start + 21, :2] = coords
        result_scores[person, start:start + 21] = 0.75

    return result_points, result_scores



@st.cache_resource
def load_pose_model():
    return Wholebody(mode=POSE_MODE, backend="onnxruntime", device="cpu")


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


def _main_person(keypoints, scores):
    """Index of the main signer when several people are detected: the one with the
    widest, most confident shoulders. Falls back to 0."""
    kp, sc = np.asarray(keypoints), np.asarray(scores)
    if kp.ndim != 3 or len(kp) <= 1:
        return 0
    best, best_value = 0, -1.0
    for i in range(len(kp)):
        if sc[i][5] < BODY_THRESHOLD or sc[i][6] < BODY_THRESHOLD:
            continue
        if not np.isfinite(kp[i][[5, 6]]).all():
            continue
        value = float(np.linalg.norm(kp[i][5] - kp[i][6])) * float(np.mean(sc[i][[5, 6, 7, 8, 9, 10]]))
        if value > best_value:
            best, best_value = i, value
    return best


def stabilize_keypoints(keypoints, scores):
    """
    Normalize the pose to a fixed shoulder anchor while preserving source joint
    geometry. Only apply one shared uniform fit to both arm chains when needed;
    never independently clamp elbows, wrists, or fingers into artificial poses.
    """
    if keypoints is None or scores is None or len(keypoints) == 0:
        return None

    person = _main_person(keypoints, scores)
    points = np.asarray(keypoints[person], dtype=np.float32).copy()
    conf = np.asarray(scores[person], dtype=np.float32).copy()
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
    # Fold the vector so x >= 0: levelling must remove tilt only. Without this,
    # an unmirrored front-facing signer (left shoulder on image right) gives
    # angle ~180 deg and the whole pose is flipped upside down.
    level_vec = shoulder_vec if shoulder_vec[0] >= 0 else -shoulder_vec
    angle = float(np.arctan2(level_vec[1], level_vec[0]))
    c, sn = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[c, -sn], [sn, c]], dtype=np.float32)
    shoulder_mid = (points[5] + points[6]) / 2.0
    base_scale = min(TARGET_SHOULDER_WIDTH / shoulder_width, MAX_POSE_UPSCALE)
    points = ((points - shoulder_mid) @ rotation.T) * base_scale
    points[:, 0] += WIDTH / 2.0
    points[:, 1] += ANCHOR_Y

    left_anchor = np.array([WIDTH / 2.0 - TARGET_SHOULDER_WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)
    right_anchor = np.array([WIDTH / 2.0 + TARGET_SHOULDER_WIDTH / 2.0, ANCHOR_Y], dtype=np.float32)

    # Anchor each arm chain on the side of the image where its shoulder really is,
    # so the output shows what the video shows (mirrored or not).
    if points[5, 0] > points[6, 0]:
        anchor5, anchor6 = right_anchor, left_anchor
    else:
        anchor5, anchor6 = left_anchor, right_anchor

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
            (5, anchor5, [7, 9] + list(range(91, 112))),
            (6, anchor6, [8, 10] + list(range(112, 133))),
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
                    (y, float(delta[1]), 12.0, HEIGHT - 80.0),
                ):
                    if value < lo and d < 0:
                        fit_scale = min(fit_scale, (float(anchor[0] if lo == 28.0 else anchor[1]) - lo) / max(-d, 1e-6))
                    elif value > hi and d > 0:
                        origin_axis = float(anchor[0] if hi == WIDTH - 28.0 else anchor[1])
                        fit_scale = min(fit_scale, (hi - origin_axis) / max(d, 1e-6))

    fit_scale = float(np.clip(fit_scale, 0.45, 1.0))

    # Preserve hand size and finger geometry. Fit only the arm joints,
    # then translate each complete hand by the wrist's movement.
    for shoulder_idx, anchor, elbow_idx, wrist_idx, hand_start in (
        (5, anchor5, 7, 9, 91),
        (6, anchor6, 8, 10, 112),
    ):
        origin = points[shoulder_idx].copy()
        old_wrist = points[wrist_idx].copy()
        hand = points[hand_start:hand_start + 21].copy()

        points[[elbow_idx, wrist_idx]] = (
            anchor + (points[[elbow_idx, wrist_idx]] - origin) * fit_scale
        )

        wrist_shift = points[wrist_idx] - old_wrist
        points[hand_start:hand_start + 21] = hand + wrist_shift

    points[5], points[6] = anchor5, anchor6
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
    half_sw = TARGET_SHOULDER_WIDTH / 2.0
    hip_y = SHOULDER_Y + TORSO_HEIGHT_RATIO * TARGET_SHOULDER_WIDTH
    half_hip = HIP_WIDTH_RATIO * half_sw
    left_shoulder = np.array([WIDTH / 2.0 - half_sw, SHOULDER_Y], dtype=np.float32)
    right_shoulder = np.array([WIDTH / 2.0 + half_sw, SHOULDER_Y], dtype=np.float32)
    left_hip = np.array([WIDTH / 2.0 - half_hip, hip_y], dtype=np.float32)
    right_hip = np.array([WIDTH / 2.0 + half_hip, hip_y], dtype=np.float32)
    # Arms keep the shoulder anchors written by stabilize_keypoints (points[5]/[6]),
    # which may be on either side of the image. Only the hips are fixed here.
    if not (np.isfinite(points[5]).all() and np.isfinite(points[6]).all()):
        points[5], points[6] = left_shoulder, right_shoulder
    points[11], points[12] = left_hip, right_hip

    torso_color = (235, 190, 90)
    # Draw the torso as a clean, fixed outline rather than using noisy pose joints.
    torso_pts = {5: left_shoulder, 6: right_shoulder, 11: left_hip, 12: right_hip}
    for a, b in ((5, 6), (5, 11), (6, 12), (11, 12)):
        p1, p2 = tuple(np.round(torso_pts[a]).astype(int)), tuple(np.round(torso_pts[b]).astype(int))
        cv2.line(canvas, p1, p2, torso_color, 2, cv2.LINE_AA)

    # Arms use confidence and segment-length checks; this rejects common RTMPose
    # outliers that used to create long lines through the torso.
    for a, b in ((5, 7), (7, 9), (6, 8), (8, 10)):
        if scores[a] < BODY_THRESHOLD or scores[b] < BODY_THRESHOLD:
            continue
        pa, pb = points[a], points[b]
        length = float(np.linalg.norm(pb - pa))
        if not np.isfinite(length) or length < 3.0 or length > BODY_MAX_LINE_LENGTH:
            continue
        cv2.line(canvas, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)), ARM_COLOR, 3, cv2.LINE_AA)

    # Keep the simple head circle and neck unchanged, as requested.
    shoulder_mid = (left_shoulder + right_shoulder) / 2.0
    shoulder_width = float(np.linalg.norm(left_shoulder - right_shoulder))
    radius = int(np.clip(shoulder_width * HEAD_RADIUS_RATIO, 30, 54))
    neck_len = float(np.clip(shoulder_width * 0.07, 8, 16))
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
        # Gate: too few confident points, or an implausible size (collapsed blob or
        # scattered noise) -> draw only the wrist dot instead of stray finger bones.
        confident = (hs >= HAND_THRESHOLD) & np.isfinite(hp).all(axis=1)
        hand_ok = int(confident.sum()) >= HAND_MIN_CONFIDENT_POINTS
        if hand_ok:
            cp = hp[confident]
            span = float(np.hypot(np.ptp(cp[:, 0]), np.ptp(cp[:, 1])))
            hand_ok = HAND_MIN_SPAN <= span <= HAND_MAX_SPAN
        if not hand_ok:
            if scores[body_wrist] >= BODY_THRESHOLD and np.isfinite(points[body_wrist]).all():
                cv2.circle(canvas, tuple(np.round(points[body_wrist]).astype(int)), 5, color, -1, cv2.LINE_AA)
            continue
        # Hand size reference = median wrist->finger-base distance. The old reference
        # (palm width, points 5-17) collapses when the palm is edge-on, which made the
        # limits too small and dropped real palm bones, leaving fingers floating.
        base_lengths = [
            float(np.linalg.norm(hp[b] - hp[0])) for b in (5, 9, 13, 17)
            if confident[b] and confident[0]
        ]
        if len(base_lengths) >= 2:
            hand_ref = float(np.median(base_lengths))
        else:
            palm_width = float(np.linalg.norm(hp[5] - hp[17])) if confident[5] and confident[17] else 0.0
            hand_ref = max(palm_width * 1.8, 40.0)
        finger_limit = float(np.clip(hand_ref * 0.9, 30.0, 80.0))   # finger segments are short
        palm_limit = float(np.clip(hand_ref * 1.7, 42.0, 130.0))    # outlier guard only
        thickness = FINGER_THICKNESS_SMALL if hand_ref < SMALL_HAND_REF else FINGER_THICKNESS
        for a, b in HAND_CONNECTIONS:
            if hs[a] < HAND_THRESHOLD or hs[b] < HAND_THRESHOLD:
                continue
            distance = float(np.linalg.norm(hp[a] - hp[b]))
            max_len = palm_limit if a == 0 else finger_limit
            if not np.isfinite(distance) or distance < 1.5 or distance > max_len:
                continue
            p1, p2 = tuple(np.round(hp[a]).astype(int)), tuple(np.round(hp[b]).astype(int))
            if all(-10 <= v[0] < WIDTH + 10 and -10 <= v[1] < HEIGHT + 10 for v in (p1, p2)):
                cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

        # Connect wrist to palm root only when close enough to be anatomically plausible.
        if hs[0] >= HAND_THRESHOLD and scores[body_wrist] >= BODY_THRESHOLD:
            wrist, root = points[body_wrist], hp[0]
            bridge_len = float(np.linalg.norm(root - wrist))
            if 3.0 <= bridge_len <= WRIST_BRIDGE_MAX_LENGTH:
                cv2.line(canvas, tuple(np.round(wrist).astype(int)), tuple(np.round(root).astype(int)), color, thickness, cv2.LINE_AA)

        # Draw visible hand joints and emphasize fingertips.
        fingertip_indices = {4, 8, 12, 16, 20}

        for idx in range(21):
            if hs[idx] < HAND_THRESHOLD or not np.isfinite(hp[idx]).all():
                continue

            px, py = np.round(hp[idx]).astype(int)

            if not (0 <= px < WIDTH and 0 <= py < HEIGHT):
                continue

            if idx == 0:
                # Palm root
                cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)

            elif idx in fingertip_indices:
                # Fingertip highlight
                cv2.circle(canvas, (px, py), 4, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 2, color, -1, cv2.LINE_AA)

            else:
                # Finger and palm joints
                cv2.circle(canvas, (px, py), 2, color, -1, cv2.LINE_AA)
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
            frame = resize_keep_aspect(frame)
            keypoints, scores = model(frame)
            if keypoints is None or scores is None or len(keypoints) == 0:
                motion_values.append(None)
                rest_flags.append(False)
                prev_points = prev_scores = None
            else:
                person = _main_person(keypoints, scores)
                points = keypoints[person].astype(np.float32)
                conf = scores[person]
                if prev_points is None:
                    motion_values.append(None)
                else:
                    motion_values.append(_mean_hand_motion(prev_points, points, prev_scores, conf))
                # Rest = no raised hand. Judged on the highest confident wrist, relative
                # to the shoulders, so one-handed signs (passive arm hanging) still count.
                if conf[5] >= BODY_THRESHOLD and conf[6] >= BODY_THRESHOLD:
                    shoulder_mid = (points[5] + points[6]) / 2.0
                    sw = max(1.0, float(np.linalg.norm(points[5] - points[6])))
                    heights = [
                        float((points[w, 1] - shoulder_mid[1]) / sw)
                        for w in (9, 10) if conf[w] >= BODY_THRESHOLD
                    ]
                    rest_flags.append(bool(heights) and min(heights) >= REST_WRIST_SHOULDER_WIDTHS)
                else:
                    rest_flags.append(False)
                prev_points, prev_scores = points, conf
            total_frames += 1
    finally:
        cap.release()

    start_frame, end_frame = find_action_bounds(motion_values, total_frames, rest_flags)
    return total_frames, start_frame, end_frame, rest_flags



def _fill_short_hand_gaps(pose_frames, max_gap=HAND_GAP_FILL_MAX_FRAMES):
    """Bridge brief per-point hand dropouts (<= max_gap frames) between two confident
    detections of the same point. Longer outages are left untouched, so no finger
    movement is invented where the model saw nothing for a sustained period."""
    n = len(pose_frames)
    if n < 3:
        return pose_frames
    points = [f[0].copy() for f in pose_frames]
    scores = [f[1].copy() for f in pose_frames]
    for idx in range(91, 133):
        i = 0
        while i < n:
            if scores[i][idx] >= HAND_THRESHOLD:
                i += 1
                continue
            j = i
            while j < n and scores[j][idx] < HAND_THRESHOLD:
                j += 1
            same_gloss = i > 0 and j < n and pose_frames[i - 1][2] == pose_frames[j][2]
            no_transition = all(not pose_frames[k][3] for k in range(max(0, i - 1), min(n, j + 1)))
            if same_gloss and no_transition and (j - i) <= max_gap:
                a, b = points[i - 1][idx], points[j][idx]
                if np.isfinite(a).all() and np.isfinite(b).all() and float(np.linalg.norm(b - a)) <= 80.0:
                    fill_score = min(float(scores[i - 1][idx]), float(scores[j][idx]))
                    for k in range(i, j):
                        t = (k - i + 1) / (j - i + 1)
                        points[k][idx] = (1.0 - t) * a + t * b
                        scores[k][idx] = fill_score
            i = j
    return [(points[k], scores[k], pose_frames[k][2], pose_frames[k][3]) for k in range(n)]


def _smooth_pose_sequence(pose_frames, alpha=0.78):
    """Stabilize thumb and little-finger motion while preserving sign changes."""
    if not pose_frames:
        return pose_frames

    output = []
    previous_points = previous_scores = previous_gloss = None

    for points, scores, gloss, is_transition in pose_frames:
        points = points.copy()

        if gloss != previous_gloss or is_transition:
            previous_points = previous_scores = None

        if previous_points is not None:
            # Stabilize the two arm wrists first.
            for idx in (9, 10):
                if scores[idx] >= HAND_THRESHOLD and previous_scores[idx] >= HAND_THRESHOLD:
                    distance = float(np.linalg.norm(points[idx] - previous_points[idx]))
                    if np.isfinite(distance) and distance <= 65.0:
                        points[idx] = (
                            alpha * points[idx]
                            + (1.0 - alpha) * previous_points[idx]
                        )

            for hand_start in (91, 112):
                # MediaPipe hand landmark groups:
                # thumb = 1..4, index = 5..8, middle = 9..12,
                # ring = 13..16, little finger = 17..20.
                for offset in range(1, 21):
                    idx = hand_start + offset

                    if (
                        scores[idx] < HAND_THRESHOLD
                        or previous_scores[idx] < HAND_THRESHOLD
                    ):
                        continue

                    distance = float(
                        np.linalg.norm(points[idx] - previous_points[idx])
                    )

                    # Avoid smoothing across large genuine sign movements.
                    if not np.isfinite(distance) or distance > 65.0:
                        continue

                    if 1 <= offset <= 4:
                        # Stronger thumb stabilization for F.
                        if distance <= 18.0:
                            current_weight = 0.28
                        elif distance <= 40.0:
                            current_weight = 0.42
                        else:
                            current_weight = 0.62

                    elif 17 <= offset <= 20:
                        # Stabilize the complete little finger for S.
                        if distance <= 18.0:
                            current_weight = 0.35
                        elif distance <= 40.0:
                            current_weight = 0.52
                        else:
                            current_weight = 0.70

                    else:
                        # Preserve the previous adaptive smoothing for other fingers.
                        if distance <= 18.0:
                            current_weight = 0.52
                        elif distance <= 40.0:
                            current_weight = 0.68
                        else:
                            current_weight = 0.82

                    points[idx] = (
                        current_weight * points[idx]
                        + (1.0 - current_weight) * previous_points[idx]
                    )

        # Preserve exact connection between each hand wrist and arm wrist.
        points[91] = points[9]
        points[112] = points[10]

        output.append((points, scores, gloss, is_transition))
        previous_points = points.copy()
        previous_scores = scores.copy()
        previous_gloss = gloss

    return output




def _trim_rest_edges(frames, rest_flags, start_index, end_index, min_rest=3, hold=1):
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



def _continuous_bridge(left, right, count=None):
    """Smooth, unconditional blend from the last pose of one sign to the first pose
    of the next. Arms and hands travel directly (no rest pose in between). Hand
    points are blended relative to the wrist so fingers follow the moving arm."""
    if left is None or right is None or (count is not None and count <= 0):
        return []
    lp, ls, lg = left
    rp, rs, rg = right
    if lp.shape != rp.shape:
        return []
    if count is None:
        # Length follows how far the arms must travel: nearly identical poses get a
        # short join instead of a frozen pause; big moves get a longer glide.
        travel = float(np.max(np.linalg.norm(lp[[7, 8, 9, 10]] - rp[[7, 8, 9, 10]], axis=1)))
        count = int(np.clip(round(travel / TRANSITION_PX_PER_FRAME), TRANSITION_MIN_FRAMES, TRANSITION_FRAMES))
    bridge = []
    for j in range(1, count + 1):
        t = j / (count + 1)
        alpha = 0.5 * t + 0.5 * (t * t * (3.0 - 2.0 * t))   # keeps some velocity at the joins
        points = lp.copy()
        scores = np.minimum(ls, rs).astype(np.float32)
        for ids in ([7, 8, 9, 10],):
            points[ids] = (1.0 - alpha) * lp[ids] + alpha * rp[ids]
        for hand_start, wrist in ((91, 9), (112, 10)):
            ids = list(range(hand_start, hand_start + 21))
            l_ok = ls[ids] >= HAND_THRESHOLD
            r_ok = rs[ids] >= HAND_THRESHOLD
            rel_l = lp[ids] - lp[wrist]
            rel_r = rp[ids] - rp[wrist]
            rel_blend = (1.0 - alpha) * rel_l + alpha * rel_r
            rel = np.where((l_ok & r_ok)[:, None], rel_blend,
                           np.where(l_ok[:, None], rel_l, np.where(r_ok[:, None], rel_r, rel_blend)))
            points[ids] = points[wrist] + rel
            scores[ids] = np.where(l_ok & r_ok, np.minimum(ls[ids], rs[ids]),
                                   np.where(l_ok, ls[ids], np.where(r_ok, rs[ids], np.minimum(ls[ids], rs[ids]))))
        bridge.append((points.astype(np.float32), scores.astype(np.float32), lg if alpha < 0.5 else rg, True))
    return bridge


def _ready_arm(shoulder, out):
    """Fixed raised 'ready' arm for one side: elbow bent, forearm up in front of the
    chest (foreshortened in this frontal view), relaxed hand. Returns elbow, wrist,
    and 21 hand points. `out` is +1 if this arm is on the screen-right, else -1."""
    sw = TARGET_SHOULDER_WIDTH
    # Positions are chosen so the whole arm and hand stay OUTSIDE the torso outline
    # (a hand over the torso reads as "stuck in the body"). Upper arm ~0.72 shoulder
    # widths, forearm foreshortened because it points toward the viewer.
    elbow = shoulder + np.array([out * 0.20 * sw, 0.70 * sw], dtype=np.float32)
    wrist = shoulder + np.array([out * 0.12 * sw, 0.50 * sw], dtype=np.float32)
    up = np.array([out * 0.10, -1.0], dtype=np.float32)
    up /= np.linalg.norm(up)
    side = np.array([-up[1], up[0]], dtype=np.float32)
    hand = np.zeros((21, 2), dtype=np.float32)
    hand[0] = wrist
    hand[1:5] = [wrist + up * l * sw + side * (-0.06 * sw) for l in (0.05, 0.09, 0.12, 0.15)]   # thumb
    bases = {5: -0.045, 9: -0.015, 13: 0.015, 17: 0.045}
    lengths = {5: (0.17, 0.25, 0.30, 0.34), 9: (0.18, 0.27, 0.32, 0.36),
               13: (0.17, 0.25, 0.30, 0.33), 17: (0.15, 0.22, 0.26, 0.29)}
    for base, off in bases.items():
        for k, l in enumerate(lengths[base]):
            hand[base + k] = wrist + up * l * sw * 1.0 + side * off * sw
    return elbow.astype(np.float32), wrist.astype(np.float32), hand


def _apply_passive_ready_pose(sequence):
    """Replace a hanging arm by the raised ready pose, eased in and out over a few
    frames. Applied last, so the MP4 and the JSON show the same poses."""
    n = len(sequence)
    if n == 0:
        return sequence
    sw = TARGET_SHOULDER_WIDTH
    kernel = np.ones(READY_BLEND_WINDOW, dtype=np.float32) / READY_BLEND_WINDOW
    weights = {}
    for shoulder, elbow, wrist, hand0 in ((5, 7, 9, 91), (6, 8, 10, 112)):
        raw = np.array([
            1.0 if (seq[1][wrist] < BODY_THRESHOLD
                    or (seq[0][wrist][1] - SHOULDER_Y) / sw >= PASSIVE_HANG_SW) else 0.0
            for seq in sequence
        ], dtype=np.float32)
        pad = READY_BLEND_WINDOW // 2
        smooth = np.convolve(np.pad(raw, pad, mode="edge"), kernel, mode="valid")
        weights[shoulder] = smooth * smooth * (3.0 - 2.0 * smooth)       # ease
    output = []
    for i, (points, scores, gloss, is_transition) in enumerate(sequence):
        points, scores = points.copy(), scores.copy()
        for shoulder, elbow, wrist, hand0 in ((5, 7, 9, 91), (6, 8, 10, 112)):
            w = float(weights[shoulder][i])
            if w <= 0.001:
                continue
            out = 1.0 if points[shoulder][0] > WIDTH / 2.0 else -1.0
            r_elbow, r_wrist, r_hand = _ready_arm(points[shoulder], out)
            src_wrist = points[wrist].copy()
            rel_src = points[hand0:hand0 + 21] - src_wrist
            rel_tpl = r_hand - r_wrist
            # Only blend with the source hand if the model actually saw it; blending
            # with scattered low-confidence points collapses the hand to a dot.
            src_hand_ok = int((scores[hand0:hand0 + 21] >= HAND_THRESHOLD).sum()) >= HAND_MIN_CONFIDENT_POINTS
            points[elbow] = (1.0 - w) * points[elbow] + w * r_elbow
            points[wrist] = (1.0 - w) * src_wrist + w * r_wrist
            rel = (1.0 - w) * rel_src + w * rel_tpl if src_hand_ok else rel_tpl
            points[hand0:hand0 + 21] = points[wrist] + rel
            if w >= 0.35:
                scores[[elbow, wrist]] = np.maximum(scores[[elbow, wrist]], 0.9)
            if w >= 0.35 or not src_hand_ok:
                scores[hand0:hand0 + 21] = np.maximum(scores[hand0:hand0 + 21], 0.9)
        output.append((points, scores, gloss, is_transition))
    return output


def _resample_clip(frames, indices, source_fps, target_fps=OUTPUT_FPS):
    """Resample a clip's pose frames to target_fps using real timestamps. Points are
    blended only where both neighbouring frames are confident; across detection gaps
    longer than 3 source frames the nearest frame is held instead of blended."""
    n = len(frames)
    if n < 2 or not source_fps or source_fps <= 0 or abs(source_fps - target_fps) < 0.5:
        return frames
    times = np.asarray(indices, dtype=np.float64) / float(source_fps)
    out = []
    for t in np.arange(times[0], times[-1] + 1e-9, 1.0 / target_fps):
        j = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, n - 2))
        gap = float(times[j + 1] - times[j])
        a = 0.0 if gap <= 0 else float(np.clip((t - times[j]) / gap, 0.0, 1.0))
        if gap > 3.0 / source_fps:
            a = 0.0 if a < 0.5 else 1.0
        p0, s0, gloss, flag = frames[j]
        p1, s1, _, _ = frames[j + 1]
        if a <= 1e-6:
            out.append((p0, s0, gloss, flag))
            continue
        if a >= 1.0 - 1e-6:
            out.append((p1, s1, gloss, flag))
            continue
        ok = (s0 >= HAND_THRESHOLD) & (s1 >= HAND_THRESHOLD)
        nearest_p, nearest_s = (p0, s0) if a < 0.5 else (p1, s1)
        points = np.where(ok[:, None], (1.0 - a) * p0 + a * p1, nearest_p).astype(np.float32)
        scores = np.where(ok, np.minimum(s0, s1), nearest_s).astype(np.float32)
        out.append((points, scores, gloss, flag))
    return out


def _reencode_h264(path):
    """Re-encode OpenCV's MPEG-4 Part 2 output to H.264 so the downloaded file plays on
    phones and in browsers. Returns True on success; otherwise the original is kept."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    temp = path.with_name(path.stem + "_h264.mp4")
    command = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except Exception:
        return False
    if result.returncode == 0 and temp.exists() and temp.stat().st_size > 0:
        temp.replace(path)
        return True
    if temp.exists():
        temp.unlink()
    return False


def process_gloss_sequence(gloss_items, clip_paths, progress_bar, status):
    """
    Render all source clips, trim sustained hands-down lead-in/tail, and add
    short pose-space transitions between clips. This avoids a visible reset
    between words when the source clips contain neutral resting frames.
    """
    model = load_pose_model()
    hand_model = load_hand_landmarker()
    if OUTPUT_VIDEO.exists():
        OUTPUT_VIDEO.unlink()

    records = []
    rendered_clips = []
    total_clips = len(gloss_items)
    hand_timestamp_ms = 0
    output_fps = 20.0

    for clip_index, gloss in enumerate(gloss_items):
        original_path = Path(clip_paths[gloss])
        path = original_path

        # Normalize only selected clips that OpenCV cannot decode reliably.
        # This single entry point covers Drive downloads, local files and uploads.
        if prepare_video_for_pose is None:
            raise RuntimeError(
                "Video preprocessing module is unavailable. "
                "Ensure src/video_preprocessor.py exists in the project."
            )
        status.write(f"Checking video compatibility for **{gloss}**...")
        path, preprocessing_action = prepare_video_for_pose(original_path)
        if preprocessing_action == "normalized":
            status.write(
                f"Normalized **{gloss}** automatically; the original video was preserved."
            )
        elif preprocessing_action == "cache":
            status.write(f"Reusing normalized cache for **{gloss}**.")

                # Preserve every frame of alphabet signs A-Z.
        if gloss.upper() in set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            cap_check = cv2.VideoCapture(str(path))
            total_source_frames = int(cap_check.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_check.release()

            action_start_frame = 0
            action_end_frame = total_source_frames
            rest_flags = [False] * total_source_frames
        else:
            total_source_frames, action_start_frame, action_end_frame, rest_flags = scan_clip_motion(
                path, model, status, gloss
            )
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for {gloss}: {path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps <= 0:
            source_fps = 25.0
        hand_frame_interval_ms = max(1, int(round(1000.0 / source_fps)))
        output_fps = max(5.0, OUTPUT_FPS * PLAYBACK_SPEED)

        # Use motion-aware boundaries calculated during the initial source scan.
        start_frame = max(0, min(action_start_frame, total_source_frames))
        end_frame = max(start_frame, min(action_end_frame, total_source_frames))

        # Preserve the complete clip if the detected range is too short.
        if end_frame - start_frame < ACTION_MIN_CLIP_FRAMES:
            start_frame, end_frame = 0, total_source_frames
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
            frame = resize_keep_aspect(frame)
            keypoints, scores = model(frame)
            if keypoints is not None and scores is not None and len(keypoints):
                keypoints, scores = _refine_hands_with_mediapipe(
                    frame, keypoints, scores, hand_model, hand_timestamp_ms
                )

            if keypoints is not None and scores is not None and len(keypoints):
                stabilized = stabilize_keypoints(keypoints, scores)
                if stabilized is not None:
                    points, pose_scores = stabilized
                    clip_pose_frames.append(
                        (points.astype(np.float32), pose_scores.astype(np.float32), gloss, False)
                    )
                    clip_source_indices.append(frame_index)
            hand_timestamp_ms += hand_frame_interval_ms
            frame_index += 1
            progress_bar.progress(
                min((clip_index + (frame_index - start_frame) / max(1, end_frame - start_frame)) / total_clips, 0.92)
            )

        cap.release()
        if not clip_pose_frames:
            raise RuntimeError(f"No valid body poses detected in source clip for {gloss}: {path}")


        clip_pose_frames = _fill_short_hand_gaps(clip_pose_frames)
        clip_pose_frames = _smooth_pose_sequence(clip_pose_frames)
        clip_pose_frames = _resample_clip(clip_pose_frames, clip_source_indices, source_fps)
        rendered_clips.append(clip_pose_frames)

    # Build one continuous pose sequence.
    # Do not blend alphabet signs into each other.
    sequence = []

    for clip_index, clip_frames in enumerate(rendered_clips):
        if sequence and clip_frames:
            left_points, left_scores, left_gloss, _ = sequence[-1]
            right_points, right_scores, right_gloss, _ = clip_frames[0]

            is_alphabet_transition = (
                len(str(left_gloss).strip()) == 1
                and str(left_gloss).strip().upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                and len(str(right_gloss).strip()) == 1
                and str(right_gloss).strip().upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            )

            if not is_alphabet_transition:
                bridge_fn = (
                    _continuous_bridge
                    if CONTINUOUS_SIGNING
                    else _interpolate_pose_frames
                )

                sequence.extend(
                    bridge_fn(
                        (left_points, left_scores, left_gloss),
                        (right_points, right_scores, right_gloss),
                        count=None if CONTINUOUS_SIGNING else 2,
                    )
                )

        sequence.extend(clip_frames)

    # No synthetic lead-in: the animation starts with the first real source pose.
    if PASSIVE_HAND_READY_POSE:
        sequence = _apply_passive_ready_pose(sequence)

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

    if not _reencode_h264(OUTPUT_VIDEO):
        status.write(
            "FFmpeg was not available, so the MP4 stays in OpenCV's format; some phones "
            "and browsers may not play the downloaded file. Install FFmpeg to fix this."
        )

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
    "from matching dictionary sign clips. The renderer keeps the torso and hip line fixed, omits legs, preserves source arm/hand geometry, lets you choose the source clip for each gloss, and joins the signs into one continuous performance, with no resting pose between signs. All sign movement comes from the selected source clips; only the short transitions between signs are interpolated."
)
st.caption(
    "Review the generated ISL gloss sequence and verify each selected source video "
    "before generating the skeleton animation."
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
        glosses, report = analyse_text(user_text)
        st.session_state["gloss"] = glosses
        st.session_state["analysed_gloss"] = list(glosses)
        st.session_state["match_report"] = report
        st.session_state["analysed"] = True
        if not SMART_MATCHING:
            st.warning("Smart word matching is unavailable (" + SMART_IMPORT_ERROR +
                       "). Copy the src/ folder next to app.py. Using the simple matcher.")

if st.session_state.get("analysed", False):
    st.subheader("ISL gloss sequence")
    edited = st.text_input(
        "Edit gloss sequence (separate items with spaces)",
        value=" ".join(st.session_state["gloss"]),
    )
    gloss_items = [x.upper().strip() for x in edited.split() if x.strip()]
    st.session_state["gloss"] = gloss_items
    st.write("Sequence: " + " → ".join(gloss_items))

    report = st.session_state.get("match_report")
    if report and gloss_items == st.session_state.get("analysed_gloss"):
        left_out = [r["word"] for r in report if r["how"] == "missing"]
        if left_out:
            st.warning("No clip found for: " + ", ".join(left_out) + " (left out of the sequence).")
        suggested = [r for r in report if r["how"] == "suggestion"]
        if suggested:
            st.warning(
                "Some words have possible matches only. They were NOT added automatically. "
                "Review the suggestions below and edit the gloss sequence only when you confirm the sign."
            )
        icons = {"exact": "✓", "alias": "✓", "lemma": "✓", "phrase": "✓", "predefined": "✓",
                 "verified_drive": "✓", "suggestion": "⚠", "fingerspell": "⚠",
                 "missing": "✗", "dropped": "·", "skipped": "·"}
        with st.expander("How each word was matched", expanded=any(r["review"] for r in report)):
            st.dataframe(
                [{"": icons.get(r["how"], "?"), "Word": r["word"], "Clip": r["gloss"] or "—",
                  "Matched by": r["how"],
                  "Suggestions (verify)": ", ".join(r.get("alternatives", [])) or "—",
                  "Note": r["note"]} for r in report],
                use_container_width=True, hide_index=True,
            )
            st.caption("✓ exact/verified mapping  ·  ⚠ suggestion only — not added to the gloss sequence until you edit it  ·  "
                       "✗ no clip found  ·  · dropped because the word is treated as a function word")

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
            local_candidates = find_video_candidates_for_gloss(gloss)
            drive_candidates = find_drive_video_candidates_for_gloss(gloss)

            selected_path = None

            # Ask the intelligent selector to compare both sources.
            default_selection = None

            if select_best_source is not None:
                default_selection = select_best_source(
                    gloss=gloss,
                    local_candidates=local_candidates,
                    drive_candidates=drive_candidates,
                    aliases=GLOSS_FILENAME_ALIASES.get(gloss.upper(), []),
                )

            source_options = []

            if local_candidates:
                source_options.append("Local dataset")

            if drive_candidates:
                source_options.append("Google Drive")

            if source_options:

                # Use the intelligent selection as the initial UI default.
                if default_selection is not None:
                    default_source = default_selection["source"]
                else:
                    default_source = source_options[0]

                source_key = f"video_source_{gloss}"

                selected_source = st.selectbox(
                    f"Video source for {gloss}",
                    options=source_options,
                    index=source_options.index(default_source),
                    key=source_key,
                )

                if default_selection is not None:
                    st.caption(
                        f"Automatic recommendation: "
                        f"{default_selection['reason']}."
                    )
                else:
                    st.warning(
                        "No exact filename or approved alias was found. "
                        "Please inspect the available candidates manually."
                    )

                if selected_source == "Local dataset":

                    local_default_index = 0

                    if (
                        default_selection is not None
                        and default_selection["source"] == "Local dataset"
                    ):
                        try:
                            local_default_index = local_candidates.index(
                                default_selection["candidate"]
                            )
                        except ValueError:
                            local_default_index = 0

                    selected_path = st.selectbox(
                        f"Local source clip for {gloss}",
                        options=local_candidates,
                        index=local_default_index,
                        format_func=lambda p: str(
                            p.relative_to(PROJECT_DIR)
                        ),
                        key=f"local_video_{gloss}",
                    )

                elif selected_source == "Google Drive":

                    drive_default_index = 0

                    if (
                        default_selection is not None
                        and default_selection["source"] == "Google Drive"
                    ):
                        try:
                            drive_default_index = drive_candidates.index(
                                default_selection["candidate"]
                            )
                        except ValueError:
                            drive_default_index = 0

                    selected_record = st.selectbox(
                        f"Google Drive source clip for {gloss}",
                        options=drive_candidates,
                        index=drive_default_index,
                        format_func=lambda record: (
                            f"{record['filename']} — "
                            f"{record.get('drive_path') or 'Google Drive'}"
                        ),
                        key=f"drive_video_{gloss}",
                    )

                    if selected_record.get("gloss_status") != "verified":
                        st.warning(
                            f"{selected_record['filename']} is not "
                            "linguistically verified. Please inspect the "
                            "original sign before relying on it."
                        )

                    if download_drive_video is None:
                        st.error(
                            "Google Drive downloader is unavailable."
                        )
                    else:
                        try:
                            with st.spinner(
                                f"Retrieving {selected_record['filename']} "
                                "from Google Drive..."
                            ):
                                selected_path = download_drive_video(
                                    file_id=selected_record["drive_file_id"],
                                    filename=selected_record["filename"],
                                    expected_size=selected_record.get(
                                        "file_size_bytes"
                                    ),
                                )

                            st.success(
                                f"Google Drive video ready: "
                                f"{selected_record['filename']}"
                            )

                        except Exception as exc:
                            st.error(
                                f"Could not retrieve Drive video: {exc}"
                            )

                candidate_count = (
                    len(local_candidates)
                    if selected_source == "Local dataset"
                    else len(drive_candidates)
                )

                if candidate_count > 1:
                    st.caption(
                        f"{candidate_count} matching candidates found. "
                        "Check the selected video to confirm that it "
                        "contains the intended ISL gesture."
                    )

            uploaded = st.file_uploader(
                f"Or upload the correct source clip for {gloss}",
                type=["mp4", "mov", "avi", "mkv"],
                key=f"upload_source_{gloss}",
                help=(
                    "An uploaded clip overrides the existing selection "
                    "for this gloss."
                ),
            )

            # Manual upload always takes priority.
            if uploaded is not None:
                safe_name = re.sub(
                    r"[^A-Za-z0-9_.-]+",
                    "_",
                    Path(uploaded.name).name,
                )

                upload_path = upload_dir / f"{gloss}_{safe_name}"
                uploaded_bytes = uploaded.getvalue()

                if (
                    not upload_path.exists()
                    or upload_path.stat().st_size != len(uploaded_bytes)
                ):
                    upload_path.write_bytes(uploaded_bytes)

                selected_path = upload_path

            if selected_path is None:
                missing.append(gloss)

                st.error(
                    f"No usable video found for **{gloss}**. "
                    "Choose a source or upload a video."
                )

            else:
                selected_path = Path(selected_path)
                clip_paths[gloss] = selected_path
                if selected_path.name == "A.mp4":
                    st.video("output/alphabet_playback_test/A_h264.mp4")
                else:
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
        if st.button("▶ Preview / Play", width="stretch"):
            try:
                make_speed_preview(OUTPUT_VIDEO, speed)
                st.session_state["preview_ready"] = True
                st.session_state["preview_speed"] = speed
            except Exception as exc:
                st.error(f"Could not create preview: {exc}")
                st.session_state["preview_ready"] = False

    with download_col:
        # Use Streamlit's native download control. Unlike st.link_button(),
        # this starts a file download without opening a new browser tab.
        # The generated MP4 is checked before reading, and on_click="ignore"
        # prevents an unnecessary app rerun when the download starts.
        if OUTPUT_VIDEO.is_file() and OUTPUT_VIDEO.stat().st_size > 0:
            video_size = OUTPUT_VIDEO.stat().st_size
            st.download_button(
                "⬇ Download MP4",
                data=OUTPUT_VIDEO.read_bytes(),
                file_name="isl_skeleton_animation.mp4",
                mime="video/mp4",
                on_click="ignore",
                width="stretch",
            )
            st.caption(f"File size: {video_size / (1024 * 1024):.2f} MB")
        else:
            st.warning("The generated MP4 is missing or empty. Generate the video again.")

    if st.session_state.get("preview_ready", False):
        preview_path = OUTPUT_DIR / "preview_speed.mp4"
        if preview_path.is_file() and preview_path.stat().st_size > 0:
            # Pass the file path directly instead of loading another bytes copy.
            st.video(str(preview_path), format="video/mp4")
            st.caption(
                f"Preview speed: {st.session_state.get('preview_speed', speed):g}×. "
                "The preview is embedded above; no download is required."
            )

    st.caption(f"Keypoint JSON saved at: {OUTPUT_JSON.relative_to(PROJECT_DIR)}")