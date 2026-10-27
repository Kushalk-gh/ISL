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
TARGET_SHOULDER_WIDTH = 180.0
ANCHOR_X, ANCHOR_Y = WIDTH / 2, 165.0
PLAYBACK_SPEED = 0.8
BODY_THRESHOLD = 0.25
HAND_THRESHOLD = 0.22
HAND_MAX_LINE_LENGTH = 65.0
BODY_MAX_LINE_LENGTH = 230.0
WRIST_BRIDGE_MAX_LENGTH = 100.0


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


def normalize_filename(name):
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def find_video_for_gloss(gloss):
    wanted = normalize_filename(gloss)
    matches = []
    if not DATASET_DIR.exists():
        return None

    for path in DATASET_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if normalize_filename(path.stem) == wanted:
            matches.append(path)

    matches.sort(key=lambda p: ("sentence_signs" not in str(p).lower(), len(str(p))))
    return matches[0] if matches else None


@st.cache_resource
def load_pose_model():
    return Wholebody(mode="lightweight", backend="onnxruntime", device="cpu")


# RTMW whole-body layout: body 0-16, feet 17-22, face 23-90,
# left hand 91-111, right hand 112-132.
# Upper-body-only connections. Hip, leg, knee, ankle and foot lines
# are intentionally excluded from the animation.
BODY_CONNECTIONS = [
    (5, 6),                 # Shoulder line
    (5, 7), (7, 9),         # Left shoulder -> elbow -> wrist
    (6, 8), (8, 10),        # Right shoulder -> elbow -> wrist
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def stabilize_keypoints(keypoints, scores):
    """Keep shoulder midpoint and shoulder width consistent on screen."""
    points = keypoints[0].astype(np.float32).copy()
    conf = scores[0]
    if conf[5] < BODY_THRESHOLD or conf[6] < BODY_THRESHOLD:
        return None

    shoulder_mid = (points[5] + points[6]) / 2.0
    shoulder_width = float(np.linalg.norm(points[5] - points[6]))
    if not np.isfinite(shoulder_width) or shoulder_width < 10:
        return None

    # Normalize every frame to a fixed shoulder width and anchor.
    scale = float(np.clip(TARGET_SHOULDER_WIDTH / shoulder_width, 0.35, 3.0))
    points = (points - shoulder_mid) * scale
    points[:, 0] += ANCHOR_X
    points[:, 1] += ANCHOR_Y
    return points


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
    """Draw body, head outline, hands, and wrist bridges."""
    for a, b in BODY_CONNECTIONS:
        draw_valid_line(canvas, points, scores, a, b,
                        (255, 190, 60), BODY_MAX_LINE_LENGTH)

    # Draw only visible upper-body joints. No hips, legs, knees,
    # ankles or feet are rendered.
    connected_body = set()
    for a, b in BODY_CONNECTIONS:
        distance = float(np.linalg.norm(points[a] - points[b]))
        if (scores[a] >= BODY_THRESHOLD and scores[b] >= BODY_THRESHOLD
                and 1 <= distance <= BODY_MAX_LINE_LENGTH):
            connected_body.update((a, b))
    for i in connected_body:
        x, y = np.round(points[i]).astype(int)
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            cv2.circle(canvas, (x, y), 3, (255, 190, 60), -1, cv2.LINE_AA)

    # Head: outline only, no facial dots.
    face_points = points[23:91]
    face_scores = scores[23:91]
    valid_face = face_points[face_scores >= BODY_THRESHOLD]
    if len(valid_face) >= 8:
        x1, y1 = np.min(valid_face, axis=0).astype(int)
        x2, y2 = np.max(valid_face, axis=0).astype(int)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        ax, ay = max(8, (x2 - x1) // 2), max(12, (y2 - y1) // 2)
        cv2.ellipse(canvas, (cx, cy), (ax, ay), 0, 0, 360,
                    (235, 235, 235), 2, cv2.LINE_AA)

        # Restore the missing neck line.
        if scores[5] >= BODY_THRESHOLD and scores[6] >= BODY_THRESHOLD:
            shoulder_mid = ((points[5] + points[6]) / 2).astype(int)
            neck_start = (cx, cy + ay - 2)
            if np.linalg.norm(np.array(neck_start) - shoulder_mid) < 150:
                cv2.line(canvas, neck_start, tuple(shoulder_mid),
                         (220, 220, 220), 2, cv2.LINE_AA)

    # Finger connections use a slightly lower threshold than the torso.
    for start, body_wrist, color in (
        (91, 9, (80, 230, 120)),
        (112, 10, (80, 150, 255)),
    ):
        hp = points[start:start + 21]
        hs = scores[start:start + 21]
        connected = set()

        for a, b in HAND_CONNECTIONS:
            if hs[a] < HAND_THRESHOLD or hs[b] < HAND_THRESHOLD:
                continue
            if draw_valid_line(canvas, hp, hs, a, b, color,
                               HAND_MAX_LINE_LENGTH, HAND_THRESHOLD):
                connected.update((a, b))

        # Join the hand root to the corresponding wrist when plausible.
        if hs[0] >= HAND_THRESHOLD and scores[body_wrist] >= BODY_THRESHOLD:
            bridge_len = float(np.linalg.norm(hp[0] - points[body_wrist]))
            if 3 <= bridge_len <= WRIST_BRIDGE_MAX_LENGTH:
                p1 = tuple(np.round(points[body_wrist]).astype(int))
                p2 = tuple(np.round(hp[0]).astype(int))
                cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)

        for i in connected:
            x, y = np.round(hp[i]).astype(int)
            if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                cv2.circle(canvas, (x, y), 2, color, -1, cv2.LINE_AA)

    return canvas


def process_gloss_sequence(gloss_items, clip_paths, progress_bar, status):
    model = load_pose_model()
    if OUTPUT_VIDEO.exists():
        OUTPUT_VIDEO.unlink()

    writer = None
    records = []
    frames_written = 0
    total_clips = len(gloss_items)

    try:
        for clip_index, gloss in enumerate(gloss_items):
            path = clip_paths[gloss]
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video for {gloss}: {path}")

            source_fps = cap.get(cv2.CAP_PROP_FPS)
            if not source_fps or source_fps <= 0:
                source_fps = 25.0
            output_fps = max(5.0, source_fps * PLAYBACK_SPEED)

            if writer is None:
                writer = cv2.VideoWriter(
                    str(OUTPUT_VIDEO),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (WIDTH, HEIGHT),
                )
                if not writer.isOpened():
                    cap.release()
                    raise RuntimeError("Could not create MP4. Check OpenCV codec support.")

            status.write(f"Processing sign {clip_index + 1}/{total_clips}: **{gloss}**")
            clip_frames = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.resize(frame, (WIDTH, HEIGHT))
                keypoints, scores = model(frame)

                canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                if keypoints is not None and scores is not None and len(keypoints):
                    points = stabilize_keypoints(keypoints, scores)
                    if points is not None:
                        canvas = draw_skeleton(canvas, points, scores[0])

                        records.append({
                            "gloss": gloss,
                            "source_video": str(path.relative_to(PROJECT_DIR)),
                            "frame": clip_frames,
                            "keypoints_stabilized": points.tolist(),
                            "scores": scores[0].tolist(),
                        })

                writer.write(canvas)
                clip_frames += 1
                frames_written += 1
                progress_bar.progress(
                    min((clip_index + min(clip_frames / 500, 0.99)) / total_clips, 0.99)
                )

            cap.release()
            if clip_frames == 0:
                raise RuntimeError(f"No readable frames in {path}")

    finally:
        if writer is not None:
            writer.release()

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(records, f)

    progress_bar.progress(1.0)
    return frames_written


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
    "from the matching dictionary sign clips."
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
    for gloss in gloss_items:
        path = find_video_for_gloss(gloss)
        if path is None:
            missing.append(gloss)
        else:
            clip_paths[gloss] = path

    missing_unique = list(dict.fromkeys(missing))
    if clip_paths:
        with st.expander("Matching videos found", expanded=True):
            for gloss in dict.fromkeys(gloss_items):
                if gloss in clip_paths:
                    st.write(f"✅ **{gloss}** — `{clip_paths[gloss].relative_to(PROJECT_DIR)}`")

    if missing_unique:
        st.error("Missing video clips: " + ", ".join(missing_unique))
        st.caption(
            "Add the missing videos under dataset/ and ensure each filename matches "
            "the gloss, e.g. ME.mp4 or GREEN.mp4. Audio files are not accepted."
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
        options=[0.5, 0.75, 0.8, 1.0, 1.25, 1.5, 2.0],
        value=0.8,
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
