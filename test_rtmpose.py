
import cv2
import numpy as np
from pathlib import Path
from rtmlib import Wholebody

# ==========================================
# PROJECT PATHS
# ==========================================

BASE = Path(__file__).resolve().parent
ALPHABET_DIR = BASE / "dataset" / "alphabets"
OUTPUT = BASE / "output" / "rtmpose_alphabet_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Test the main A-letter clip
video_path = ALPHABET_DIR / "A.mp4"

if not video_path.exists():
    raise FileNotFoundError(f"Alphabet clip not found: {video_path}")

print("Test video:", video_path)

# ==========================================
# READ VIDEO FRAME
# ==========================================

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open alphabet video")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print("Total frames:", total_frames)
print("FPS:", fps)

cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Cannot read video frame")

print("Frame dimensions:", frame.shape)

# ==========================================
# INITIALIZE RTMPOSE
# ==========================================

print("\nLoading RTMPose Wholebody model...")

model = Wholebody(
    mode="balanced",
    backend="onnxruntime",
    device="cpu"
)

print("Model loaded. Running inference...")

# ==========================================
# POSE ESTIMATION
# ==========================================

keypoints, scores = model(frame)

keypoints = np.asarray(keypoints)
scores = np.asarray(scores)

print("\n========== RTMPOSE RESULTS ==========")
print("Keypoints shape:", keypoints.shape)
print("Scores shape:", scores.shape)

# ==========================================
# KEYPOINT CONFIDENCE ANALYSIS
# ==========================================

points = keypoints.reshape(-1, 2)
confidences = scores.reshape(-1)

print("\nBODY KEYPOINTS (0-16):",
      np.sum(confidences[0:17] >= 0.30))

print("LEFT HAND KEYPOINTS (91-111):",
      np.sum(confidences[91:112] >= 0.30))

print("RIGHT HAND KEYPOINTS (112-132):",
      np.sum(confidences[112:133] >= 0.30))

print("TOTAL CONFIDENT KEYPOINTS:",
      np.sum(confidences >= 0.30))

# Save raw keypoints
np.savez_compressed(
    OUTPUT / "A_first_pose.npz",
    keypoints=keypoints,
    scores=scores
)

# ==========================================
# VISUALIZE DETECTED KEYPOINTS
# ==========================================

preview = frame.copy()

for (x, y), confidence in zip(points, confidences):

    if confidence >= 0.30:
        cv2.circle(
            preview,
            (int(x), int(y)),
            3,
            (0, 255, 0),
            -1
        )

cv2.imwrite(
    str(OUTPUT / "A_first_pose_preview.jpg"),
    preview
)

print("\nSaved keypoints:", OUTPUT / "A_first_pose.npz")
print("Saved preview:", OUTPUT / "A_first_pose_preview.jpg")

print("\nRTMPose test completed successfully.")
