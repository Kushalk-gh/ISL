import cv2
from pathlib import Path
from rtmlib import Wholebody, draw_skeleton

video_path = Path("dataset/videos/Accelerated.mp4")
output_path = Path("output/rtmpose_test.jpg")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

cap = cv2.VideoCapture(str(video_path))
success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("Could not read the first video frame.")

height, width = frame.shape[:2]
new_width = 960
new_height = int(height * new_width / width)
frame = cv2.resize(frame, (new_width, new_height))

print("Loading whole-body RTMPose model...")

model = Wholebody(
    mode="lightweight",
    backend="onnxruntime",
    device="cpu"
)

print("Detecting keypoints...")
keypoints, scores = model(frame)

print("Keypoints shape:", keypoints.shape)
print("Scores shape:", scores.shape)

result = draw_skeleton(
    frame.copy(),
    keypoints,
    scores,
    openpose_skeleton=False,
    kpt_thr=0.3
)

output_path.parent.mkdir(parents=True, exist_ok=True)

if not cv2.imwrite(str(output_path), result):
    raise RuntimeError("Could not save the skeleton preview.")

print("SUCCESS! Saved:", output_path)

