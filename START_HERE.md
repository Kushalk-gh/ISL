# ISL Text-to-Skeleton — Startup Guide

This guide explains how to set up and run the ISL Text-to-Skeleton project on Ubuntu.

## 1. Project overview

The application converts entered text into an ISL-oriented gloss sequence, finds corresponding sign-video clips, processes selected video using pose estimation and hand tracking, and generates a skeleton-rendered video.

Main technologies:
- Python 3.11
- Streamlit
- OpenCV
- RTMLib and ONNX Runtime (RTMPose inference)
- MediaPipe Hand Landmarker
- FFmpeg
- SQLite

This is a project prototype. Its output depends on the available sign-video vocabulary and the quality of the source clips. It should not be considered a complete or fluent ISL translation system.

## 2. Prerequisites

Use Ubuntu or a compatible Linux environment.

Install:
- Python 3.11
- Python virtual-environment support
- Git
- FFmpeg

Example Ubuntu commands:

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip git ffmpeg
```

Check the installations:

```bash
python3.11 --version
git --version
ffmpeg -version
```

## 3. Get the project

Clone the repository:

```bash
git clone -b backup/pre-hand-rendering-2026-11-13 \
  https://github.com/Kushalk-gh/ISL.git
cd ISL
```

The GitHub repository is private. The authenticated GitHub account must have repository access.

If the project is already present locally, open its project directory instead of cloning it again.

## 4. Create and activate a virtual environment

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Upgrade pip and install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the recommended NLTK WordNet data:

```bash
python -m nltk.downloader wordnet omw-1.4
```

The project uses `opencv-contrib-python`. Do not install `opencv-python` alongside it because both packages provide the `cv2` module.

FFmpeg is a system dependency and must be installed separately using the Ubuntu package manager.

## 5. Check required project files

The following files are important:

| Path | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `database/isl_catalog.db` | Active SQLite catalogue |
| `database/schema.sql` | Database schema |
| `models/hand_landmarker.task` | MediaPipe hand-landmark model |
| `src/` | Application processing and matching modules |
| `tools/` | Dataset and vocabulary utilities |

Check that the main files exist:

```bash
test -f app.py && echo "Main application found"
test -f database/isl_catalog.db && echo "Database found"
test -f models/hand_landmarker.task && echo "Hand model found"
```

The application also needs access to its sign-video source clips. Keep the required dataset files in the locations expected by the application or configure the supported source/import workflow. The raw video dataset is maintained separately from the GitHub source repository.

If Google Drive import is used, configure the required access credentials through the application's supported configuration process. Never commit credentials, `.env` secrets, or token files to GitHub.

## 6. Run the main application

Activate the virtual environment and run:

```bash
source .venv/bin/activate
python -m streamlit run app.py --server.port 8501
```

Open the application in a browser:

http://localhost:8501

Stop the application with `Ctrl+C`.

## 7. Run the vocabulary review utility

The separate vocabulary review utility can be started with:

```bash
python -m streamlit run tools/isl_vocabulary_review.py --server.port 8502
```

Open:

http://localhost:8502

Stop it with `Ctrl+C`.

## 8. Run tests

Run the project tests:

```bash
python -m pytest tests -q
```

Some tests may be skipped when their optional data or external resources are unavailable. Review the test output rather than treating skipped tests as failures.

## 9. Useful maintenance utilities

Dataset health scanner:

```bash
python tools/dataset_health_scanner.py --help
```

Other scripts under `tools/` support alphabet segmentation, extraction, boundary review, and validation. Check each script's help or usage instructions before running it.

Generated videos, frame images, scan reports, and intermediate processing files are stored under `output/`. These are generated artifacts and are not all required to launch the main application.

## 10. Troubleshooting

**Missing Python module**

Activate the virtual environment and reinstall dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**FFmpeg not found**

```bash
sudo apt install ffmpeg
ffmpeg -version
```

**MediaPipe model missing**

Verify that this file exists:

```bash
ls -lh models/hand_landmarker.task
```

**Database missing**

Verify the active database:

```bash
ls -lh database/isl_catalog.db
```

Do not replace the active database with an old backup unless you intentionally want to restore an earlier catalogue state.

**No sign clips found**

Check that the required source-video dataset is available and that its configured paths match the project setup. The GitHub repository does not contain the complete raw video dataset.

## 11. Important repository and data notes

- Do not commit `.env`, credentials, access tokens, or virtual environments.
- Raw videos and ZIP archives are maintained separately from GitHub.
- Historical database snapshots and local backups are not the active database.
- Generated output is maintained separately; only selected project metadata is tracked.
- Preserve the active database and the MediaPipe model when preparing a working copy.
- Keep the project repository and its external dataset backups synchronized when making important changes.

