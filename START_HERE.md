# ISL Text-to-Skeleton — Startup Guide

This guide explains how to configure and run the ISL Text-to-Skeleton project on Ubuntu/Linux and Windows using Python 3.11.

## 1. Project overview

The application accepts text, processes it into an ISL-oriented gloss sequence, searches for corresponding sign-video resources, processes available video using pose-estimation components, and generates a 2D skeleton visualization.

Main technologies:

- Python 3.11
- Streamlit
- OpenCV (`opencv-contrib-python`)
- RTMLib and ONNX Runtime
- MediaPipe Hand Landmarker (additional dependency)
- FFmpeg
- SQLite
- NLTK (optional/recommended language resources)

This is an academic project prototype. Its output depends on vocabulary coverage, available sign-video resources, and pose-estimation quality. It is not a complete or fluent ISL translation system.

## 2. Prerequisites

### Ubuntu/Linux

Required:

- Python 3.11
- Python virtual-environment support
- Git
- FFmpeg

Install the system dependencies:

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

### Windows

Required:

- Windows 10 or Windows 11
- Python 3.11
- Git for Windows
- FFmpeg installed and available through PATH

Verify the installations in PowerShell:

```powershell
py -3.11 --version
git --version
ffmpeg -version
```

If a command is not recognized, install the corresponding software and reopen PowerShell.

## 3. Get the project

The GitHub repository is private. The authenticated GitHub account must have repository access.

Clone the current project audit branch:

```bash
git clone -b audit/project-docs-dataset-2026-11-27 https://github.com/Kushalk-gh/ISL.git
cd ISL
```

If the project is already available locally, open its existing project directory instead of cloning it again.

The audit branch is separate from `main` and has not been merged into it. Use the branch containing the project version you intend to run.

## 4. Create and activate a virtual environment

### Ubuntu/Linux

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks virtual-environment activation because of its execution policy, use the following command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, use the virtual environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

## 5. Install Python dependencies

Activate the virtual environment first.

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

The project uses `opencv-contrib-python`. Do not install `opencv-python` alongside it because both packages provide the `cv2` module.

### MediaPipe dependency

The application contains MediaPipe-based hand-landmark processing, but MediaPipe is not declared in `requirements.txt`.

If hand-landmark functionality is required, install a MediaPipe version compatible with the project's Python environment. The compatible version and complete hand-processing workflow must be verified separately before treating this dependency as fully configured.

The model file is:

```text
models/hand_landmarker.task
```

### NLTK resources

NLTK is an optional/recommended language-resource dependency.

If NLTK is installed, download the recommended WordNet resources:

```bash
python -m nltk.downloader wordnet omw-1.4
```

### FFmpeg

FFmpeg is a system dependency, not a Python package.

On Ubuntu:

```bash
sudo apt install ffmpeg
```

On Windows, install FFmpeg and ensure its executable directory is included in the system PATH.

Verify:

```bash
ffmpeg -version
```

## 6. Check required project files and resources

Important project files:

| Path | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependency list |
| `database/isl_catalog.db` | Active SQLite catalogue |
| `database/schema.sql` | Database schema |
| `models/hand_landmarker.task` | MediaPipe hand-landmarker model |
| `src/` | Processing, matching and rendering modules |
| `tools/` | Dataset and vocabulary utilities |
| `tests/` | Automated test files |

### Ubuntu/Linux resource check

```bash
test -f app.py && echo "Main application found"
test -f database/isl_catalog.db && echo "Database found"
test -f models/hand_landmarker.task && echo "Hand model found"
```

### Windows PowerShell resource check

```powershell
Test-Path app.py
Test-Path database/isl_catalog.db
Test-Path models/hand_landmarker.task
```

The active SQLite catalogue and hand-landmarker model are included in the repository version documented by this guide.

### Sign-video dataset

The raw sign-video dataset is maintained separately from the GitHub source repository.

A successful Git clone does not guarantee that all sign-video resources are available locally. Obtain the required dataset files from the approved project storage location and configure their paths as expected by the application.

If Google Drive import is used, configure the required access credentials through the supported configuration process.

Never commit credentials, access tokens, private `.env` files or authentication tokens to GitHub.

## 7. Run the main application

Activate the virtual environment before running the application.

### Ubuntu/Linux

```bash
source .venv/bin/activate
python -m streamlit run app.py --server.port 8501
```

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.port 8501
```

Open the application:

http://localhost:8501

The main interface allows users to enter text, analyse a sentence, inspect the generated gloss sequence, and preview or download skeleton output when the required resources are available.

Stop the application using `Ctrl+C`.

## 8. Run the vocabulary review utility

The project includes a separate vocabulary review interface.

### Ubuntu/Linux

```bash
source .venv/bin/activate
python -m streamlit run tools/isl_vocabulary_review.py --server.port 8502
```

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run tools/isl_vocabulary_review.py --server.port 8502
```

Open:

http://localhost:8502

Stop the utility using `Ctrl+C`.

## 9. Run tests

Activate the project virtual environment before running tests.

```bash
python -m pytest tests -q
```

Some tests may be skipped when optional data or external resources are unavailable.

Review the actual pytest output. Do not treat skipped tests as passed tests, and do not claim that the entire application workflow has been verified solely because individual unit tests pass.

## 10. Useful maintenance utilities

### Dataset health scanner

Display available scanner commands:

```bash
python tools/dataset_health_scanner.py --help
```

Other scripts under `tools/` support alphabet extraction, segmentation, boundary review and validation. Check each script's usage instructions before running it.

### Generated output

Generated videos, keypoint files, scan reports and intermediate processing files are maintained under:

```text
output/
```

The main application uses these output paths:

```text
output/generated_skeleton.mp4
output/generated_keypoints.json
```

These are generated artifacts and are not required to be present before launching the application.

## 11. Database information

The project uses SQLite for its vocabulary catalogue.

Important files:

```text
database/
├── isl_catalog.db
└── schema.sql
```

- `isl_catalog.db` is the active catalogue.
- `schema.sql` describes the database schema.
- Historical database snapshots and backup files are not the active database.

Do not replace the active database with an old backup unless intentionally restoring an earlier catalogue state.

## 12. Troubleshooting

### Python command not found

Check Python 3.11:

Ubuntu:

```bash
python3.11 --version
```

Windows PowerShell:

```powershell
py -3.11 --version
```

### Missing Python module

Activate the project virtual environment and reinstall the declared dependencies:

```bash
python -m pip install -r requirements.txt
```

If the missing module is MediaPipe, remember that it is not declared in `requirements.txt` and must be handled separately.

### FFmpeg not found

Ubuntu:

```bash
sudo apt install ffmpeg
ffmpeg -version
```

Windows: verify that FFmpeg is installed and its executable directory is included in PATH. Reopen the terminal after changing PATH.

### MediaPipe model missing

Verify the model file:

Ubuntu:

```bash
ls -lh models/hand_landmarker.task
```

Windows PowerShell:

```powershell
Get-Item models/hand_landmarker.task
```

### Database missing

Ubuntu:

```bash
ls -lh database/isl_catalog.db
```

Windows PowerShell:

```powershell
Get-Item database/isl_catalog.db
```

Do not replace the active database with an old backup without checking the intended catalogue state.

### No sign clips found

Check that the required source-video dataset is available and that its configured paths match the application setup.

The raw video dataset is not included in the GitHub source repository.

### PowerShell virtual-environment activation blocked

For the current PowerShell session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 13. Important repository and data notes

- Do not commit `.env` files containing secrets, credentials or access tokens.
- Do not commit virtual environments.
- Raw sign videos and large ZIP archives are maintained separately from GitHub.
- Historical database snapshots and local backups are not the active database.
- Generated output is maintained separately; only selected project metadata is tracked.
- Preserve the active SQLite database and the hand-landmarker model when preparing a working copy.
- Keep the project repository and its external dataset backups synchronized when making important changes.
- The application is an academic prototype; its output should be evaluated within the documented vocabulary, dataset and pose-estimation limitations.

## 14. Project documentation

Refer to the following files for additional project information:

- `README.md` — project overview, architecture, features, setup and limitations.
- `PROJECT_TREE.txt` — project structure overview.
- `pending task.md` — remaining documentation, verification and submission tasks.

Complete the pending verification tasks before describing the project as fully tested or submission-ready.
