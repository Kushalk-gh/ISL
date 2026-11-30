# ISL Text-to-Skeleton

An Indian Sign Language (ISL) text-to-skeleton generation prototype that converts input text into a sequence of sign glosses and uses available sign-video and pose information to generate a visual 2D skeleton representation.

The project combines text processing, vocabulary-based sign matching, pose estimation, and skeleton rendering in a Streamlit application. It is an academic prototype intended for experimentation and demonstration, not a complete or production-ready ISL translation system.

## Project Overview

Communication between deaf and hearing individuals can be challenging when a shared sign language is not available. This project explores a technology-assisted approach to representing text through sign-language-related visual output.

The application accepts a text sentence, processes it into a sequence of glosses, searches for corresponding sign-video resources, and generates a skeleton-based visual representation using pose estimation and rendering components.

The quality and completeness of the generated output depend on the available vocabulary, sign-video dataset, and pose-estimation results.

## Objectives

- Develop a text-processing pipeline for converting input sentences into sign gloss sequences.
- Match processed glosses against the available ISL vocabulary and sign-video resources.
- Support dataset-based sign-video retrieval.
- Extract body and hand pose information from available video resources.
- Generate a 2D skeleton visualization from pose information.
- Provide a simple interface for analysing text and previewing generated output.
- Support vocabulary review and dataset-health inspection through auxiliary tools.

## Key Features

### Text processing and gloss generation

- Accepts sentence input through a Streamlit interface.
- Performs text normalization and tokenization.
- Uses vocabulary information, matching rules, and aliases to identify available glosses.
- Reports words for which a matching sign resource is unavailable rather than silently inventing a sign.

### Sign-resource matching

- Searches the available sign-video resources for corresponding glosses.
- Includes dataset-loading and source-selection components.
- Contains optional Google Drive integration modules for configured external resources.

### Pose estimation

- Uses RTMLib's Wholebody pose-estimation interface.
- Uses ONNX Runtime as the inference backend with CPU execution in the current application configuration.
- Supports body and hand-related landmark processing.
- Includes a MediaPipe-based hand-landmark refinement path when the required dependency and model are available.

### Skeleton generation

- Processes pose information for visualization.
- Renders a 2D skeleton representation.
- Produces generated video and keypoint output files.

### Supporting tools

- Streamlit-based vocabulary review interface.
- Dataset-health scanner for inspecting dataset resources.
- Automated tests for selected text-to-gloss matching and source-selection components.

## System Architecture

The application follows a modular processing pipeline:

```text
                User Input
                    |
                    v
             Streamlit Interface
                    |
                    v
             Text Processing
                    |
                    v
          Gloss Sequence Generation
                    |
                    v
          Vocabulary / Source Matching
                    |
                    v
           Sign Video Resources
                    |
                    v
             Video Processing
                    |
                    v
              Pose Extraction
                    |
                    v
            Skeleton Rendering
                    |
                    v
          Generated Skeleton Output
```

The main application coordinates the workflow, while individual modules handle text processing, resource selection, video preparation, pose extraction, and rendering.

## Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Numerical processing | NumPy |
| Video processing | OpenCV |
| Pose estimation | RTMLib |
| Inference runtime | ONNX Runtime |
| Hand landmark processing | MediaPipe (additional dependency) |
| Language resources | NLTK (optional/recommended) |
| Database | SQLite |
| Video encoding and processing | FFmpeg |
| Testing | pytest |
| Version control | Git and GitHub |

The project requirements specify Python 3.11. Use the project's `requirements.txt` as the dependency reference. The application also contains a MediaPipe-based hand-processing path, but MediaPipe is not declared in that requirements file and must be installed separately if that functionality is required.

## Project Structure

```text
ISL-Text-to-Skeleton/
│
├── app.py
├── requirements.txt
├── README.md
├── START_HERE.md
│
├── src/
│   ├── catalogue.py
│   ├── dataset_loader.py
│   ├── google_drive_downloader.py
│   ├── google_drive_importer.py
│   ├── intelligent_source_selector.py
│   ├── pose_extractor.py
│   ├── sign_mapper.py
│   ├── skeleton_renderer.py
│   ├── text_processor.py
│   └── video_preprocessor.py
│
├── tools/
│   ├── isl_vocabulary_review.py
│   └── dataset_health_scanner.py
│
├── database/
│   ├── isl_catalog.db
│   └── schema.sql
│
├── models/
│   └── hand_landmarker.task
│
├── tests/
│   ├── test_intelligent_source_selector.py
│   └── test_sign_mapper.py
│
├── dataset/
│
└── output/
```

The structure above is a simplified overview of the main project components. Additional scripts and curated dataset evidence files are maintained in their respective directories.

## Requirements

- Ubuntu or another compatible operating system.
- Python 3.11 as specified by the project setup documentation.
- Git.
- FFmpeg.
- Python dependencies listed in `requirements.txt`.
- Sign-video dataset resources required by the application.
- The active SQLite catalogue included in the repository.
- MediaPipe installed separately if the MediaPipe hand-landmark functionality is required.

The project uses `opencv-contrib-python` for OpenCV functionality. Do not install `opencv-python` alongside it, because both packages provide the `cv2` module.

## Installation and Setup

### 1. Clone the repository

The repository is hosted on GitHub. Access to the private repository requires an authenticated GitHub account with permission to access it.

```bash
git clone https://github.com/Kushalk-gh/ISL.git
cd ISL
```

### 2. Install system dependencies

On Ubuntu:

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip git ffmpeg
```

### 3. Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

### 4. Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

MediaPipe is not included in `requirements.txt`. If the hand-landmark refinement functionality is required, install a MediaPipe version compatible with the project's Python environment separately.

### 5. Download NLTK resources

NLTK is an optional but recommended dependency for the language-resource functionality.

```bash
python -m nltk.downloader wordnet omw-1.4
```

### 6. Verify required project resources

The repository includes the active SQLite catalogue and the MediaPipe hand-landmarker model file:

```text
database/isl_catalog.db
models/hand_landmarker.task
```

The sign-video dataset is maintained separately from the Git repository. Obtain the required dataset resources and configure their expected locations before attempting a complete generation workflow.

Google Drive integration is also optional and requires the appropriate configuration and credentials. Credentials and tokens must not be committed to the repository.

Refer to [START_HERE.md](START_HERE.md) for the project startup procedure and environment-specific instructions.

## Running the Application

Activate the project virtual environment before running the commands.

### Main application

```bash
python -m streamlit run app.py --server.port 8501
```

Open:

```text
http://localhost:8501
```

The main interface allows users to enter text, analyse the sentence, inspect the resulting gloss sequence, and preview or download generated skeleton output when the required resources are available.

### Vocabulary review tool

```bash
python -m streamlit run tools/isl_vocabulary_review.py --server.port 8502
```

Open:

```text
http://localhost:8502
```

This tool provides a separate interface for reviewing vocabulary-related information.

### Dataset health scanner

To inspect the scanner's available commands:

```bash
python tools/dataset_health_scanner.py --help
```

## Generated Outputs

The main application uses the following output paths:

```text
output/
├── generated_skeleton.mp4
└── generated_keypoints.json
```

- `generated_skeleton.mp4` contains the generated skeleton video.
- `generated_keypoints.json` contains the corresponding generated keypoint data.

Output files are generated locally when the application runs. They are not a substitute for the source dataset or the original sign videos.

## Database

The project uses SQLite for its vocabulary catalogue.

Important files:

- `database/isl_catalog.db` — active SQLite catalogue.
- `database/schema.sql` — database schema definition.

The active catalogue is included in the repository. Historical database snapshots and backup files should not be confused with the active database.

## Testing

The project includes tests for selected components, including:

- Intelligent source selection.
- Sign mapping.

Run the available test suite from the project root with the virtual environment activated:

```bash
python -m pytest tests -q
```

Some tests may be skipped or require additional resources depending on the local environment and available data.

The presence of test files does not by itself establish that the complete application workflow has passed testing. Test results should be recorded from an actual run in the configured environment.

## Dataset and External Resources

The application depends on sign-video resources for matching glosses and generating visual output.

The raw sign-video dataset is maintained outside the Git repository because of its size and storage requirements. A fresh Git clone therefore does not necessarily contain all resources needed for a complete generation workflow.

The project also includes Google Drive downloader and importer modules. These can be used when the required external configuration and access credentials are available.

Do not commit:

- Private credentials or access tokens.
- Local environment files containing secrets.
- Virtual environments.
- Raw video collections.
- Large backup archives.
- Generated temporary output.
- Private external-service configuration.

## Current Limitations

This project is an academic prototype and has the following limitations:

1. **Vocabulary coverage:** The available gloss vocabulary limits which words and expressions can be represented.
2. **Translation coverage:** Gloss generation does not establish complete ISL translation or full coverage of ISL grammar and linguistic structure.
3. **Dataset dependency:** Output quality and availability depend on the sign-video resources present and correctly configured.
4. **Pose-estimation quality:** Landmark extraction can be affected by video resolution, lighting, camera angle, occlusion, motion, and subject visibility.
5. **Hand landmark processing:** Hand refinement depends on the availability of the required MediaPipe dependency and model resources.
6. **Skeleton representation:** The application generates a 2D skeleton visualization; it should not be interpreted as a complete 3D human-motion reconstruction.
7. **External integrations:** Google Drive functionality requires valid configuration and access permissions.
8. **Prototype status:** The system is intended for academic demonstration and further evaluation, not as a production-ready or certified ISL translation solution.

## Future Scope

Potential areas for further research and development include:

- Expanding and validating the ISL vocabulary dataset.
- Improving sentence-to-gloss processing and linguistic coverage.
- Improving sign-video matching and resource selection.
- Evaluating pose-estimation performance under varied recording conditions.
- Improving hand landmark extraction and skeleton visualization.
- Expanding automated testing and evaluation with appropriately curated datasets.
- Improving documentation and reproducibility of the setup process.

These are possible future improvements, not claims about features already implemented.

## Documentation

- [Startup Guide](START_HERE.md)
- [Project Tree](PROJECT_TREE.txt)

Additional implementation and dataset documentation is available in the repository's documentation and evidence files.

## Project Status

**Status:** Academic prototype.

The project demonstrates a modular approach to text processing, vocabulary-based gloss matching, pose extraction, and 2D skeleton visualization. Its functionality depends on the configured runtime environment and the availability of the required dataset and model resources.

The system should be evaluated within these documented limitations. No unverified accuracy, translation-completeness, or production-readiness claims are made.
