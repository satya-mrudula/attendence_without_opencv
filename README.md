# Face Attendance System V2

A face recognition-based attendance system using **InsightFace (ArcFace)** for high-accuracy face detection and 512-dimensional embedding extraction.

## Features

- **Face Capture** — Register new persons by capturing 30 cropped face images via webcam.
- **Embedding Training** — Extract ArcFace 512-d embeddings and persist them as a pickle file.
- **Real-time Recognition** — Match faces against stored embeddings using cosine similarity (threshold = 0.5).
- **Attendance Logging** — One CSV per day, duplicate-free entries per session.
- **CPU-only** — Runs entirely on CPU (`ctx_id = -1`, `CPUExecutionProvider`).

## Project Structure

```
face_attendance_v2/
├── dataset/              # Cropped face images per person
├── models/               # embeddings.pkl
├── attendance/           # Daily CSV files
├── src/
│   ├── __init__.py
│   ├── capture_images.py # Webcam capture + face crop
│   ├── train_model.py    # Embedding extraction
│   ├── recognize.py      # Cosine similarity matching
│   ├── attendance.py     # Attendance logging
│   └── utils.py          # Shared helpers & constants
├── app.py                # CLI entry point
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
cd face_attendance_v2
pip install -r requirements.txt
```

> **Note:** On first run, InsightFace will download the `buffalo_l` model (~300 MB).

### 2. Run the application

```bash
python app.py
```

### 3. Workflow

1. **Option 1 — Capture Images**: Enter a person's name; the webcam opens and saves 30 cropped face images.
2. **Option 2 — Train Model**: Extracts ArcFace embeddings from all captured images and saves to `models/embeddings.pkl`.
3. **Option 3 — Start Attendance**: Opens the webcam, recognises faces, and logs attendance to `attendance/attendance_YYYY-MM-DD.csv`.

## Technical Details

| Component       | Technology                              |
|----------------|-----------------------------------------|
| Face Detection  | InsightFace `buffalo_l` (RetinaFace)   |
| Embeddings      | ArcFace 512-d normalised vectors       |
| Matching        | Cosine similarity (threshold ≥ 0.5)    |
| Runtime         | ONNX Runtime (CPU)                     |
| Camera          | OpenCV `VideoCapture`                  |

## Requirements

- Python 3.8+
- Webcam
- See `requirements.txt` for Python packages

## Constraints

- No `dlib` or `face_recognition` library usage
- CPU-only inference (`ctx_id = -1`)
- Modular, clean codebase
