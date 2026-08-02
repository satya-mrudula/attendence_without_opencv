"""
Utility functions for face attendance system.
Includes cosine similarity, embedding I/O, and InsightFace model loader.
"""

import os
import pickle
import numpy as np
import insightface
from insightface.app import FaceAnalysis


# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
ATTENDANCE_DIR = os.path.join(PROJECT_ROOT, "attendance")
EMBEDDINGS_PATH = os.path.join(MODELS_DIR, "embeddings.pkl")

# Recognition threshold (cosine similarity)
SIMILARITY_THRESHOLD = 0.5


def ensure_dirs():
    """Create required directories if they don't exist."""
    for d in [DATASET_DIR, MODELS_DIR, ATTENDANCE_DIR]:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# InsightFace model singleton
# ---------------------------------------------------------------------------
_face_app = None


def get_face_app(det_size=(640, 640)):
    """
    Return a shared FaceAnalysis instance (buffalo_l model).
    Runs on CPU (ctx_id = -1).
    """
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=-1, det_size=det_size)
    return _face_app


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    a = a.flatten()
    b = b.flatten()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Embedding I/O
# ---------------------------------------------------------------------------
def save_embeddings(embeddings: list, labels: list, path: str = None):
    """Save embeddings and labels to a pickle file."""
    if path is None:
        path = EMBEDDINGS_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {"embeddings": np.array(embeddings), "labels": labels}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"[INFO] Saved {len(labels)} embeddings to {path}")


def load_embeddings(path: str = None):
    """
    Load embeddings and labels from a pickle file.
    Returns (embeddings_array, labels_list) or (None, None) if not found.
    """
    if path is None:
        path = EMBEDDINGS_PATH
    if not os.path.exists(path):
        print(f"[WARN] Embeddings file not found: {path}")
        return None, None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["embeddings"], data["labels"]


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------
def list_registered_people():
    """Return a sorted list of person names that have dataset folders."""
    if not os.path.isdir(DATASET_DIR):
        return []
    return sorted(
        [
            d
            for d in os.listdir(DATASET_DIR)
            if os.path.isdir(os.path.join(DATASET_DIR, d))
        ]
    )
