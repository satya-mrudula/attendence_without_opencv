"""
Real-time face recognition using InsightFace embeddings
with improved matching logic (adaptive threshold + margin check).
"""

import cv2
import numpy as np
from src.utils import (
    get_face_app,
    load_embeddings,
)


# ==========================
# 🔥 IMPROVED MATCH FUNCTION
# ==========================
def recognize_face(embedding: np.ndarray, known_embeddings: np.ndarray, known_labels: list):
    """
    Enhanced recognition logic:
    - Adaptive threshold
    - Top-2 margin check
    - Debug score output
    """

    if known_embeddings is None or len(known_embeddings) == 0:
        return "Unknown", 0.0

    # Vectorized cosine similarity
    dot_products = np.dot(known_embeddings, embedding)
    norms = np.linalg.norm(known_embeddings, axis=1) * np.linalg.norm(embedding)
    norms = np.where(norms == 0, 1e-10, norms)
    similarities = dot_products / norms

    # Best match
    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    # Top-2 scores (for margin check)
    sorted_scores = np.sort(similarities)[::-1]
    top1 = sorted_scores[0]
    top2 = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    # 🔥 Adaptive threshold
    if len(known_embeddings) > 50:
        threshold = 0.40
    else:
        threshold = 0.35

    # 🔥 Margin (confidence gap)
    margin = top1 - top2

    # Decision logic
    if best_score >= threshold and margin > 0.05:
        return known_labels[best_idx], best_score

    return "Unknown", best_score


# ==========================
# 🎥 MAIN RECOGNITION LOOP
# ==========================
def run_recognition():
    """
    Start webcam, detect faces, match against saved embeddings,
    and display bounding boxes with names + confidence scores.
    """

    known_embeddings, known_labels = load_embeddings()

    if known_embeddings is None:
        print("[ERROR] No embeddings found. Train the model first.")
        return

    print(f"[INFO] Loaded {len(known_embeddings)} embeddings")

    app = get_face_app()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Starting recognition (press 'q' to quit)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = app.get(frame)

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)

            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            embedding = face.normed_embedding

            label, score = recognize_face(
                embedding,
                known_embeddings,
                known_labels
            )

            # 🔥 DEBUG OUTPUT
            print(f"[DEBUG] {label} → similarity: {score:.3f}")

            # Color logic
            if label == "Unknown":
                color = (0, 0, 255)  # red
            else:
                color = (0, 255, 0)  # green

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label text
            text = f"{label} ({score:.2f})"

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Recognition stopped.")


# ==========================
# 🚀 ENTRY POINT
# ==========================
if __name__ == "__main__":
    run_recognition()