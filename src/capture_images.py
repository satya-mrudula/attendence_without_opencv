"""
Capture face images for a person using InsightFace detection.
Saves 30 cropped face images to dataset/<person_name>/.
"""

import os
import cv2
import numpy as np
from src.utils import get_face_app, DATASET_DIR, ensure_dirs


NUM_IMAGES = 30


def capture_images(person_name: str):
    """
    Open webcam, detect faces with InsightFace, crop and save
    NUM_IMAGES face images for the given person.
    """
    ensure_dirs()

    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    app = get_face_app()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    count = 0
    print(f"[INFO] Capturing {NUM_IMAGES} face images for '{person_name}'.")
    print("[INFO] Press 'q' to quit early.")

    while count < NUM_IMAGES:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        # Detect faces
        faces = app.get(frame)

        if len(faces) == 0:
            cv2.putText(
                frame,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        else:
            # Use the largest detected face
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            x1, y1, x2, y2 = face.bbox.astype(int)

            # Clamp to frame boundaries
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # Crop and save
            cropped = frame[y1:y2, x1:x2]
            if cropped.size > 0:
                img_path = os.path.join(person_dir, f"{person_name}_{count:03d}.jpg")
                cv2.imwrite(img_path, cropped)
                count += 1

            # Draw bounding box on display frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Captured: {count}/{NUM_IMAGES}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Capture Faces", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Capture interrupted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Saved {count} images to {person_dir}")


if __name__ == "__main__":
    name = input("Enter person name: ").strip()
    if name:
        capture_images(name)
    else:
        print("[ERROR] Name cannot be empty.")
