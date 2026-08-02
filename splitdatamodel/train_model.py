"""
Train (embed) step: extract 512-d ArcFace embeddings from all
captured face images and save them to models/embeddings.pkl.
"""

import os
import cv2
import numpy as np
from src.utils import (
    get_face_app,
    save_embeddings,
    DATASET_DIR,
    ensure_dirs,
    list_registered_people,
)


def train_model():
    """
    Walk through dataset/<person>/ folders, extract face embeddings,
    and persist them as a pickle file.
    """
    ensure_dirs()
    app = get_face_app()

    people = list_registered_people()
    if not people:
        print("[ERROR] No dataset folders found. Capture images first.")
        return

    all_embeddings = []
    all_labels = []

    for person_name in people:
        person_dir = os.path.join(DATASET_DIR, person_name)
        image_files = [
            f
            for f in os.listdir(person_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if not image_files:
            print(f"[WARN] No images found for '{person_name}', skipping.")
            continue

        print(f"[INFO] Processing '{person_name}' ({len(image_files)} images) ...")
        embedded_count = 0

        for img_file in image_files:
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            faces = app.get(img)
            if len(faces) == 0:
                # If InsightFace can't detect a face in the cropped image,
                # skip it silently.
                continue

            # Take the best (largest) face
            face = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            )
            embedding = face.normed_embedding  # 512-d normalised vector
            all_embeddings.append(embedding)
            all_labels.append(person_name)
            embedded_count += 1

        print(f"       -> {embedded_count} embeddings extracted for '{person_name}'.")

    if not all_embeddings:
        print("[ERROR] No embeddings could be extracted. Check your images.")
        return

    save_embeddings(all_embeddings, all_labels)
    print(f"[INFO] Training complete. Total embeddings: {len(all_embeddings)}")


if __name__ == "__main__":
    train_model()
