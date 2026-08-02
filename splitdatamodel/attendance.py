"""
Attendance module: recognises faces and marks attendance
in a daily CSV file.

Every recognition event appends a NEW row so the full history
(arrival, departure, return) is preserved.  The status toggles:
  - No prior entry   → Present  (arrived)
  - Last was Present → Absent   (left)
  - Last was Absent  → Present  (returned)

New helper `export_attendance_to_excel` writes today's CSV to an
Excel (.xlsx) file on the Desktop.
"""

import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import (
    get_face_app,
    load_embeddings,
    ATTENDANCE_DIR,
    ensure_dirs,
)
from src.recognize import recognize_face


# ─── CSV helpers ────────────────────────────────────────────────

def _get_csv_path() -> str:
    """Return the attendance CSV path for today."""
    today = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")


def _load_or_create_df(csv_path: str) -> pd.DataFrame:
    """Load existing CSV or create a fresh DataFrame."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Handle legacy CSVs that don't have a Status column
        if "Status" not in df.columns:
            df["Status"] = "Present"
            df.to_csv(csv_path, index=False)
        return df
    return pd.DataFrame(columns=["Name", "Time", "Date", "Status"])


def _get_last_status(df: pd.DataFrame, name: str) -> str | None:
    """Return the most recent status for *name*, or None if unseen."""
    person_rows = df[df["Name"] == name]
    if person_rows.empty:
        return None
    return person_rows.iloc[-1]["Status"]


# ─── Core attendance logic ──────────────────────────────────────

def mark_attendance(name: str, csv_path: str) -> str:
    """
    Append a new attendance row, toggling the status:
      - No prior entry   → 'Present'
      - Last was Present  → 'Absent'
      - Last was Absent   → 'Present'

    Returns the new status string.
    """
    df = _load_or_create_df(csv_path)
    now = datetime.now()

    last_status = _get_last_status(df, name)

    if last_status is None or last_status == "Absent":
        new_status = "Present"
    else:
        new_status = "Absent"

    new_row = pd.DataFrame([{
        "Name": name,
        "Time": now.strftime("%H:%M:%S"),
        "Date": now.strftime("%Y-%m-%d"),
        "Status": new_status,
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(csv_path, index=False)
    return new_status


# ─── Excel export ───────────────────────────────────────────────

def export_attendance_to_excel():
    """
    Export today's attendance CSV to an Excel (.xlsx) file.
    The file is saved in the attendance/ directory.
    """
    ensure_dirs()
    csv_path = _get_csv_path()
    df = _load_or_create_df(csv_path)

    if df.empty:
        print("[INFO] No attendance records for today.")
        return

    today = datetime.now().strftime("%Y-%m-%d")
    xlsx_path = os.path.join(ATTENDANCE_DIR, f"attendance_{today}.xlsx")

    # Write to Excel with formatting
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Attendance")

        # Auto-fit column widths
        ws = writer.sheets["Attendance"]
        for col_idx, col_name in enumerate(df.columns, 1):
            max_len = max(
                len(str(col_name)),
                df[col_name].astype(str).str.len().max()
            ) + 2
            ws.column_dimensions[chr(64 + col_idx)].width = max_len

    print(f"[SUCCESS] Excel file saved to: {xlsx_path}")
    print(f"[INFO] Total records: {len(df)}")

    # Quick summary
    unique_names = df["Name"].unique()
    for name in sorted(unique_names):
        rows = df[df["Name"] == name]
        last = rows.iloc[-1]["Status"]
        count = len(rows)
        print(f"  {name}: {last} ({count} event{'s' if count > 1 else ''})")


# ─── Webcam attendance session ──────────────────────────────────

def run_attendance():
    """
    Start webcam-based attendance session.
    Each recognition toggles the status and appends a new row.
    Press 'q' to quit.
    """
    ensure_dirs()

    known_embeddings, known_labels = load_embeddings()
    if known_embeddings is None:
        print("[ERROR] No embeddings found. Train the model first.")
        return

    app = get_face_app()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    csv_path = _get_csv_path()

    # Track current status per person: name → "Present" | "Absent"
    name_status = {}

    # Pre-load from today's CSV (use the LAST row per person)
    df = _load_or_create_df(csv_path)
    for name in df["Name"].unique():
        name_status[name] = _get_last_status(df, name)

    # Cooldown tracker: avoid rapid-fire toggling.
    # Once a person is toggled, ignore them for N seconds.
    COOLDOWN_SECONDS = 30
    last_toggle_time = {}  # name → datetime

    print("[INFO] Attendance session started. Press 'q' to quit.")
    print(f"[INFO] Cooldown between toggles: {COOLDOWN_SECONDS}s per person.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = app.get(frame)
        now = datetime.now()

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            embedding = face.normed_embedding
            label, score = recognize_face(embedding, known_embeddings, known_labels)

            if label != "Unknown":
                # Check cooldown
                last_time = last_toggle_time.get(label)
                can_toggle = (
                    last_time is None
                    or (now - last_time).total_seconds() >= COOLDOWN_SECONDS
                )

                if can_toggle:
                    new_status = mark_attendance(label, csv_path)
                    name_status[label] = new_status
                    last_toggle_time[label] = now

                    action = {
                        ("Present",): "arrived",
                        ("Absent",): "left",
                    }.get((new_status,), new_status)

                    prev = _get_prev_label(name_status.get(label))
                    print(
                        f"[ATTENDANCE] {label} → {new_status} "
                        f"at {now.strftime('%H:%M:%S')}"
                    )

            # Visual feedback
            if label != "Unknown":
                current = name_status.get(label, "Marking...")
                if current == "Present":
                    colour = (0, 255, 0)   # green
                    status = "Present"
                elif current == "Absent":
                    colour = (0, 0, 255)   # red
                    status = "Absent"
                else:
                    colour = (255, 165, 0)  # orange
                    status = "Marking..."
            else:
                colour = (0, 0, 255)
                status = "Unknown"

            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            text = f"{label} - {status} ({score:.2f})"
            cv2.putText(
                frame, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
            )

        # Show attendance count on frame
        present_count = sum(1 for s in name_status.values() if s == "Present")
        absent_count = sum(1 for s in name_status.values() if s == "Absent")
        cv2.putText(
            frame,
            f"Present: {present_count}  Absent: {absent_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    present_count = sum(1 for s in name_status.values() if s == "Present")
    absent_count = sum(1 for s in name_status.values() if s == "Absent")
    print(f"[INFO] Session ended. CSV saved to {csv_path}")
    print(f"[INFO] Present: {present_count}, Absent: {absent_count}")


def _get_prev_label(status):
    """Helper for logging."""
    return status or "new"


if __name__ == "__main__":
    run_attendance()
