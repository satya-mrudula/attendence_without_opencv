"""
Face Attendance V2 — CLI entry point.

Menu:
  1. Capture Images (register a new face)
  2. Train Model (extract embeddings)
  3. Start Attendance (recognise & log)
  4. Download Today's Attendance (Excel)
  5. Exit
"""

import sys
import os

# Ensure project root is on sys.path so `src.*` imports work
# regardless of where the script is invoked from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.capture_images import capture_images
from src.train_model import train_model
from src.attendance import run_attendance, export_attendance_to_excel
from src.utils import ensure_dirs, list_registered_people


BANNER = r"""
╔══════════════════════════════════════════════╗
║   Face Attendance System V2 (InsightFace)    ║
╚══════════════════════════════════════════════╝
"""


def main():
    ensure_dirs()

    while True:
        print(BANNER)
        people = list_registered_people()
        if people:
            print(f"  Registered people: {', '.join(people)}\n")
        else:
            print("  No faces registered yet.\n")

        print("  1. Capture Images (register face)")
        print("  2. Train Model (extract embeddings)")
        print("  3. Start Attendance")
        print("  4. Download Today's Attendance (Excel)")
        print("  5. Exit")
        print()

        choice = input("  Select option [1-5]: ").strip()

        if choice == "1":
            name = input("  Enter person name: ").strip()
            if not name:
                print("[ERROR] Name cannot be empty.")
                continue
            capture_images(name)

        elif choice == "2":
            train_model()

        elif choice == "3":
            run_attendance()

        elif choice == "4":
            export_attendance_to_excel()

        elif choice == "5":
            print("Goodbye!")
            break

        else:
            print("[ERROR] Invalid option. Choose 1-5.")


if __name__ == "__main__":
    main()
