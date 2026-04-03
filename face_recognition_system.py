"""
Facial Recognition System for Corporate Identity Verification
Author: Silingi Melvin Mmbuka
Description: A real-time facial recognition system built for verifying
             director identities during virtual board meetings.
"""

import cv2
import numpy as np
import os
import json
from datetime import datetime
from deepface import DeepFace


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATABASE_PATH = "director_database"
LOG_PATH = "verification_logs"
MODEL_NAME = "Facenet"          # Options: VGG-Face, Facenet, OpenFace, DeepFace
DETECTOR_BACKEND = "opencv"     # Options: opencv, ssd, dlib, mtcnn
DISTANCE_METRIC = "cosine"      # Options: cosine, euclidean, euclidean_l2
CONFIDENCE_THRESHOLD = 0.40


# ─────────────────────────────────────────────
# SETUP DIRECTORIES
# ─────────────────────────────────────────────
os.makedirs(DATABASE_PATH, exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)


def register_director(name: str, image_path: str) -> bool:
    """
    Register a new director into the face database.

    Args:
        name: Director's full name
        image_path: Path to the director's reference photo

    Returns:
        True if registration was successful, False otherwise
    """
    try:
        director_folder = os.path.join(DATABASE_PATH, name.replace(" ", "_"))
        os.makedirs(director_folder, exist_ok=True)

        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Could not load image from {image_path}")
            return False

        save_path = os.path.join(director_folder, "reference.jpg")
        cv2.imwrite(save_path, img)

        print(f"[SUCCESS] Director '{name}' registered successfully.")
        return True

    except Exception as e:
        print(f"[ERROR] Registration failed: {e}")
        return False


def verify_identity(frame: np.ndarray) -> dict:
    """
    Verify a face in the given frame against the director database.

    Args:
        frame: OpenCV image frame (BGR format)

    Returns:
        Dictionary with verification result, name, and confidence
    """
    result = {
        "verified": False,
        "name": "Unknown",
        "confidence": 0.0,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        temp_path = "temp_frame.jpg"
        cv2.imwrite(temp_path, frame)

        dfs = DeepFace.find(
            img_path=temp_path,
            db_path=DATABASE_PATH,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            distance_metric=DISTANCE_METRIC,
            enforce_detection=False,
            silent=True
        )

        if dfs and len(dfs) > 0 and not dfs[0].empty:
            top_match = dfs[0].iloc[0]
            distance = top_match[f"{MODEL_NAME}_{DISTANCE_METRIC}"]
            confidence = round((1 - distance) * 100, 2)

            if distance <= CONFIDENCE_THRESHOLD:
                identity_path = top_match["identity"]
                name = os.path.basename(os.path.dirname(identity_path)).replace("_", " ")
                result["verified"] = True
                result["name"] = name
                result["confidence"] = confidence

        if os.path.exists(temp_path):
            os.remove(temp_path)

    except Exception as e:
        print(f"[ERROR] Verification failed: {e}")

    return result


def log_verification(result: dict):
    """Save verification results to a JSON log file."""
    log_file = os.path.join(LOG_PATH, "verification_log.json")
    logs = []

    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []

    logs.append(result)

    with open(log_file, "w") as f:
        json.dump(logs, f, indent=4)


def draw_result(frame: np.ndarray, result: dict, face_coords: tuple) -> np.ndarray:
    """
    Draw bounding box and verification result on the frame.

    Args:
        frame: The video frame
        result: Verification result dictionary
        face_coords: Tuple of (x, y, w, h) for the detected face

    Returns:
        Annotated frame
    """
    x, y, w, h = face_coords
    color = (0, 255, 0) if result["verified"] else (0, 0, 255)
    label = f"{result['name']} ({result['confidence']}%)" if result["verified"] else "Unknown"

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    status = "VERIFIED" if result["verified"] else "NOT VERIFIED"
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    return frame


def run_live_verification():
    """
    Launch the real-time webcam-based identity verification system.
    Press 'q' to quit, 's' to save a snapshot.
    """
    print("[INFO] Starting live verification system...")
    print("[INFO] Press 'q' to quit | Press 's' to save snapshot")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam.")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    frame_count = 0
    last_result = {"verified": False, "name": "Unknown", "confidence": 0.0}
    last_coords = (0, 0, 0, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                               minNeighbors=5, minSize=(80, 80))

        # Run verification every 30 frames to reduce processing load
        if len(faces) > 0:
            last_coords = faces[0]
            if frame_count % 30 == 0:
                x, y, w, h = faces[0]
                face_crop = frame[y:y+h, x:x+w]
                last_result = verify_identity(face_crop)
                log_verification(last_result)

            frame = draw_result(frame, last_result, last_coords)

        cv2.putText(frame, f"Directors in DB: {len(os.listdir(DATABASE_PATH))}",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("BRS Director Verification System", frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Shutting down verification system.")
            break
        elif key == ord('s'):
            snapshot_path = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(snapshot_path, frame)
            print(f"[INFO] Snapshot saved: {snapshot_path}")

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  BRS Director Identity Verification System")
    print("=" * 50)
    print("\nOptions:")
    print("  1. Register a new director")
    print("  2. Start live verification")
    print("  3. Exit")

    choice = input("\nEnter choice (1/2/3): ").strip()

    if choice == "1":
        name = input("Enter director's full name: ").strip()
        image_path = input("Enter path to director's photo: ").strip()
        register_director(name, image_path)

    elif choice == "2":
        run_live_verification()

    elif choice == "3":
        print("Goodbye!")

    else:
        print("[ERROR] Invalid choice.")
