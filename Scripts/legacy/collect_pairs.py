import cv2
import numpy as np
import pandas as pd
import os
import sys
import uuid

# Add parent directory to path to resolve imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Services.landmark_service.mediapipe_service import MediaPipeLandmarkExtractor
from Services.preprocessing_service.preprocessing_service import MovingAverageLandmarkSmoother

DATASET_DIR = "Datasets"
LANDMARKS_DIR = os.path.join(DATASET_DIR, "landmarks")
CSV_PATH = os.path.join(DATASET_DIR, "translation_dataset.csv")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index Finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle Finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring Finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base
]

def initialize_webcam() -> cv2.VideoCapture:
    """Attempts to initialize the camera across index 0, 1, and 2, verifying frame retrieval."""
    for index in [0, 1, 2]:
        try:
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    return cap
                cap.release()
        except Exception:
            pass
    return None

def draw_skeleton(frame: np.ndarray, landmarks, width: int, height: int):
    """Draws skeletal links and circles on the video frame."""
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        pt1 = (int(landmarks[start_idx][0] * width), int(landmarks[start_idx][1] * height))
        pt2 = (int(landmarks[end_idx][0] * width), int(landmarks[end_idx][1] * height))
        cv2.line(frame, pt1, pt2, (255, 180, 50), 2, cv2.LINE_AA)
        
    for idx, lm in enumerate(landmarks):
        pt = (int(lm[0] * width), int(lm[1] * height))
        color = (50, 255, 50) if idx not in [4, 8, 12, 16, 20] else (50, 50, 255)
        radius = 4 if idx not in [4, 8, 12, 16, 20] else 6
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)

def record_sign_sequence(cap: cv2.VideoCapture, extractor: MediaPipeLandmarkExtractor, description: str, duration_frames: int = 40) -> np.ndarray:
    """
    Records a hand landmark sequence of fixed length on camera.
    Returns a numpy float32 array of shape (duration_frames, 21, 3).
    """
    smoother = MovingAverageLandmarkSmoother(window_size=4)
    landmarks_sequence = []
    
    # Configure video dimensions
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Print countdown in terminal
    print("\nGet ready to record...")
    for c in range(3, 0, -1):
        print(f"Starting in {c}...")
        cv2.waitKey(1000)
    print("Recording started! Sign now!")

    while len(landmarks_sequence) < duration_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Webcam frame acquisition failed.")
            break
            
        frame = cv2.flip(frame, 1)
        h, w, c_dim = frame.shape
        
        # Track hand landmarks
        hand_results = extractor.extract_landmarks(frame)
        
        # Smooth and save coordinates
        frame_landmarks = np.zeros((21, 3), dtype=np.float32)
        hand_detected = len(hand_results) > 0
        
        if hand_detected:
            smoothed = smoother.smooth_landmarks(hand_results[0])
            for i, lm in enumerate(smoothed.landmarks):
                frame_landmarks[i] = [lm.x, lm.y, lm.z]
            draw_skeleton(frame, frame_landmarks, w, h)
            
        landmarks_sequence.append(frame_landmarks)
        
        # Display HUD overlays
        hud = frame.copy()
        cv2.rectangle(hud, (0, 0), (280, 80), (0, 0, 0), -1)
        cv2.addWeighted(hud, 0.5, frame, 0.5, 0, frame)
        
        prog_text = f"Recording: {len(landmarks_sequence)}/{duration_frames}"
        cv2.putText(frame, prog_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 255, 50), 2, cv2.LINE_AA)
        cv2.putText(frame, description, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        cv2.imshow("Sign Language Translation Pair Recorder", frame)
        cv2.waitKey(30) # ~30 fps target
        
    cv2.destroyWindow("Sign Language Translation Pair Recorder")
    print("Recording finished!")
    return np.array(landmarks_sequence, dtype=np.float32)

def log_pair_to_csv(pair_type: str, src_lang: str, tgt_lang: str, src_data: str, tgt_data: str, src_file: str = "", tgt_file: str = ""):
    """Saves translation pair metadata to the master CSV dataset."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    pair_id = str(uuid.uuid4())
    row = {
        "pair_id": pair_id,
        "pair_type": pair_type,
        "source_language": src_lang,
        "target_language": tgt_lang,
        "source_data": src_data,
        "target_data": tgt_data,
        "source_landmarks_file": src_file,
        "target_landmarks_file": tgt_file
    }
    
    df = pd.DataFrame([row])
    header = not os.path.exists(CSV_PATH)
    df.to_csv(CSV_PATH, mode="a", index=False, header=header)
    print(f"Logged translation pair '{pair_id}' ({pair_type}) to dataset.")

def run_collection(sign_lang: str, spoken_lang: str):
    """Orchestrates interactive menu collection for sign language translation pairs."""
    print("=" * 60)
    print(f"   TRANSLATION PAIR COLLECTION MANAGER - {sign_lang} / {spoken_lang}")
    print("=" * 60)
    print("Select the translation pair type to collect:")
    print("  [1] Spoken ➔ Sign (e.g. Text Sentence ➔ Camera Gesture)")
    print("  [2] Sign ➔ Spoken (e.g. Camera Gesture ➔ Text Sentence)")
    print("  [3] Sign ➔ Sign   (e.g. ASL Gesture ➔ BSL/ISL Gesture)")
    print("  [Q] Exit collection tool")
    print("=" * 60)
    
    choice = input("Enter choice [1-3 or Q]: ").strip()
    if choice.upper() == 'Q':
        return

    if choice not in ['1', '2', '3']:
        print("Invalid choice.")
        return
        
    # Check Camera
    cap = initialize_webcam()
    if cap is None:
        print("\nERROR: Camera permissions blocked or no webcam found.\n")
        return
        
    try:
        extractor = MediaPipeLandmarkExtractor()
    except Exception as e:
        print(f"MediaPipe initialization failed: {e}")
        cap.release()
        return

    os.makedirs(LANDMARKS_DIR, exist_ok=True)
    
    if choice == '1':
        # Spoken -> Sign
        print("\n[Pair Type: Spoken ➔ Sign]")
        spoken_text = input(f"Input {spoken_lang} Sentence: ").strip()
        sign_gloss = input("Enter target sign gloss (e.g., PLEASE): ").strip().upper()
        
        desc = f"Record target sign for: '{sign_gloss}'"
        landmarks = record_sign_sequence(cap, extractor, desc)
        
        file_name = f"{uuid.uuid4()}_target.npy"
        file_path = os.path.join(LANDMARKS_DIR, file_name)
        np.save(file_path, landmarks)
        
        log_pair_to_csv(
            pair_type="spoken_to_sign",
            src_lang=spoken_lang,
            tgt_lang=sign_lang,
            src_data=spoken_text,
            tgt_data=sign_gloss,
            tgt_file=file_path
        )
        
    elif choice == '2':
        # Sign -> Spoken
        print("\n[Pair Type: Sign ➔ Spoken]")
        sign_gloss = input("Enter source sign gloss (e.g., HELLO): ").strip().upper()
        spoken_text = input(f"Input target {spoken_lang} translation: ").strip()
        
        desc = f"Record source sign for: '{sign_gloss}'"
        landmarks = record_sign_sequence(cap, extractor, desc)
        
        file_name = f"{uuid.uuid4()}_source.npy"
        file_path = os.path.join(LANDMARKS_DIR, file_name)
        np.save(file_path, landmarks)
        
        log_pair_to_csv(
            pair_type="sign_to_spoken",
            src_lang=sign_lang,
            tgt_lang=spoken_lang,
            src_data=sign_gloss,
            tgt_data=spoken_text,
            src_file=file_path
        )
        
    elif choice == '3':
        # Sign -> Sign
        print("\n[Pair Type: Sign ➔ Sign]")
        src_sign_lang = input("Enter Source Sign Language (default ASL): ").strip().upper() or "ASL"
        src_gloss = input("Enter source sign gloss (e.g., HELLO): ").strip().upper()
        tgt_gloss = input(f"Enter target {sign_lang} sign gloss (e.g., HELLO): ").strip().upper()
        
        # Record Source Sign
        print(f"\nRecording source sign ({src_sign_lang}) for gloss '{src_gloss}'...")
        src_landmarks = record_sign_sequence(cap, extractor, f"Record Source Sign: '{src_gloss}' ({src_sign_lang})")
        src_file = f"{uuid.uuid4()}_source.npy"
        src_path = os.path.join(LANDMARKS_DIR, src_file)
        np.save(src_path, src_landmarks)
        
        # Record Target Sign
        print(f"\nRecording target sign ({sign_lang}) for gloss '{tgt_gloss}'...")
        tgt_landmarks = record_sign_sequence(cap, extractor, f"Record Target Sign: '{tgt_gloss}' ({sign_lang})")
        tgt_file = f"{uuid.uuid4()}_target.npy"
        tgt_path = os.path.join(LANDMARKS_DIR, tgt_file)
        np.save(tgt_path, tgt_landmarks)
        
        log_pair_to_csv(
            pair_type="sign_to_sign",
            src_lang=src_sign_lang,
            tgt_lang=sign_lang,
            src_data=src_gloss,
            tgt_data=tgt_gloss,
            src_file=src_path,
            tgt_file=tgt_path
        )

    cap.release()
