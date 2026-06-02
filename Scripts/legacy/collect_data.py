import cv2
import numpy as np
import pandas as pd
import os
import sys

# Add the root directory to path to resolve imports from Services
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Services.landmark_service.mediapipe_service import MediaPipeLandmarkExtractor
from Services.feature_service.feature_service import WristNormalizedFeatureExtractor

# Configurations
DATASET_DIR = "Datasets"
DATASET_PATH = os.path.join(DATASET_DIR, "asl_dataset.csv")

LABEL_MAP = {
    "1": "HELLO",
    "2": "YES",
    "3": "NO",
    "4": "PLEASE",
    "5": "THANK_YOU"
}

# Standard MediaPipe Hand Connections for Drawing the Skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index Finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle Finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring Finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base
]

def load_sample_counts() -> dict:
    """Reads the CSV file if it exists and returns a count of samples collected per label."""
    counts = {label: 0 for label in LABEL_MAP.values()}
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            if "label" in df.columns:
                val_counts = df["label"].value_counts().to_dict()
                for label in counts:
                    counts[label] = int(val_counts.get(label, 0))
        except Exception as e:
            print(f"Error reading dataset file: {e}. Starting fresh counters.")
    return counts

def save_sample_to_csv(label: str, features: np.ndarray):
    """Appends a single sample's normalized feature vector to the CSV dataset."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # Define columns: label, x0, y0, z0, ..., x20, y20, z20
    feature_cols = [f"{coord}{i}" for i in range(21) for coord in ("x", "y", "z")]
    columns = ["label"] + feature_cols
    
    # Create row
    row_data = [label] + features.tolist()
    df_row = pd.DataFrame([row_data], columns=columns)
    
    # Write to CSV (append mode)
    header = not os.path.exists(DATASET_PATH)
    df_row.to_csv(DATASET_PATH, mode="a", index=False, header=header)

def draw_skeleton(frame: np.ndarray, landmarks, width: int, height: int):
    """Draws circles and lines on the frame indicating hand landmarks and skeleton bones."""
    # Draw connections (bones)
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        pt1 = (int(landmarks[start_idx].x * width), int(landmarks[start_idx].y * height))
        pt2 = (int(landmarks[end_idx].x * width), int(landmarks[end_idx].y * height))
        # Draw sleek neon blue bone lines
        cv2.line(frame, pt1, pt2, (255, 180, 50), 2, cv2.LINE_AA)
        
    # Draw joints (circles)
    for idx, lm in enumerate(landmarks):
        pt = (int(lm.x * width), int(lm.y * height))
        # Neon green wrist/joint circles, red fingertips
        color = (50, 255, 50) if idx not in [4, 8, 12, 16, 20] else (50, 50, 255)
        radius = 4 if idx not in [4, 8, 12, 16, 20] else 6
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)

def initialize_webcam() -> cv2.VideoCapture:
    """Attempts to initialize the camera across index 0, 1, and 2, verifying frame retrieval."""
    for index in [0, 1, 2]:
        try:
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                # Test read a frame
                ret, frame = cap.read()
                if ret and frame is not None:
                    # Successfully initialized and capturing
                    return cap
                cap.release()
        except Exception:
            pass
    return None

def main():
    print("=" * 60)
    print("             ASL DATASET COLLECTION TOOL (v0.1)           ")
    print("=" * 60)
    print("Instructions:")
    print("  - Place your hand in front of the webcam.")
    print("  - Press a number key to record a sample feature vector for a class:")
    for key, label in LABEL_MAP.items():
        print(f"      [{key}] -> {label}")
    print("  - Press [Q] to quit the program.")
    print("=" * 60)
    
    # Initialize Services
    try:
        extractor = MediaPipeLandmarkExtractor(max_num_hands=1)
        normalizer = WristNormalizedFeatureExtractor()
    except Exception as e:
        print(f"Error initializing landmark services: {e}")
        return

    # Load counts
    sample_counts = load_sample_counts()
    
    # Open Webcam
    print("Initializing camera feed...")
    cap = initialize_webcam()
    if cap is None:
        print("\n" + "!" * 60)
        print("ERROR: Could not capture frames from any camera index (0, 1, 2).")
        print("\nOn macOS, this is typically a Camera Permission issue:")
        print("  1. Open macOS System Settings.")
        print("  2. Go to 'Privacy & Security' -> 'Camera'.")
        print("  3. Enable permissions for your Terminal app, iTerm2, or VS Code.")
        print("  4. Completely restart the terminal session and try running again.")
        print("!" * 60 + "\n")
        return
        
    # Set video properties for high definition
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    status_msg = "Ready to record"
    status_color = (0, 255, 0)
    
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: Failed to grab video frame. Video stream ended.")
            break
            
        # Flip frame horizontally for natural mirrored effect
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Process and extract landmarks
        hand_results = extractor.extract_landmarks(frame)
        hand_detected = len(hand_results) > 0
        
        # Draw visual feedback HUD
        hud_overlay = frame.copy()
        cv2.rectangle(hud_overlay, (0, 0), (220, 210), (0, 0, 0), -1)
        cv2.addWeighted(hud_overlay, 0.4, frame, 0.6, 0, frame)
        
        # Render sample counters
        y_offset = 25
        cv2.putText(frame, "SAMPLE COUNTS:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for key, label in LABEL_MAP.items():
            y_offset += 25
            count = sample_counts[label]
            cv2.putText(frame, f"[{key}] {label}: {count}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 250, 200), 1, cv2.LINE_AA)
            
        # Render connection status
        track_color = (50, 255, 50) if hand_detected else (50, 50, 255)
        track_text = "HAND DETECTED" if hand_detected else "NO HAND DETECTED"
        cv2.putText(frame, f"Tracking: {track_text}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, track_color, 2, cv2.LINE_AA)
        
        # Render status message from last keypress
        cv2.putText(frame, status_msg, (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1, cv2.LINE_AA)
        
        # Draw hand skeleton overlay
        features_to_save = None
        if hand_detected:
            primary_hand = hand_results[0]
            draw_skeleton(frame, primary_hand.landmarks, w, h)
            try:
                features_to_save = normalizer.extract_features(primary_hand)
            except Exception as e:
                status_msg = f"Feature error: {e}"
                status_color = (0, 0, 255)
        
        cv2.imshow("v0.1 Dataset Collector", frame)
        
        # Listen for key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            break
            
        key_str = chr(key) if 32 < key < 127 else ""
        if key_str in LABEL_MAP:
            target_label = LABEL_MAP[key_str]
            if features_to_save is not None:
                try:
                    save_sample_to_csv(target_label, features_to_save)
                    sample_counts[target_label] += 1
                    status_msg = f"Saved sample for {target_label}!"
                    status_color = (50, 255, 50)
                except Exception as e:
                    status_msg = f"Save failed: {e}"
                    status_color = (50, 50, 255)
            else:
                status_msg = "Error: No hand detected to save!"
                status_color = (50, 50, 255)
                
    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection finished.")
    print("Final counts:")
    for label, count in sample_counts.items():
        print(f"  {label}: {count} samples")
    print("=" * 60)

if __name__ == "__main__":
    main()
