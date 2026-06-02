import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Services.landmark_service.mediapipe_service import MediaPipeLandmarkExtractor
from Services.preprocessing_service.preprocessing_service import MovingAverageLandmarkSmoother

def preprocess_how2sign(raw_dir, out_dir, metadata_path):
    print("=" * 50)
    print("   How2Sign Dataset Preprocessor (MP4 -> NPY)   ")
    print("=" * 50)
    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    
    extractor = MediaPipeLandmarkExtractor(static_image_mode=False)
    
    dataset_records = []
    
    labels = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    
    if not labels:
        print(f"No label subdirectories found in {raw_dir}.")
        print("Please structure your raw data as: raw/LABEL/video.mp4")
        return
        
    for label in labels:
        label_dir = os.path.join(raw_dir, label)
        videos = [f for f in os.listdir(label_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        
        for video_file in tqdm(videos, desc=f"Processing {label}"):
            video_path = os.path.join(label_dir, video_file)
            
            cap = cv2.VideoCapture(video_path)
            smoother = MovingAverageLandmarkSmoother(window_size=5)
            
            sequence_landmarks = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Extract landmarks
                results = extractor.extract_landmarks(frame)
                if results:
                    hand = results[0]
                    smoothed = smoother.smooth_landmarks(hand)
                    raw_coords = [[lm.x, lm.y, lm.z] for lm in smoothed.landmarks]
                    sequence_landmarks.append(raw_coords)
                else:
                    # If MediaPipe loses tracking, append zeros
                    sequence_landmarks.append(np.zeros((21, 3)).tolist())
                    
            cap.release()
            
            if len(sequence_landmarks) < 5:
                continue
                
            # Convert to numpy and save
            seq_array = np.array(sequence_landmarks, dtype=np.float32)
            out_filename = f"{label}_{video_file.split('.')[0]}.npy"
            out_filepath = os.path.join(out_dir, out_filename)
            np.save(out_filepath, seq_array)
            
            dataset_records.append({
                "label": label,
                "path": os.path.relpath(out_filepath, start=os.path.dirname(metadata_path))
            })
            
    if dataset_records:
        df = pd.DataFrame(dataset_records)
        df.to_csv(metadata_path, index=False)
        print(f"Successfully processed {len(dataset_records)} clips.")
        print(f"Metadata saved to {metadata_path}")
    else:
        print("No valid clips were processed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="Datasets/how2sign/raw")
    parser.add_argument("--out_dir", default="Datasets/how2sign/processed/numpy_arrays")
    parser.add_argument("--metadata", default="Datasets/how2sign/metadata/dataset_metadata.csv")
    args = parser.parse_args()
    
    preprocess_how2sign(args.raw_dir, args.out_dir, args.metadata)
