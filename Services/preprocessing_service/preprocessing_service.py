import cv2
import numpy as np
from collections import deque
from typing import List
from Services.preprocessing_service.base import LandmarkSmoother, FramePreprocessor
from Services.landmark_service.base import HandLandmarkResult, HandLandmark

class ContrastFramePreprocessor(FramePreprocessor):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to normalize lighting and improve landmark detection under poor lighting conditions.
    """
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame
        # Convert BGR to YCrCb (Luminance, Chrominance Blue, Chrominance Red)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        channels = list(cv2.split(ycrcb))
        
        # Equalize only the luminance (Y) channel to prevent color distortion
        channels[0] = self.clahe.apply(channels[0])
        
        # Merge back and convert to BGR
        merged = cv2.merge(channels)
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


class MovingAverageLandmarkSmoother(LandmarkSmoother):
    """
    Maintains a sliding window of historical hand landmarks
    and returns a temporally smoothed (averaged) hand landmark result.
    """
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def smooth_landmarks(self, hand_result: HandLandmarkResult) -> HandLandmarkResult:
        if not hand_result or len(hand_result.landmarks) != 21:
            return hand_result

        # Append coordinates as a flat list/array to history
        current_coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_result.landmarks], dtype=np.float32)
        self.history.append(current_coords)

        # Compute mean coordinates across history window
        smoothed_coords = np.mean(self.history, axis=0)

        # Construct new HandLandmark list
        smoothed_landmarks = [
            HandLandmark(float(coord[0]), float(coord[1]), float(coord[2]))
            for coord in smoothed_coords
        ]

        # Return new HandLandmarkResult keeping current handedness and score
        return HandLandmarkResult(
            landmarks=smoothed_landmarks,
            handedness=hand_result.handedness,
            score=hand_result.score
        )

    def reset(self):
        self.history.clear()
