from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np

class HandLandmark:
    """Represents a single 3D landmark point (x, y, z)."""
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def to_dict(self) -> Dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z]


class HandLandmarkResult:
    """Represents the landmarks of a single detected hand along with handedness and confidence score."""
    def __init__(self, landmarks: List[HandLandmark], handedness: str, score: float):
        self.landmarks = landmarks
        self.handedness = handedness  # "Left" or "Right"
        self.score = score            # Detection confidence score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "landmarks": [lm.to_list() for lm in self.landmarks],
            "handedness": self.handedness,
            "score": self.score
        }


class LandmarkExtractor(ABC):
    """Abstract Base Class (Interface) for extracting landmarks from video frames/images."""
    
    @abstractmethod
    def extract_landmarks(self, frame: np.ndarray) -> List[HandLandmarkResult]:
        """
        Extract hand landmarks from the input frame.
        
        Args:
            frame: OpenCV image frame (BGR format) in np.ndarray shape (H, W, C).
            
        Returns:
            A list of HandLandmarkResult objects, one for each detected hand.
        """
        pass
