from abc import ABC, abstractmethod
from typing import List, Optional
import numpy as np
from Services.landmark_service.base import HandLandmarkResult

class FramePreprocessor(ABC):
    """Abstract Base Class for image frame preprocessing (e.g. contrast, resizing)."""
    
    @abstractmethod
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess the input BGR image frame.
        
        Args:
            frame: Raw BGR video frame from webcam.
            
        Returns:
            Preprocessed BGR video frame.
        """
        pass


class LandmarkSmoother(ABC):
    """Abstract Base Class for smoothing hand landmark sequences across time to remove tracking jitter."""
    
    @abstractmethod
    def smooth_landmarks(self, hand_result: HandLandmarkResult) -> HandLandmarkResult:
        """
        Smooth the landmarks of the current hand result based on history.
        
        Args:
            hand_result: Current frame's detected hand landmarks.
            
        Returns:
            Smoothed hand landmarks result.
        """
        pass
    
    @abstractmethod
    def reset(self):
        """Reset the internal history state."""
        pass
