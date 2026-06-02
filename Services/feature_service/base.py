from abc import ABC, abstractmethod
import numpy as np
from Services.landmark_service.base import HandLandmarkResult

class FeatureExtractor(ABC):
    """Abstract Base Class (Interface) for extracting and normalizing features from hand landmarks."""
    
    @abstractmethod
    def extract_features(self, hand_result: HandLandmarkResult) -> np.ndarray:
        """
        Processes a HandLandmarkResult and extracts a normalized feature vector.
        
        Args:
            hand_result: HandLandmarkResult containing the 21 hand landmarks.
            
        Returns:
            A flat np.ndarray of shape (N,) representing normalized features ready for training/inference.
        """
        pass
