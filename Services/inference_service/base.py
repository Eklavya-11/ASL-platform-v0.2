from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np

class InferenceClassifier(ABC):
    """Abstract Base Class (Interface) for executing inference/classification on hand features."""
    
    @abstractmethod
    def predict(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        """
        Executes prediction on the feature vector.
        
        Args:
            feature_vector: A 1D np.ndarray containing normalized hand landmarks.
            
        Returns:
            A dictionary containing:
            - "prediction": The predicted label string (e.g. "HELLO").
            - "confidence": The model's classification confidence score (0.0 to 1.0).
        """
        pass
