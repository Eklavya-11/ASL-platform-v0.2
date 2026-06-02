import joblib
import os
from typing import Dict, Any
import numpy as np
from Services.inference_service.base import InferenceClassifier

class RandomForestInferenceService(InferenceClassifier):
    """
    Concrete implementation of InferenceClassifier using scikit-learn's RandomForestClassifier.
    Loads a serialized model and classifies normalized 63D hand features.
    """
    
    def __init__(self, model_path: str = "Models/asl_classifier.pkl"):
        """
        Initializes the inference service.
        
        Args:
            model_path: Path to the serialized joblib model.
        """
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        """Loads or reloads the serialized model from disk."""
        search_paths = [
            self.model_path,
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), self.model_path),
            "asl_classifier.pkl"
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                try:
                    self.model = joblib.load(path)
                    self.model_path = path
                    print(f"[InferenceService] Model successfully loaded from: {path}")
                    return
                except Exception as e:
                    print(f"[InferenceService] Failed loading model from {path}: {e}")
                    
        print("[InferenceService] WARNING: No trained model found. Inference is disabled. Please run train.py first.")

    def predict(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        """
        Predicts the ASL sign for a normalized feature vector.
        
        Args:
            feature_vector: A 1D numpy array of shape (63,).
            
        Returns:
            A dictionary with prediction label and confidence score.
        """
        if self.model is None:
            # Try reloading in case it was recently trained
            self.load_model()
            if self.model is None:
                return {
                    "prediction": "MODEL_NOT_TRAINED",
                    "confidence": 0.0,
                    "error": "The classifier has not been trained yet. Please collect data and run train.py."
                }
                
        try:
            # Reshape 1D vector to 2D for scikit-learn model inference
            features_2d = feature_vector.reshape(1, -1)
            
            # Run prediction
            prediction = self.model.predict(features_2d)[0]
            
            # Compute confidence score based on class probabilities
            probabilities = self.model.predict_proba(features_2d)[0]
            classes = list(self.model.classes_)
            
            if prediction in classes:
                class_idx = classes.index(prediction)
                confidence = float(probabilities[class_idx])
            else:
                confidence = 0.0
                
            return {
                "prediction": str(prediction),
                "confidence": confidence
            }
        except Exception as e:
            return {
                "prediction": "INFERENCE_ERROR",
                "confidence": 0.0,
                "error": f"Prediction failed: {str(e)}"
            }
