import numpy as np
from Services.feature_service.base import FeatureExtractor
from Services.landmark_service.base import HandLandmarkResult

class WristNormalizedFeatureExtractor(FeatureExtractor):
    """
    Normalizes hand landmarks relative to the wrist coordinate (landmark 0).
    It also applies scale normalization by dividing by the maximum distance of any landmark from the wrist,
    making the feature vector scale and translation invariant.
    """
    
    def extract_features(self, hand_result: HandLandmarkResult) -> np.ndarray:
        """
        Translates landmarks to the wrist, normalizes scaling, and flattens into a 1D vector.
        
        Args:
            hand_result: A HandLandmarkResult containing exactly 21 landmarks.
            
        Returns:
            A flat float32 array of shape (63,) containing normalized features:
            [x0_norm, y0_norm, z0_norm, x1_norm, y1_norm, z1_norm, ..., x20_norm, y20_norm, z20_norm]
        """
        landmarks = hand_result.landmarks
        if len(landmarks) != 21:
            raise ValueError(f"Expected exactly 21 landmarks, but got {len(landmarks)}")
            
        # Get wrist coordinates (landmark index 0)
        wrist = landmarks[0]
        
        # 1. Translate all landmarks relative to the wrist (so wrist is at origin [0,0,0])
        translated = []
        for lm in landmarks:
            tx = lm.x - wrist.x
            ty = lm.y - wrist.y
            tz = lm.z - wrist.z
            translated.append((tx, ty, tz))
            
        # 2. Find maximum Euclidean distance to any landmark for scale normalization
        max_dist = 0.0
        for tx, ty, tz in translated:
            dist = np.sqrt(tx**2 + ty**2 + tz**2)
            if dist > max_dist:
                max_dist = dist
                
        # Guard against zero distance (division by zero)
        if max_dist == 0:
            max_dist = 1.0
            
        # 3. Perform scaling and flatten into a single 1D array of size 63 (21 landmarks * 3 coordinates)
        flat_features = []
        for tx, ty, tz in translated:
            flat_features.append(tx / max_dist)
            flat_features.append(ty / max_dist)
            flat_features.append(tz / max_dist)
            
        return np.array(flat_features, dtype=np.float32)
