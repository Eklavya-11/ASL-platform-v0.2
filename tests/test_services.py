import os
import sys
import pytest
import numpy as np

# Ensure Project root is in Python path for test execution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Services.landmark_service.base import HandLandmark, HandLandmarkResult
from Services.feature_service.feature_service import WristNormalizedFeatureExtractor
from Services.preprocessing_service.preprocessing_service import MovingAverageLandmarkSmoother, ContrastFramePreprocessor
from Services.translation_service.translation_service import GlossToTextTranslationService
from Services.avatar_service.avatar_service import SkeletonAnimationAvatarService
from Services.inference_service.inference_service import RandomForestInferenceService

# Mock hand result utility
def create_mock_hand_result(offset_x=0.0, offset_y=0.0, offset_z=0.0, landmarks_count=21):
    landmarks = []
    for i in range(landmarks_count):
        # Create standard distinct values
        landmarks.append(HandLandmark(
            x=0.1 * i + offset_x,
            y=0.05 * i + offset_y,
            z=-0.01 * i + offset_z
        ))
    return HandLandmarkResult(landmarks, "Right", 0.95)


# --- 1. Landmark & Feature Service Unit Tests ---

def test_wrist_normalized_feature_extractor():
    extractor = WristNormalizedFeatureExtractor()
    hand_result = create_mock_hand_result(offset_x=0.2, offset_y=0.1, offset_z=0.0)
    
    # Run extractor
    features = extractor.extract_features(hand_result)
    
    # Assertions
    assert isinstance(features, np.ndarray)
    assert features.shape == (63,)
    assert features.dtype == np.float32
    
    # Wrist (first landmark index 0, coordinates 0,1,2 in feature vector) must be translated to origin (0.0)
    assert features[0] == 0.0
    assert features[1] == 0.0
    assert features[2] == 0.0
    
    # Scale normalization: maximum value in the feature vector must be bounded
    assert np.max(np.abs(features)) <= 1.0001
    
    # Incorrect landmarks count should raise ValueError
    invalid_hand_result = create_mock_hand_result(landmarks_count=10)
    with pytest.raises(ValueError):
        extractor.extract_features(invalid_hand_result)


# --- 2. Preprocessing Service Unit Tests ---

def test_moving_average_landmark_smoother():
    smoother = MovingAverageLandmarkSmoother(window_size=3)
    
    # Frame 1: Offset (0, 0, 0)
    hand1 = create_mock_hand_result(offset_x=0.0)
    # Frame 2: Offset (0.3, 0.3, 0.3)
    hand2 = create_mock_hand_result(offset_x=0.3, offset_y=0.3, offset_z=0.3)
    # Frame 3: Offset (0.6, 0.6, 0.6)
    hand3 = create_mock_hand_result(offset_x=0.6, offset_y=0.6, offset_z=0.6)
    
    # Smooth them sequentially
    s1 = smoother.smooth_landmarks(hand1)
    s2 = smoother.smooth_landmarks(hand2)
    s3 = smoother.smooth_landmarks(hand3)
    
    # In s3, the wrist (index 0) should be the average of [0.0], [0.3], [0.6] -> 0.3
    assert abs(s3.landmarks[0].x - 0.3) < 1e-4
    assert abs(s3.landmarks[0].y - 0.3) < 1e-4
    assert abs(s3.landmarks[0].z - 0.3) < 1e-4
    
    # Reset smoother
    smoother.reset()
    assert len(smoother.history) == 0


def test_contrast_frame_preprocessor():
    preprocessor = ContrastFramePreprocessor()
    
    # Create random low-contrast BGR image frame
    dummy_frame = np.ones((100, 100, 3), dtype=np.uint8) * 100
    
    processed = preprocessor.preprocess_frame(dummy_frame)
    
    assert isinstance(processed, np.ndarray)
    assert processed.shape == dummy_frame.shape
    assert processed.dtype == np.uint8


# --- 3. Translation Service Unit Tests ---

def test_gloss_to_text_translation_service():
    translator = GlossToTextTranslationService()
    
    # Test debouncing logic
    assert translator._debounce_sequence(["YES", "YES", "YES", "NO"]) == ["YES", "NO"]
    assert translator._debounce_sequence(["HELLO", "NO_HAND", "HELLO"]) == ["HELLO"]
    
    # Test dictionary lookup translation
    assert translator.translate(["HELLO"]) == "Hello!"
    assert translator.translate(["YES", "YES", "PLEASE"]) == "Yes, please."
    assert translator.translate(["PLEASE", "THANK_YOU", "THANK_YOU"]) == "Please, and thank you!"
    
    # Test fallback dynamic translation
    assert translator.translate(["HELLO", "NO", "PLEASE"]) == "Hello, no please."
    assert translator.translate(["THANK_YOU", "YES", "HELLO"]) == "Thank you, yes, hello."
    
    # Test empty inputs
    assert translator.translate([]) == ""
    assert translator.translate(["NO_HAND"]) == ""


# --- 4. Avatar Service Unit Tests ---

def test_skeleton_animation_avatar_service():
    avatar = SkeletonAnimationAvatarService()
    
    # Test supported signs list
    supported = avatar.get_supported_signs()
    assert "HELLO" in supported
    assert "YES" in supported
    assert len(supported) == 5
    
    # Test animation generation for valid sign
    frames = avatar.generate_animation("HELLO")
    assert isinstance(frames, list)
    assert len(frames) == 24
    
    # Verify landmarks in frame 0
    frame0 = frames[0]
    assert len(frame0) == 21
    assert len(frame0[0]) == 3 # [x, y, z] coordinates
    
    # Test invalid sign raises ValueError
    with pytest.raises(ValueError):
        avatar.generate_animation("INVALID_SIGN")


# --- 5. Inference Service Unit Tests ---

def test_random_forest_inference_service_fallback():
    # Tests that when model file is not present, inference returns a predictable warning rather than crashing
    inference = RandomForestInferenceService(model_path="non_existent_model.pkl")
    
    dummy_features = np.zeros((63,), dtype=np.float32)
    result = inference.predict(dummy_features)
    
    assert "prediction" in result
    assert result["prediction"] == "MODEL_NOT_TRAINED"
    assert result["confidence"] == 0.0
