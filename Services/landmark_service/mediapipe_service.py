import cv2
import os
import urllib.request
import numpy as np
from typing import List
from Services.landmark_service.base import LandmarkExtractor, HandLandmarkResult, HandLandmark

class MediaPipeLandmarkExtractor(LandmarkExtractor):
    """
    Concrete implementation of LandmarkExtractor using Google's MediaPipe.
    Automatically detects environment capabilities and uses:
    1. The legacy Solutions API (if available).
    2. The modern Tasks API (HandLandmarker) with automatic model downloading (as fallback).
    """
    
    def __init__(self, max_num_hands: int = 1, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        """
        Initializes the MediaPipe Hands detector.
        """
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        self.use_tasks_api = False
        self.hands = None
        self.detector = None
        
        # Import mediapipe
        import mediapipe as mp
        self.mp = mp

        # Try to initialize legacy Solutions API
        try:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            print("[MediaPipeLandmarkExtractor] Legacy Solutions API initialized successfully.")
        except (AttributeError, ModuleNotFoundError):
            print("[MediaPipeLandmarkExtractor] Solutions API not found. Falling back to Tasks API...")
            self.use_tasks_api = True
            self._initialize_tasks_api()

    def _initialize_tasks_api(self):
        """Initializes the new MediaPipe Tasks API and downloads the model if necessary."""
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        # Configure model path in Models directory
        model_dir = "Models"
        os.makedirs(model_dir, exist_ok=True)
        self.model_path = os.path.join(model_dir, "hand_landmarker.task")
        
        # Download model if not present
        if not os.path.exists(self.model_path):
            print(f"[MediaPipeLandmarkExtractor] Model not found. Downloading from Google CDN to {self.model_path}...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                urllib.request.urlretrieve(url, self.model_path)
                print("[MediaPipeLandmarkExtractor] Model downloaded successfully.")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download MediaPipe Hand Landmarker model. "
                    f"Please check your internet connection or download it manually from "
                    f"{url} and place it at {self.model_path}. Error: {e}"
                )
                
        # Create Task Detector
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_detection_confidence
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        print("[MediaPipeLandmarkExtractor] Modern Tasks API HandLandmarker initialized successfully.")

    def extract_landmarks(self, frame: np.ndarray) -> List[HandLandmarkResult]:
        """
        Processes a BGR OpenCV frame and returns detected hand landmarks.
        """
        if frame is None or frame.size == 0:
            return []

        if self.use_tasks_api:
            return self._extract_tasks_landmarks(frame)
        else:
            return self._extract_legacy_landmarks(frame)

    def _extract_legacy_landmarks(self, frame: np.ndarray) -> List[HandLandmarkResult]:
        if self.hands is None:
            return []
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        extracted = []
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                landmarks_list = []
                for lm in hand_landmarks.landmark:
                    landmarks_list.append(HandLandmark(lm.x, lm.y, lm.z))
                
                handedness = "Unknown"
                score = 0.0
                if results.multi_handedness:
                    hand_info = results.multi_handedness[idx].classification[0]
                    handedness = hand_info.label
                    score = hand_info.score
                    
                extracted.append(HandLandmarkResult(landmarks_list, handedness, score))
        return extracted

    def _extract_tasks_landmarks(self, frame: np.ndarray) -> List[HandLandmarkResult]:
        if self.detector is None:
            return []
            
        # Convert BGR to RGB for MediaPipe Tasks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        detection_result = self.detector.detect(mp_image)
        
        extracted = []
        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                landmarks_list = []
                for lm in hand_landmarks:
                    landmarks_list.append(HandLandmark(lm.x, lm.y, lm.z))
                
                # Fetch handedness
                handedness = "Unknown"
                score = 0.8  # Default detection confidence
                if detection_result.handedness and idx < len(detection_result.handedness):
                    hand_info = detection_result.handedness[idx][0]
                    # Score is classification confidence
                    handedness = hand_info.category_name
                    score = hand_info.score
                    
                extracted.append(HandLandmarkResult(landmarks_list, handedness, score))
        return extracted

    def __del__(self):
        """Clean up MediaPipe resources."""
        try:
            if self.hands:
                self.hands.close()
            if self.detector:
                self.detector.close()
        except Exception:
            pass
