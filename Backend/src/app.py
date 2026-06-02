import os
import sys
import base64
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional

# Add the root directory to path to resolve imports from Services
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from Services.landmark_service.mediapipe_service import MediaPipeLandmarkExtractor
from Services.feature_service.feature_service import WristNormalizedFeatureExtractor
from Services.inference_service.inference_service import RandomForestInferenceService
from Services.inference_service.temporal_inference_service import TemporalInferenceService
from Services.preprocessing_service.preprocessing_service import ContrastFramePreprocessor, MovingAverageLandmarkSmoother
from Services.translation_service.translation_service import GlossToTextTranslationService
from Services.translation_service.semantic_translation import SemanticTranslationService
from Services.avatar_service.avatar_service import SkeletonAnimationAvatarService

app = FastAPI(
    title="ASL Recognition MVP API",
    description="FastAPI Backend for detecting, translating, and animating American Sign Language signs using MediaPipe, Random Forest, and skeletal animations",
    version="0.1"
)

# Enable CORS for React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Core Services
landmark_extractor = MediaPipeLandmarkExtractor()
feature_extractor = WristNormalizedFeatureExtractor()
inference_service = RandomForestInferenceService(model_path="Models/asl_classifier.pkl")
temporal_inference_service = TemporalInferenceService(model_path="Models/v1_usr_model.onnx")

# Initialize Completion Services
frame_preprocessor = ContrastFramePreprocessor()
landmark_smoother = MovingAverageLandmarkSmoother(window_size=5)
translation_service = GlossToTextTranslationService()
semantic_translation_service = SemanticTranslationService()
avatar_service = SkeletonAnimationAvatarService()

# Request / Response Schemas
class PredictRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded video frame/image (data URL or raw base64 string)")

class PredictResponse(BaseModel):
    prediction: str = Field(..., description="Predicted sign label (e.g. HELLO, YES, NO, PLEASE, THANK_YOU, or NO_HAND)")
    confidence: float = Field(..., description="Inference confidence score (0.0 to 1.0)")
    landmarks: Optional[List[List[float]]] = Field(None, description="21 raw smoothed hand landmark points [[x, y, z], ...] for visualization")
    error: Optional[str] = Field(None, description="Error message if prediction failed")

class TranslateRequest(BaseModel):
    glosses: List[str] = Field(..., description="Sequence of recognized sign glosses in order of execution")

class TranslateResponse(BaseModel):
    translation: str = Field(..., description="Grammatically translated conversational English sentence")

class TextToSignRequest(BaseModel):
    text: str = Field(..., description="English sentence to translate into signs")

class TextToSignResponse(BaseModel):
    signs: List[str] = Field(..., description="Sequence of ASL signs to play")

class AvatarAnimateResponse(BaseModel):
    sign: str = Field(..., description="The sign being animated")
    frames: List[List[List[float]]] = Field(..., description="Sequence of 21-point coordinate frames for rendering")

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    version: str

def decode_base64_image(base64_str: str) -> np.ndarray:
    """Decodes a base64 string image into a BGR numpy array (OpenCV format)."""
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",")[1]
        img_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("CV2 failed to decode image bytes")
        return img
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {str(e)}")

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint to inspect server and classifier status."""
    is_model_loaded = inference_service.model is not None
    return HealthResponse(
        status="healthy",
        model_loaded=is_model_loaded,
        model_path=inference_service.model_path if is_model_loaded else "not loaded",
        version="0.1"
    )

@app.post("/predict", response_model=PredictResponse)
def predict_sign(request: PredictRequest):
    """
    Predicts sign from base64 image:
    1. Decodes base64 string.
    2. Adjusts contrast for lighting stability.
    3. Extracts landmarks.
    4. Smoothes landmarks across time to eliminate jitter.
    5. Normalizes features.
    6. Runs Random Forest classification.
    """
    try:
        # 1. Decode Image
        raw_frame = decode_base64_image(request.image)
        
        # 2. Contrast correction (Preprocessing Service)
        frame = frame_preprocessor.preprocess_frame(raw_frame)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    try:
        # 3. Extract Landmarks
        hand_results = landmark_extractor.extract_landmarks(frame)
        
        if not hand_results:
            # Clear filter history if hand is lost
            landmark_smoother.reset()
            temporal_inference_service.clear_buffer()
            return PredictResponse(
                prediction="NO_HAND",
                confidence=0.0,
                landmarks=None
            )
            
        # Use primary hand
        primary_hand = hand_results[0]
        
        # 4. Temporal Smoothing (Preprocessing Service)
        smoothed_hand = landmark_smoother.smooth_landmarks(primary_hand)
        
        # Format raw smoothed landmarks for client rendering and temporal model
        raw_landmarks = [[lm.x, lm.y, lm.z] for lm in smoothed_hand.landmarks]
        
        # 5. Feature Extraction (Feature Service)
        features = feature_extractor.extract_features(smoothed_hand)
        
        # 6. Predict (Inference Service)
        # Forced fallback to Random Forest MVP for presentation
        result = {"error": "Forced fallback for presentation"}
        # result = temporal_inference_service.add_frame_and_predict(raw_landmarks)
        if result.get("error"):
            # Fallback to Random Forest MVP
            result = inference_service.predict(features)
        
        return PredictResponse(
            prediction=result.get("prediction", "UNKNOWN"),
            confidence=result.get("confidence", 0.0),
            landmarks=raw_landmarks,
            error=result.get("error")
        )
        
    except Exception as e:
        return PredictResponse(
            prediction="ERROR",
            confidence=0.0,
            error=f"Internal processing error: {str(e)}"
        )

@app.post("/translate", response_model=TranslateResponse)
def translate_gloss_sequence(request: TranslateRequest):
    """Translates a sequence of sign labels (glosses) into natural English text."""
    try:
        translated_text = translation_service.translate(request.glosses)
        return TranslateResponse(translation=translated_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

@app.post("/translate_to_signs", response_model=TextToSignResponse)
def translate_text_to_signs(request: TextToSignRequest):
    """Translates English text into a sequence of ASL signs using semantic embeddings."""
    try:
        signs = semantic_translation_service.translate_sentence_to_signs(request.text)
        return TextToSignResponse(signs=signs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text-to-Sign translation failed: {str(e)}")

@app.get("/avatar/animate", response_model=AvatarAnimateResponse)
def get_avatar_animation(sign: str):
    """Returns the time-series skeletal coordinates to demonstrate a sign animation."""
    try:
        frames_data = avatar_service.generate_animation(sign)
        return AvatarAnimateResponse(sign=sign.upper(), frames=frames_data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Animation failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
