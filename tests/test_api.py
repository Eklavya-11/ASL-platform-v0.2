import os
import sys
import base64
import pytest
import numpy as np
import cv2
from fastapi.testclient import TestClient

# Ensure Project root is in Python path for test execution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Backend.src.app import app

# Initialize test client
client = TestClient(app)

# Helper to generate base64 dummy image
def get_dummy_base64_image() -> str:
    # Create black square image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buffer = cv2.imencode('.jpg', img)
    base64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{base64_str}"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "model_loaded" in json_data
    assert "model_path" in json_data
    assert "version" in json_data


def test_translate_endpoint():
    # Valid request
    payload = {"glosses": ["HELLO", "PLEASE", "PLEASE", "THANK_YOU"]}
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    
    json_data = response.json()
    assert "translation" in json_data
    assert json_data["translation"] == "Hello, please, thank you."

    # Empty payload request
    payload_empty = {"glosses": []}
    response = client.post("/translate", json=payload_empty)
    assert response.status_code == 200
    assert response.json()["translation"] == ""


def test_avatar_animate_endpoint():
    # Valid request for existing sign
    response = client.get("/avatar/animate?sign=HELLO")
    assert response.status_code == 200
    
    json_data = response.json()
    assert json_data["sign"] == "HELLO"
    assert "frames" in json_data
    assert len(json_data["frames"]) == 24
    
    # Valid lowercase request (should handle case insensitivity)
    response = client.get("/avatar/animate?sign=yes")
    assert response.status_code == 200
    assert response.json()["sign"] == "YES"

    # Invalid request for non-existent sign (400 Bad Request)
    response = client.get("/avatar/animate?sign=UNKNOWN_GESTURE")
    assert response.status_code == 400
    assert "detail" in response.json()


def test_predict_endpoint_no_hand():
    # Sending a black image (should detect no hands and return prediction "NO_HAND")
    payload = {"image": get_dummy_base64_image()}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    json_data = response.json()
    assert json_data["prediction"] == "NO_HAND"
    assert json_data["confidence"] == 0.0
    assert json_data["landmarks"] is None
    assert json_data["error"] is None


def test_predict_endpoint_invalid_base64():
    # Send malformed base64 image string (should return 400 Bad Request)
    payload = {"image": "malformed_base64_string"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "detail" in response.json()
