# System Architecture Overview

When analyzing complex machine learning applications, a common anti-pattern is building a monolithic "spaghetti" script where the camera feed, neural network, and UI all live in one massive event loop. We actively avoided this in Uni-Sign. 

This document outlines the high-level architecture of the system, focusing on how data flows safely and asynchronously between the user's browser, our computer vision services, and the deep learning inference engines.

## High-Level Architecture

At 10,000 feet, Uni-Sign operates on a decoupled **Client-Server model**. 
- **The Client (React/Vite):** Handles camera hardware access, 3D avatar rendering (Three.js), and state management. It acts as the orchestrator, sending raw visual data to the backend and reflecting the returned semantic meaning to the user.
- **The Server (FastAPI/Python):** Acts as a stateless processing pipeline. It receives base64 encoded images, routes them through a gauntlet of micro-services (landmark extraction, smoothing, inference, translation), and returns a JSON payload.

### System Diagram

```mermaid
graph TD
    %% Client Side
    subgraph Frontend [Client - React & Three.js]
        A[Webcam Feed] -->|Base64 Encoded Frame @ 20Hz| B(API Client)
        C[User Text Input] --> B
        B -->|HTTP POST| D{FastAPI Gateway}
        
        D -->|JSON Prediction| E[UI State Store]
        D -->|Skeletal Animation Data| F[Three.js Canvas]
    end
    
    %% Server Side
    subgraph Backend [Server - FastAPI & PyTorch]
        D -->|/predict| G[Vision Pipeline]
        D -->|/translate_to_signs| H[Semantic Pipeline]
        
        subgraph Services
            G --> S1[MediaPipe Landmark Extractor]
            S1 --> S2[Temporal Landmark Smoother]
            S2 --> S3[Feature Extractor]
            S3 --> S4[Inference Service]
        end
        
        subgraph Models
            S4 --> M1(v0.2 Random Forest)
            S4 --> M2(v1.0 Temporal Transformer)
        end
        
        H --> S5[MiniLM Sentence Transformer]
        S5 --> S6[Gloss Dictionary Lookup]
    end
```

## Data Flow Patterns

The lifeblood of Uni-Sign is how we treat data as it transforms from raw pixels to mathematical abstractions and back to human-readable text. Let's walk through the primary data flow: the `Predict` cycle.

### The Predict Cycle

1. **Capture (Frontend):** The user signs "HELLO" in front of the camera. The React frontend grabs a frame from the `<video>` element, paints it to an off-screen `<canvas>`, and converts it to a Base64 string. We rate-limit this to about 20 frames per second (every 50ms) to avoid overwhelming the network and device battery.
2. **Gateway (Backend):** FastAPI receives the JSON payload.
3. **Extraction & Smoothing:** The Base64 string is decoded back into a NumPy array using OpenCV. It is passed to MediaPipe, which extracts the 21 3D hand coordinates (x, y, z). These raw coordinates can be jittery, so they pass through a `MovingAverageLandmarkSmoother` service to stabilize the data over time.
4. **Inference Routing:** 
   - If the system is running **Version 1.0**, the coordinates enter a rolling temporal buffer. Once enough frames are collected, they are batched into a PyTorch tensor `(1, Seq_Len, 21, 3)` and passed through the `UniversalSignRepresentationModel`.
   - If the system is running **Version 0.2** (or if the v1 model isn't trained yet), the coordinates are squashed into a normalized 63-dimensional feature vector and passed to the Scikit-Learn `RandomForestClassifier`.
5. **Response (Frontend):** The predicted label (e.g., "HELLO") and confidence score are returned. The UI updates the translation feed and paints the raw MediaPipe coordinates over the video feed for debugging visualization.

## Service Interactions and Communication

One of our primary design goals was **Service Isolation**. If MediaPipe releases a new version that breaks their API, it should only break one file in our codebase, not the entire application.

To achieve this, we use standard Python classes as injected services within our FastAPI routes (`Backend/src/app.py`). 

*   `MediaPipeLandmarkExtractor` knows nothing about Random Forests or Transformers. It takes an image and returns a list of dictionaries.
*   `TemporalInferenceService` knows nothing about images. It takes a list of coordinates and returns a string prediction.

By chaining these isolated services together in the FastAPI routing layer, we create a highly testable, modular, and resilient backend architecture.
