# Backend Architecture

The backend of Uni-Sign is a high-performance, stateless API built with **FastAPI** (Python). It acts as the traffic controller, taking in raw data from the frontend, routing it through various AI/ML pipelines, and returning structured JSON.

## Design Philosophy: Stateless Micro-Services

We designed the backend using a modular Service-Oriented pattern. The application state (like the current video frame) is never stored on the server between requests. 

This architectural choice means that the backend is incredibly horizontally scalable. You could run 50 instances of this FastAPI server behind a load balancer, and it would work perfectly because no single server needs to remember what happened in the previous request (with the slight exception of the temporal buffer in V1.0, which we handle via isolated service instances).

## The API Surface (`app.py`)

Our routing layer is remarkably thin. It only defines the endpoints and delegates the actual work to dedicated service classes.

### Core Endpoints

-   `POST /predict`: Ingests a Base64 image. Decodes it, extracts landmarks, runs inference (either Random Forest or Temporal Transformer), and returns the detected gloss.
-   `POST /translate_to_signs`: The semantic engine. Takes an English sentence (e.g., "I need help please") and uses a local Transformer model to find the closest matching signs in our database.
-   `POST /avatar/animate`: Takes a requested sign and returns the raw 3D coordinate sequence required for the frontend Three.js engine to animate the avatar.

## The Service Layer (`Services/`)

This is where the actual business logic lives. By isolating domains into services, we make the codebase easy to test and extend.

1.  **Landmark Service:** Wraps the Google MediaPipe framework. Abstracting this means if we ever switch from MediaPipe to OpenPose, we only rewrite one class.
2.  **Preprocessing Service:** Contains classes for contrast adjustment (handling bad lighting) and moving average filters (smoothing jittery landmarks).
3.  **Feature Service:** Normalizes raw 3D coordinates. It anchors the skeleton (usually to the wrist) and scales the distances so that the model doesn't care if the user is 1 foot or 10 feet away from the camera.
4.  **Translation Service:** Houses the logic for converting gloss sequences into proper English, and the Semantic Sentence Transformer for mapping raw text to available signs.
5.  **Inference Service:** The interface for our ML models. It handles loading the `.pkl` or `.pth` weights into memory on server start, and exposes a clean `.predict()` method.

## Concurrency and Performance

FastAPI is inherently asynchronous. While heavy ML inference (like PyTorch or Scikit-Learn) blocks the event loop because they are CPU-bound, our service design ensures that image decoding and network I/O are handled efficiently. If deployed to production, we would run this using Uvicorn with multiple workers (e.g., `uvicorn app:app --workers 4`) to allow parallel frame processing across different CPU cores.
