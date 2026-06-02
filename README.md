# SignGuard ASL Translation Platform (v0.2)

SignGuard is a modular, production-ready Sign Language Recognition, Translation, and Production MVP. Using a decoupled, interface-driven service layer, the platform extracts skeletal structures (21 hand landmarks), normalizes coordinate features, performs Random Forest gesture classification, aggregates glosses into conversational English text, and animates virtual skeletal guides.

---

## 🏗️ Architectural Design

The codebase enforces strict separation of concerns to allow seamless scaling to other sign languages (e.g. ISL, CSL) or replacement of computer vision backends (e.g. migrating from MediaPipe to ONNX/RTMLib) without modifying core business rules.

```mermaid
graph TD
    %% Recognition Flow
    Webcam[React Webcam Feed] -->|POST Base64 Frame| App[FastAPI app.py]
    App --> Pre[Contrast Preprocessor]
    Pre --> MP[MediaPipe Landmark Extractor]
    MP -->|21 Coordinates| Smoother[Landmark Temporal Smoother]
    Smoother -->|Smoothed Coordinates| Feat[Wrist Feature Normalizer]
    Feat -->|63D Feature Vector| Classifier[RandomForest Inference]
    Classifier -->|Predicted Gloss| Aggregator[React Translation Sequence]
    
    %% Translation Flow
    Aggregator -->|POST List of Glosses| Translate[Gloss Translation Service]
    Translate -->|Grammatical Sentence| UI[React Translation Output]

    %% Semantic Text-to-Sign Flow
    TextInput[English Text Input] -->|POST Sentence| Semantic[Semantic Translation Service]
    Semantic -->|Sentence Embeddings| Matcher[MiniLM Cosine Matcher]
    Matcher -->|Closest Sign Gloss| Avatar[Skeleton Avatar Service]

    %% Production/Guide Flow
    Teacher[React Guide Selector] -->|GET Animation| Avatar
    Avatar -->|Coordinate Trajectories| ThreeAvatar[Three.js 3D Avatar Render]
```

### Decoupled Service Subsystems:
1. **Landmark Subsystem (`Services/landmark_service`)**: Focuses purely on extracting spatial joints from a video frame. Defaults to MediaPipe Hands, with graceful fallback.
2. **Feature Subsystem (`Services/feature_service`)**: Translates coordinates to the wrist origin and normalizes scale.
3. **Preprocessing Subsystem (`Services/preprocessing_service`)**: Normalizes lighting contrast (via CLAHE) and applies a temporal sliding window moving average filter to hands landmarks to remove high-frequency camera tracking jitter.
4. **Translation Subsystem (`Services/translation_service`)**: 
   - `GlossToText`: Cleans recognized streams (debouncing duplicates) and aggregates them into conversational sentences.
   - `SemanticTranslation`: Utilizes `sentence-transformers` (`all-MiniLM-L6-v2`) to perform semantic embedding matching, finding the closest available ASL sign for arbitrary English text.
5. **Avatar Subsystem (`Services/avatar_service`)**: Generates time-series coordinate paths for virtual guide hands, which are now rendered in rich 3D using `Three.js` and `@react-three/fiber` in the frontend.
6. **Inference Subsystem (`Services/inference_service`)**: Loads the classification model for low-latency inference.
7. **ML Pipelines (`Pipelines/`)**: New dataset-driven training logic integrating external datasets (like CSL-News, Kaggle ASL) for robust modeling.

---

## 🛠️ Installation & Setup

### Requirements
- **Python**: 3.9+
- **Node.js**: v18+ with `npm`

### 1. Python Environment (Backend)
Open a terminal in the root workspace folder:

```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Install all backend, ML, and test dependencies
pip install -r requirements.txt
pip install pytest coverage httpx
```

### 2. React Environment (Frontend)
Open a new terminal in the `Frontend/` folder:

```bash
# Install packages
npm install
```

---

## 📊 Dataset Collection & Model Training

> **NOTE:** The architecture has shifted towards a **dataset-driven ML pipeline**. Live camera collection scripts have been moved to `Scripts/legacy/` and should be treated as historical reference. We now ingest structured public datasets (e.g. Kaggle ASL Alphabet).

### Step 1: Format Dataset
Ensure your dataset metadata is formatted as a `.csv` containing `label` and `path` (relative path to `.npy` feature files).

### Step 2: Train Model
Train and validate the classifier by running the new pipeline module:

```bash
python Pipelines/train_pipeline.py --csv path/to/dataset.csv --data_root path/to/data_dir
```
- Loads dataset matrices via `DatasetLoader`.
- Splits the dataset 80/20.
- Evaluates precision, recall, and accuracy.
- Serializes the trained classifier to `Models/asl_classifier.pkl`.

### Step 3: Evaluate Model
Test your models independently using the standalone evaluation script:
```bash
python Pipelines/evaluate.py --csv path/to/test.csv
```

---

## 🔌 API Documentation

FastAPI runs on `http://localhost:8000`.

### `GET /health`
Verifies API status and checks if the machine learning model is loaded.
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "Models/asl_classifier.pkl",
  "version": "0.1"
}
```

### `POST /predict`
Processes a base64 encoded frame. Applies lighting correction, extracts and smooths landmarks, normalizes coordinates, and runs inference.
**Request Payload:**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJR..."
}
```
**Response (Hand Tracked):**
```json
{
  "prediction": "HELLO",
  "confidence": 0.94,
  "landmarks": [[0.51, 0.42, -0.01], ...],
  "error": null
}
```

### `POST /translate`
Takes a sequence of recognized signs (glosses) and outputs a punctuated English sentence.
**Request Payload:**
```json
{
  "glosses": ["HELLO", "PLEASE", "PLEASE", "THANK_YOU"]
}
```
**Response:**
```json
{
  "translation": "Hello, please, thank you."
}
```

### `GET /avatar/animate`
Returns the 3D coordinate frame sequence to animate a virtual hand demonstrating the requested sign.
**Query Parameter:** `sign` (string, e.g. `HELLO`, `YES`, `NO`, `PLEASE`, `THANK_YOU`)
**Response:**
```json
{
  "sign": "HELLO",
  "frames": [
    [[0.50, 0.35, -0.05], [0.53, 0.33, -0.06], ...], // Frame 0
    [[0.52, 0.35, -0.05], [0.55, 0.33, -0.06], ...]  // Frame 1
  ]
}
```

---

## 🧪 Testing Suite & Coverage

We implement a complete test suite comprising service unit tests and API integration tests.

### Running Tests
Execute the tests using `pytest` via python:
```bash
python3 -m pytest tests/
```

### Running Test Coverage
To generate a code coverage report:
```bash
# Run pytest with coverage instrumentation
python3 -m coverage run -m pytest tests/

# Print the coverage report to console
python3 -m coverage report
```
*(Currently achieves ~75% code coverage across all core classes and controllers)*

---

## ⚙️ Configuration & Environment Variables

### Environment Variables
This MVP runs entirely locally with zero-configuration defaults, meaning no `.env` file is required. The host configurations can be modified by passing standard parameters to the Uvicorn executor:
- `PORT`: defaults to `8000`
- `HOST`: defaults to `0.0.0.0`

### Database & Storage Decisions
- **No Heavy Database**: For this MVP, we explicitly avoid using SQL or NoSQL engines. Datasets are stored as raw `.csv` tables in the `Datasets/` directory, and models are serialized using `joblib` in the `Models/` directory. This maximizes speed, eliminates external database server setups, and simplifies deployment.

---

## 🚀 Deployment Instructions

### Backend (Docker Containerization)
Create a `Dockerfile` in the project root:
```dockerfile
FROM python:3.9-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "Backend/src/app.py"]
```
Deploy to container services like **AWS ECS**, **Google Cloud Run**, or **Docker Compose**.

### Frontend (Static Site Hosting)
Run static compilation inside `Frontend/`:
```bash
npm run build
```
Upload the output `dist/` directory to static hosting services like **Vercel**, **Netlify**, or **AWS S3 + CloudFront**.

---

## 🧠 Core Assumptions & Design Decisions
1. **Single Hand Focus**: For v0.2, the system processes a single primary hand to keep feature vectors at a consistent 63 dimensions. This is scale-invariant and highly accurate for single-handed signs.
2. **Translation Aggregation**: The translation service is rule-based and maps aggregated gloss paths. This matches the MVP's low-resource requirement and can easily be replaced by a Seq2Seq transformer in v0.3.
3. **MediaPipe Fallback**: If the platform-specific MediaPipe C++ library binary solutions are missing in the local Python wheels, the system degrades gracefully by disabling hand tracking without crashing the server or failing API tests.
