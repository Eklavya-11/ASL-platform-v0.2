# Model Documentation

This document explains the architecture, inputs, outputs, and training methodologies for the machine learning models embedded in the Uni-Sign platform. 

## The V1.0 Temporal Transformer Pipeline

Our flagship architecture relies on PyTorch and is composed of three interconnected modules. It is designed to evaluate motion over time, rather than looking at isolated images.

### 1. Spatial Encoder (PointNet-lite)
*   **Path:** `Models/deep_learning/spatial_encoder.py`
*   **Input Shape:** `(Batch, 21, 3)`
*   **Output Shape:** `(Batch, 128)`
*   **Architecture:** We treat the hand skeleton as a 3D point cloud. We apply a series of 1D Convolutions (`Conv1d`) to each of the 21 points independently (expanding feature dimensions from 3 -> 64 -> 128 -> 256). We then apply a `Max Pool` across all 21 points to find the most salient features regardless of point ordering, resulting in a dense 128-dimensional embedding per frame.

### 2. Temporal Transformer
*   **Path:** `Models/deep_learning/temporal_transformer.py`
*   **Input Shape:** `(Batch, Seq_Len, 128)`
*   **Output Shape:** `(Batch, 128)`
*   **Architecture:** A standard Sequence-to-Vector Transformer Encoder. We append a learnable `[CLS]` (Classification) token to the beginning of the sequence and inject Positional Encoding (using Sine/Cosine waves). The data passes through 4 Multi-Head Attention layers (8 heads). We extract the output of the `[CLS]` token as the pooled representation of the entire temporal sequence.

### 3. Universal Sign Representation (USR) Model
*   **Path:** `Models/deep_learning/usr_model.py`
*   **Purpose:** The overarching wrapper. It takes sequences of raw coordinates, iterates them through the Spatial Encoder, passes the resulting sequence of embeddings to the Temporal Transformer, and outputs the USR. 
*   **Classification Head:** A final Linear layer that projects the 128-dimensional USR into `Num_Classes` (the number of sign language glosses we support).

## Training Methodology

*   **Script:** `Pipelines/train_transformer.py`
*   **Loss Function:** `CrossEntropyLoss` (for multi-class gloss classification).
*   **Optimizer:** `Adam` with a learning rate of `1e-4`.
*   **Hardware Acceleration & Mixed Precision:** The script utilizes `torch.cuda.amp.autocast` / `mps` for Automatic Mixed Precision (AMP). This allows the Spatial Encoder and Transformer to train in FP16, drastically reducing VRAM usage and accelerating epoch time on modern GPUs.
*   **Experiment Tracking:** Fully integrated with `torch.utils.tensorboard`. Training and validation Loss/Accuracy are logged to the `runs/` directory for visualization via `tensorboard --logdir=runs`.
*   **Checkpointing:** The model saves the best weights based strictly on `val_loss` rather than raw accuracy to prevent overfitting.

## Evaluation & Production (ONNX)

*   **Evaluation (`Pipelines/evaluate_v1.py`):** Generates Classification Reports and Confusion Matrices. Crucially, it measures the Inference Latency in milliseconds (`time.perf_counter()`) to guarantee the model runs below the 50ms (20Hz) threshold required for real-time video processing.
*   **Exporting (`Services/inference_service/export_onnx.py`):** Once a PyTorch `.pth` model is trained, we trace its computational graph and export it to an `.onnx` binary. 
*   **Serving:** Our `TemporalInferenceService` natively supports `onnxruntime`. If `v1_usr_model.onnx` is detected, the backend will completely bypass PyTorch during prediction, offering massive speedups and reducing server RAM overhead by avoiding the PyTorch ecosystem in production.

## The V0.2 Legacy Fallback Model (Random Forest)

If the V1.0 PyTorch model weights (`v1_usr_model.pth`) are not found, the system gracefully falls back to the V0.2 Scikit-Learn model.

*   **Path:** `Models/asl_classifier.pkl`
*   **Input Shape:** `(63,)` 1D array representing a flattened, wrist-normalized, single frame.
*   **Architecture:** `RandomForestClassifier` with `n_estimators=100`.
*   **Limitations:** It has absolutely no concept of time or motion. It guesses the sign based purely on the static shape of the hand at the exact millisecond the frame was captured. It is fast, but prone to false positives on similar-looking signs (like YES and NO).
