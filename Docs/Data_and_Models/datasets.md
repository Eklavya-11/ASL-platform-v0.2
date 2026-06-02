# Dataset Documentation

In machine learning, your model is only as good as the data you feed it. As Uni-Sign evolved from a live-camera hackathon project into a temporal deep learning platform, our dataset strategy evolved with it.

## The Strategy Shift: Live vs. Academic Data

Initially, we recorded datasets manually using `collect_data.py`. A developer would press a button while holding their hand in front of a webcam. 
**The Problem:** This produces highly biased, overfit models that only understand one hand size, one lighting condition, and static frames.

**The Solution:** For Version 1.0, we shifted entirely to **Dataset-Driven Training**. We now process massive academic video datasets offline.

## Recommended Public Datasets

When expanding the Uni-Sign vocabulary, do not record videos yourself. Leverage these open-source repositories:

### 1. WLASL (Word-Level American Sign Language)
-   **Source:** Kaggle / Academic Release
-   **Size:** 2,000 words, 100+ signers.
-   **Usage:** This is the gold standard for isolated word (gloss) recognition. Download the MP4s and run them through our `dataset_loader` pipeline.

### 2. How2Sign (Continuous ASL)
-   **Source:** HuggingFace / Academic Release
-   **Scope:** `rgb_front_clips` (Pre-segmented video clips perfectly aligned with English sentences).
-   **Usage:** For v1.0, we extract isolated semantic glosses from these clips using our offline Data Engineering pipeline to ensure high baseline accuracy before expanding to full continuous sentence prediction. We ignore 2D OpenPose keypoints in favor of generating our own 3D MediaPipe coordinates to maintain perfect parity with live webcam inference.

### 3. CSL-News (Chinese Sign Language)
-   **Source:** HuggingFace (`ZechengLi19/CSL-News`)
-   **Usage:** To prove the cross-lingual capabilities of the Universal Sign Representation (USR) model.

## Dataset Structure & Ingestion

We do not feed raw `.mp4` files to our PyTorch models. The pipeline is designed around lightweight `.npy` arrays.

### The Conversion Pipeline (`Pipelines/how2sign_preprocessor.py`)
Because downloading and unzipping 35GB of video data on consumer hardware is dangerous for disk space, this pipeline is designed to be run cautiously or on cloud instances.
1.  Download `rgb_front_clips` (`.mp4` files) into `Datasets/how2sign/raw/`.
2.  Run `python Pipelines/how2sign_preprocessor.py`.
3.  The script runs a headless MediaPipe extraction over every frame.
4.  It applies a `MovingAverageLandmarkSmoother`.
5.  It saves a `(Seq_Len, 21, 3)` sequence as a highly compressed `.npy` array in `Datasets/how2sign/processed/numpy_arrays`.
6.  It auto-generates `metadata/dataset_metadata.csv` mapping labels to file paths.

### The Metadata CSV
The `SequenceDatasetLoader` requires a mapping file (e.g., `dataset_metadata.csv`) to understand the labels.
```csv
label,path
HELLO,data/hello_001.npy
YES,data/yes_001.npy
THANK_YOU,data/thank_you_002.npy
```

## Dataset Limitations & Quality Considerations

1.  **Frame Rate Mismatch:** Academic datasets are often 30 or 60 FPS. Our React frontend samples the webcam at ~20 FPS. To prevent the model from getting confused by speed, you should down-sample the dataset videos to 20 FPS before running them through MediaPipe.
2.  **Missing Hands:** If a dataset video briefly clips out of frame, MediaPipe returns `None`. Our `pad_collate_fn` handles variable lengths, but sequences that are heavily fragmented should be pruned from the dataset CSV.
