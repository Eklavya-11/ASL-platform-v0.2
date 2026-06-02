# ADR 0002: Dataset-Driven Training vs Live Collection

**Date:** June 2026

## Problem
To train our machine learning models to recognize signs, we needed thousands of examples of hand motions. How should we acquire and process this data?

## Options Considered

1.  **Live Webcam Collection:** Build a Python script that asks the developer to sit in front of the webcam and press a key to record their hand position live into a CSV.
2.  **Dataset-Driven (Batch Processing):** Download massive, crowdsourced open-source academic datasets of sign language videos (e.g., from HuggingFace) and process them offline.

## Pros & Cons

### Option 1: Live Webcam Collection
*   *Pros:* Immediate gratification. Ensures the data exactly matches the camera angle and lighting of the developer.
*   *Cons:* Catastrophically unscalable. A single human can only record a few hundred samples an hour. The resulting model is highly overfit to the developer's specific body size, hand shape, and background wall color.

### Option 2: Dataset-Driven
*   *Pros:* Infinite scalability. We can leverage academic datasets containing millions of frames signed by diverse individuals of different ages, skin tones, and lighting conditions.
*   *Cons:* Requires building robust preprocessing pipelines to download MP4s, run them through MediaPipe headlessly, and format the output into `.npy` tensors.

## Final Choice
We shifted from Option 1 (our v0.1 approach) to **Option 2: Dataset-Driven Training** for Version 1.0.

Live collection was great for a hackathon weekend to prove the pipeline worked, but to build a robust, research-grade model, we must train on massive, diverse datasets. Our `dataset_loader.py` was architected specifically to handle large batches of offline tensors.

## Future Reconsideration
We may revisit a hybrid approach ("Federated Learning") in v2.0, where end-users can opt-in to use their live webcam data to locally fine-tune the master model on their device.
