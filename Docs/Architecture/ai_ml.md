# AI & ML Architecture

The AI pipeline in Uni-Sign is a hybrid, multi-stage architecture designed to bridge the gap between raw computer vision and high-level semantic language understanding.

We explicitly chose a pipeline approach over an End-to-End (Pixels-to-Text) approach for interpretability, speed, and modularity.

## The Version 1.0 AI Pipeline

```mermaid
graph TD
    A[RGB Video Frame] -->|Computer Vision| B(MediaPipe Hand Tracking)
    B -->|21x3 Coordinates| C{Landmark Smoothing Filter}
    
    C -->|Temporal Sequence| D[Spatial Encoder - PointNet]
    D -->|128D Spatial Feature| E[Temporal Transformer Encoder]
    
    E -->|Self-Attention| F[Universal Sign Representation - USR]
    
    F -->|Classification Head| G[English Gloss]
    F -->|Generation Head| H[Avatar Joint Coordinates]
```

### 1. Extractor Layer: MediaPipe
Before any deep learning happens, we use Google's MediaPipe. It is a highly optimized, cross-platform ML solution that takes RGB frames and outputs a standardized 21-point skeletal graph of the hand. 
*Why?* By feeding our custom models a clean 3D skeleton instead of raw pixels, we achieve total immunity to background clutter, lighting changes, and user skin tone variations.

### 2. Preprocessing & Smoothing
Raw coordinates from a webcam naturally jitter. We apply a temporal Moving Average filter to smooth the coordinates across frames before they enter the neural network. We also normalize the scale and center the hands based on the wrist to ensure distance-invariance.

### 3. Spatial Encoder Layer (PointNet-lite)
Once we have a clean skeleton, we need a mathematical representation of the hand's *shape*.
We treat the 21 joints as a 3D Point Cloud. Using a PyTorch PointNet architecture, we apply shared Multi-Layer Perceptrons (MLPs) to each point independently, and then use a symmetric function (Max Pooling) to aggregate them.
*Output:* A 128-dimensional dense vector representing the geometric state of the hand for a single frame.

### 4. Temporal Transformer Layer
Sign language is not static. The difference between "HELLO" and a random wave is the *motion trajectory*.
We take a sequence (e.g., 30 frames) of the 128D spatial vectors and feed them into a PyTorch `TransformerEncoder`. 
Using Self-Attention, the Transformer learns the relationship between the hand's position at frame 1 and its position at frame 30, capturing velocity, direction, and pauses.

### 5. Universal Sign Representation (USR)
The output of the Transformer is pooled into a single, dense vector we call the **Universal Sign Representation (USR)**.
This is the holy grail of our architecture. The USR is a language-agnostic mathematical concept of a physical sign. From here, we can route the USR into different "Heads"—one head to classify it as an English word, another to map it to an Indian Sign Language (ISL) avatar.

### 6. Semantic Translation Layer
If the USR classifies the motion as the gloss "PLEASE", we use a separate NLP model (`sentence-transformers/all-MiniLM-L6-v2`) to handle fuzzy text matching. This ensures that if a user types "can you help please", the semantic engine knows that the core meaning aligns with the "PLEASE" sign, rather than failing because of a rigid dictionary mismatch.
