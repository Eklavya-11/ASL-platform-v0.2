# Academic Report Assets

*This document contains pre-written, highly structured paragraphs and sections designed to be copied directly into academic papers, capstone project reports, or conference submissions.*

## Abstract
Sign Language Recognition (SLR) systems traditionally struggle to balance computational efficiency with the temporal complexities required to understand motion-based languages. In this project, we present Uni-Sign, an end-to-end, real-time sign language translation ecosystem. Rather than processing raw video pixels via heavy Convolutional Neural Networks, our architecture extracts 3D topological hand landmarks and processes them through a novel PyTorch-based pipeline combining a PointNet-inspired Spatial Encoder and a Temporal Transformer. This pipeline compresses the kinematic data into a Universal Sign Representation (USR) embedding, enabling computationally efficient, cross-lingual translation between American Sign Language (ASL) and text on standard consumer hardware. Furthermore, we introduce a semantic translation layer and a WebGL-based 3D avatar, demonstrating a complete bi-directional (Text-to-Sign and Sign-to-Text) accessibility platform.

## Introduction
The World Health Organization estimates that over 430 million people require rehabilitation for disabling hearing loss, yet digital communication interfaces remain overwhelmingly biased toward spoken and written languages. While significant advancements in Natural Language Processing (NLP) have largely solved text-based translation, sign languages—which rely on complex, multi-dimensional spatial geometries and temporal motion—have proven difficult to parse in real-time. The Uni-Sign project aims to democratize access to digital communication for the Deaf/Hard-of-Hearing (DHH) community by deploying a lightweight, highly scalable machine learning architecture capable of real-time sign language recognition and generation within a standard web browser.

## Problem Statement
Despite the proliferation of machine learning models for computer vision, practical Sign Language Recognition faces two primary bottlenecks:
1.  **Environmental Overfitting:** Models trained on raw pixels (Pixels-to-Text) fail drastically under varied lighting conditions or when users possess different skin tones.
2.  **Scalability:** Existing architectures require the training of massive, isolated models for every language pair (e.g., ASL-to-English, ISL-to-English), leading to an $O(N^2)$ scaling problem.
A system is required that is invariant to environmental factors, capable of modeling temporal sequences, and structurally designed to scale linearly across multiple global sign languages.

## Methodology
The proposed architecture operates on a decoupled client-server model. The client captures video at a constrained 20Hz interval and transmits Base64 frames to a FastAPI backend. 
To achieve environmental invariance, the backend utilizes MediaPipe to extract a 21-point 3D topological graph of the hand, discarding raw RGB data. To capture temporal motion, the system maintains a rolling window of these skeletal frames.
The core neural architecture processes this sequence via a two-stage PyTorch pipeline. First, a spatial encoder processes the 21 joints per frame into a dense 128-dimensional geometric embedding. Second, a Self-Attention Transformer Encoder processes the sequence of geometric embeddings across time, pooling the trajectory into a language-agnostic Universal Sign Representation (USR). Classification heads then map this USR to semantic glosses.

## References Structure (Recommended)
When citing technologies used in this project, ensure you include:
1.  **MediaPipe:** Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines.
2.  **PointNet:** Qi, C. R., et al. (2017). PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation.
3.  **Transformers:** Vaswani, A., et al. (2017). Attention Is All You Need.
4.  **Three.js / React Three Fiber:** For 3D WebGL Avatar rendering methodologies.

## Appendix Structure (Recommended)
-   **Appendix A:** Network Diagram detailing the FastAPI micro-services.
-   **Appendix B:** Confusion Matrix and Classification Report from the Temporal Transformer evaluation phase.
-   **Appendix C:** JSON Schemas for the `/predict` and `/translate_to_signs` REST API endpoints.
