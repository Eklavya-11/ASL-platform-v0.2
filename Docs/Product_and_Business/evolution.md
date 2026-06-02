# Evolution & Roadmap

Software is an iterative process. Uni-Sign was not built as a V1.0 masterpiece overnight; it evolved through distinct phases of prototyping, failure, and architectural pivots. 

This document traces the evolution of the project to help new contributors understand *how* we arrived at our current state, and *where* we are going next.

## v0.1: The Proof of Concept
**Goals:** Prove that we could extract meaning from a webcam feed using basic Python scripts.
**Features:** Simple OpenCV window showing MediaPipe skeletal overlays and printing numbers to the terminal.
**Challenges:** The code was a monolithic while-loop. UI and ML were intertwined, making it impossible to scale or deploy to the web.
**Lessons Learned:** We needed a decoupled Client-Server architecture if this was ever going to be a real product.

## v0.2: Basic Translation & FastAPI
**Goals:** Build a functional web application for a hackathon MVP.
**Features:** React frontend, FastAPI backend, and a Random Forest model trained on static frames (1 data point = 1 frame).
**Challenges:** Random Forest does not understand time. It struggled immensely with signs that look similar in a single frame but have different motions (like "YES" vs "NO"). 
**Lessons Learned:** Frame-by-frame classification is a dead end for true sign language. We needed temporal awareness.

## v0.5: The Avatar & Semantic Bridges
**Goals:** Allow two-way communication (Text-to-Sign).
**Features:** Integrated a Three.js 3D avatar in the browser. Added `sentence-transformers` for fuzzy semantic matching so users didn't have to type exact dictionary glosses to trigger an animation.
**Challenges:** Syncing React state with 60 FPS WebGL rendering caused browser lag.
**Lessons Learned:** Keep heavy UI rendering loops outside of React's state management lifecycle using `useRef`.

## v1.0: Production-Ready MVP (The Temporal Shift)
**Goals:** Build a research-grade, motion-aware pipeline.
**Features:** 
- Replaced Random Forest with a PyTorch Spatial Encoder + Temporal Transformer.
- Introduced the **Universal Sign Representation (USR)** layer.
- Formalized the dataset ingestion pipeline to handle `(Frames, 21, 3)` tensors instead of flat arrays.
**Future Impact:** This laid the concrete foundation required to scale beyond just American Sign Language.

## v2.0: The Ecosystem (Future Roadmap)
**Goals:** True multi-sign-language translation (Sign-to-Sign).
**Planned Features:**
- Hooking the USR up to multiple geographic language heads (ISL, CSL, BSL).
- Moving the Transformer inference directly into the browser using WebAssembly (`onnxruntime-web`) for zero-latency, offline translation.
- Federated learning: allowing users to opt-in to train the dataset locally on their devices to improve global accuracy without sending video to our servers.
