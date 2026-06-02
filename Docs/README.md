# Uni-Sign Knowledge Repository

Welcome to the central documentation hub for **Uni-Sign**. 

If you are a developer, researcher, product manager, or investor looking to understand the mechanics, vision, or history of this platform, you are in the right place. This repository goes far beyond a typical "getting started" guide; it is designed to give you deep context on *why* we built things the way we did, *how* the systems interact, and *where* we are heading next.

---

## 🧭 Navigating the Documentation

Depending on your role or immediate goal, we recommend starting here:

*   **For Engineers & Architects:** 
    Dive into the [Architecture Directory](Architecture/system.md) for a breakdown of our decoupling strategies, or check our [Architecture Decision Records (ADRs)](ADR/0001-threejs-avatar.md) to understand why we made our core technical bets.
*   **For Researchers & Academics:**
    Review the [Research Foundation](Research/research_foundation.md) and [Academic Assets](Academic/report_assets.md) to see how our Universal Sign Representation (USR) model pushes the boundaries of temporal deep learning, or borrow our pre-written abstracts for your reports.
*   **For Data Scientists & ML Engineers:**
    Head to the [Data & Models Directory](Data_and_Models/datasets.md) to understand our pipeline, from Kaggle and HuggingFace ingestion down to the PyTorch Transformer implementations.
*   **For Founders, Product Managers & Investors:**
    Explore our [Business Pitch & Product Vision](Product_and_Business/product.md) to understand the market gap we are filling, our competitive edge, and how this technology scales globally.
*   **For Returning Contributors:**
    Read the *Summary & Key Learnings* below to quickly get back up to speed, then check the [Tracking Directory](Tracking/changelog.md) for recent updates and technical debt logs.

---

## 🧠 Project Summary & Key Learnings (For Returning Devs)

If you are coming back to this codebase after a few months away, here is the executive summary to refresh your mental model:

### What is Uni-Sign?
At its core, Uni-Sign is a bridge between signed languages and spoken/written languages. It is not just an ASL-to-English translator; it is a modular pipeline that ingests video feeds, extracts human skeletal geometry, understands the *temporal motion* of those skeletons, and translates that meaning into text—or conversely, takes text and animates a 3D avatar to sign it back.

### The Architectural Shift (v0.2 to v1.0)
You might remember the early days when we used a Scikit-Learn `RandomForest` model on a single frame. That was great for a hackathon, but it lacked temporal awareness—it didn't understand *motion*. 

We have since architected **Version 1.0**:
1.  **MediaPipe** extracts the raw 3D landmarks.
2.  A PyTorch **Spatial Encoder** (PointNet-lite) processes those 21 points into a dense geometric embedding.
3.  A PyTorch **Temporal Transformer** looks at a sequence of these embeddings over time to understand trajectory and speed.
4.  This generates a **Universal Sign Representation (USR)**—a mathematical concept of the sign, independent of spoken language.
5.  We attach lightweight "Heads" to the USR to translate it to English, Hindi, or cross-translate it to Indian Sign Language (ISL).

### Three Biggest Learnings
If you take away nothing else, remember these hard-earned lessons:
1.  **Decouple Everything:** We aggressively split the backend into isolated FastAPI services (Landmarks, Preprocessing, Feature Extraction, Inference, Translation, Avatar). Because of this, when we migrated from Random Forest to PyTorch, we didn't have to rewrite the camera handling or the frontend API calls.
2.  **State Management is Tricky with Video:** In the frontend, syncing a React state hook with a 60-FPS webcam feed causes massive lag. We solved this by using `useRef` for tight loops and only triggering React state updates when the prediction *changes* significantly, saving rendering cycles.
3.  **Embeddings over Exact Matches:** For Text-to-Sign, users rarely type the *exact* gloss (e.g., typing "Hello there, can you help?" when we only have the gloss for "HELLO" and "PLEASE"). We learned that using `sentence-transformers` for semantic cosine similarity matching provides a vastly superior user experience compared to rigid dictionary lookups.

---

*Take your time, explore the folders, and welcome back to the team.*
