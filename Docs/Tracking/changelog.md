# Changelog & Version History

All notable changes to the Uni-Sign ecosystem will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.0.0] - 2026-06-02
### Added
- **Temporal Deep Learning Pipeline:** Introduced `spatial_encoder.py` and `temporal_transformer.py` to process sequences of frames rather than static images.
- **Universal Sign Representation (USR):** Abstracted the mathematical modeling of physical hand motion into a unified PyTorch layer (`usr_model.py`).
- **Graceful ML Fallback:** FastAPI backend now automatically fails over to the v0.2 Random Forest model if PyTorch transformer weights are missing.
- **Academic Dataset Loaders:** Added `SequenceDatasetLoader` in `dataset_loader.py` to ingest batched `.npy` sequence arrays from datasets like How2Sign or WLASL.
- **Extensive Knowledge Base:** Restructured the `Docs/` folder to include exhaustive Architecture, ADRs, Business, and Research materials.

### Changed
- The webcam tracking interval in `App.jsx` was reduced from 120ms to 50ms (20Hz) for highly fluid tracking.
- Re-architected frontend CSS to use a bright, glassmorphism Catppuccin (Latte) theme.

## [0.5.0] - 2026-05-31
### Added
- **Text-to-Sign Engine:** Introduced `/translate_to_signs` and `/avatar/animate` endpoints to support generating signs from English text.
- **Semantic Mapping:** Integrated HuggingFace `sentence-transformers/all-MiniLM-L6-v2` for fuzzy semantic similarity, preventing rigid exact-match failures.
- **WebGL Avatar:** Implemented a `ThreeAvatar.jsx` component using `react-three-fiber` to render skeletal motion natively in the browser.

## [0.2.0] - 2026-05-30
### Added
- **Decoupled FastAPI Architecture:** Split ML workflows into isolated `Services/` (Landmark, Preprocessing, Feature, Inference, Translation).
- **React Frontend:** Built the core UI displaying active classifier outputs and webcam feeds.
- **Random Forest MVP:** Trained a Scikit-Learn `RandomForestClassifier` on static flat frames for a Proof-of-Concept demonstration.

## [0.1.0] - Pre-Alpha Prototyping
### Added
- Python terminal scripts (`collect_data.py`) using `cv2` and MediaPipe to prove skeletal extraction feasibility.
