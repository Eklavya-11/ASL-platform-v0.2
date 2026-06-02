# Project Registers

This document tracks active risks, acknowledged technical debt, and future ideas for the Uni-Sign ecosystem.

## Technical Debt Register

*Debt is not inherently bad, provided it is documented and paid down strategically.*

| ID | Component | Description | Impact | Mitigation Plan |
| :--- | :--- | :--- | :--- | :--- |
| **TD-01** | Frontend | `App.jsx` is a massive monolithic component (500+ lines). | Hard to maintain and test isolated UI components. | Refactor `App.jsx` into `<WebcamFeed />`, `<TranslationBox />`, and `<Controls />`. Pass the `useRef` hooks down via React Context or Zustand. |
| **TD-02** | Backend | ML models are loaded into memory synchronously when the FastAPI server starts in `app.py`. | Slows down server boot time; crashes server if memory limit is exceeded. | Move model initialization to FastAPI's `@asynccontextmanager` lifespan hook. Load models lazily on first request. |
| **TD-03** | Frontend | WebGL Avatar relies on hardcoded interpolation logic in `ThreeAvatar.jsx` rather than a standard animation mixer. | Jittery animations if the API response is delayed. | Migrate to Three.js `AnimationMixer` and create standard `.gltf` animation tracks. |

## Risk Register

| Risk ID | Category | Description | Probability | Severity | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RSK-01** | Performance | Deep learning models (PyTorch) processing 20Hz video streams will overwhelm CPU resources on concurrent API requests. | High | Critical | 1. Implement rate limiting on the `/predict` route. <br> 2. Offload inference to the client browser via WebAssembly (WASM). |
| **RSK-02** | User Privacy | Sending base64 video frames to a cloud server raises severe privacy concerns, especially for DHH users recording in private environments. | High | High | Do not store or log video frames on the server. Ultimately migrate to a 100% offline edge-inference model. |
| **RSK-03** | Accessibility | Light theme contrast ratios might not pass WCAG AAA standards for visually impaired users. | Medium | Medium | Audit Catppuccin color hexes with a contrast checker; introduce a high-contrast dark mode toggle. |

## Future Ideas Backlog

*   **Federated Learning:** Build a pipeline where users can explicitly opt-in to use their webcam feed to fine-tune the model locally on their device, improving global accuracy without compromising data privacy.
*   **Web Speech API Integration:** Add a "Speak" button to the frontend that uses the native browser Text-to-Speech (TTS) to read the translated sign language out loud for hearing users.
*   **Face Mesh Integration:** Sign language heavily relies on facial expressions (e.g., raised eyebrows for questions). Integrate MediaPipe Face Mesh into the USR model to capture non-manual markers.
