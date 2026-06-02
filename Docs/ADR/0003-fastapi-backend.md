# ADR 0003: FastAPI Backend

**Date:** May 2026

## Problem
We needed a web server to act as the intermediary between the user's browser (React) and the machine learning models.

## Options Considered
1.  **Node.js / Express:** The industry standard for full-stack JavaScript applications.
2.  **Django (Python):** The heavyweight, batteries-included Python framework.
3.  **FastAPI (Python):** A modern, high-performance web framework for building APIs with Python 3.8+ based on standard Python type hints.

## Pros & Cons

### Option 1: Node.js / Express
*   *Pros:* Allows the entire stack (Frontend + Backend) to be written in JavaScript/TypeScript.
*   *Cons:* Node.js is terrible at heavy CPU-bound mathematical computations. To run Python ML models (MediaPipe, Scikit-Learn, PyTorch) from Node, we would have to spawn child processes or rely on incomplete JS ports (like `tfjs`), which creates a massive performance bottleneck.

### Option 2: Django
*   *Pros:* Built-in ORM, admin panel, and robust ecosystem.
*   *Cons:* Extremely heavy. We don't need an SQL database or HTML templating for our core inference engine. It would add unnecessary latency to our 20Hz video processing loop.

### Option 3: FastAPI
*   *Pros:* Written in Python, meaning it has native, zero-overhead access to PyTorch, NumPy, and OpenCV. It is fully asynchronous, meaning network I/O won't block the event loop. Automatic Swagger documentation generation.
*   *Cons:* Requires the team to context-switch between JavaScript (Frontend) and Python (Backend).

## Final Choice
We selected **Option 3: FastAPI**.

In an AI/ML application, the backend *must* be in Python to leverage the massive ecosystem of data science libraries natively. FastAPI provides the fastest, most lightweight wrapper to expose these Python models via HTTP to the frontend.

## Future Reconsideration
If the inference payload becomes too large for HTTP POST requests (e.g., if we start sending raw video chunks instead of Base64 frames), we may need to upgrade FastAPI's standard REST endpoints to use WebSockets or gRPC for persistent, bi-directional streaming.
