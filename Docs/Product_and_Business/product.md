# Product Vision & User Journeys

## The Vision
To completely eliminate the communication barrier between the Deaf/Hard-of-Hearing (DHH) community and the hearing world through universally accessible, real-time, zero-hardware AI translation.

## The Mission
To build the world’s first highly scalable, multi-lingual "Sign-to-Sign" and "Sign-to-Text" routing ecosystem using our Universal Sign Representation (USR) architecture, deploying it directly into the web browser.

## The Problem Being Solved
Globally, over 430 million people experience disabling hearing loss. While the hearing world benefits from instant translation tools (like Google Translate) for spoken languages, sign languages are largely ignored. 
Currently, a deaf person needing a translator at a bank or a doctor's office must book a human interpreter days in advance, or rely on passing notes. Existing digital solutions either require wearing cumbersome, expensive data gloves, or are tied to massive desktop computers running slow, outdated computer vision models.

## User Personas

### 1. "Sarah" - The DHH User
*   **Profile:** 24 years old, culturally Deaf, uses American Sign Language (ASL) natively.
*   **Pain Point:** Struggles to communicate quickly with hearing retail workers or government officials who do not know ASL.
*   **Goal:** Wants an app she can pull up on her phone, point at herself, sign naturally, and have the phone speak English to the clerk.

### 2. "Raj" - The Hearing User
*   **Profile:** 35 years old, hearing, bank teller in Mumbai.
*   **Pain Point:** Wants to serve a DHH customer efficiently but does not know Indian Sign Language (ISL).
*   **Goal:** Wants to speak or type in English (or Hindi) and have the system instantly generate a 3D Avatar that signs the response back to the customer accurately.

## Core User Journeys

### Journey 1: The Expressive Flow (Sign-to-Text)
1.  Sarah opens the Uni-Sign web application on her laptop or phone.
2.  She grants webcam permissions.
3.  She performs a continuous sign language sentence (e.g., "Hello, I need help").
4.  The Uni-Sign AI extracts her motion geometry and displays the grammatically correct English translation on the screen in real-time.
5.  *(Future)* The browser uses Text-to-Speech to read the translation out loud.

### Journey 2: The Receptive Flow (Text-to-Sign)
1.  Raj types "Please wait here, thank you" into the translation box.
2.  The Uni-Sign Semantic Engine parses the meaning of the sentence.
3.  A 3D WebGL Avatar immediately appears on screen and fluently animates the ASL/ISL signs for "PLEASE WAIT THANK_YOU", providing clear, depth-aware visual communication to the DHH user.

## Competitive Analysis & Market Need

*   **Google Translate / Apple Translate:** Do not support any sign languages.
*   **SignAll:** Requires multiple cameras and specialized hardware setups. Extremely expensive (B2B focused).
*   **HandTalk (Hugo Avatar):** Excellent at Text-to-Sign (Portuguese/ASL), but does not support *Expressive* Sign-to-Text via webcam.
*   **Uni-Sign (Us):** Bi-directional (Sign ↔ Text). Zero hardware required (uses standard webcams). Highly scalable to new languages via the Universal Sign Representation (USR) architecture.

## Product Roadmap
-   **Phase 1 (Completed):** MVP Bi-directional ASL-to-English translation. WebGL Avatar integration.
-   **Phase 2 (Current):** Migration to Temporal Deep Learning (USR Model) for fluid motion tracking.
-   **Phase 3 (Next):** Integration of Indian Sign Language (ISL). Implementing offline-first WebAssembly (WASM) inference so the app works without an internet connection.
